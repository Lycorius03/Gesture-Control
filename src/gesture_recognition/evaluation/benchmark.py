import io
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from platform import processor
from time import perf_counter

import numpy as np
import torch

from gesture_recognition.data.dataset import JesterDataset
from gesture_recognition.training.runtime import Reproducibility

from .evaluator import Evaluator


def peak_rss_bytes():
    if sys.platform != "win32":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak if sys.platform == "darwin" else peak * 1024

    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    current_process = ctypes.windll.kernel32.GetCurrentProcess
    current_process.restype = wintypes.HANDLE
    memory_info = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    memory_info.argtypes = (
        wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD,
    )
    memory_info.restype = wintypes.BOOL
    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    if not memory_info(current_process(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return counters.PeakWorkingSetSize


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def measure(forward, inputs, device, warmup, repeats, latency):
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.empty_cache()
    for _ in range(warmup):
        forward(inputs)
    synchronize(device)

    memory = {}
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
    durations = []
    start = perf_counter()
    for _ in range(repeats):
        tick = perf_counter()
        forward(inputs)
        if latency:
            synchronize(device)
            durations.append((perf_counter() - tick) * 1000)
    synchronize(device)
    elapsed = perf_counter() - start

    if gpu:
        peak = torch.cuda.max_memory_allocated(device)
        memory = {
            "baseline_allocated_bytes": baseline,
            "peak_allocated_bytes": peak,
            "incremental_peak_bytes": peak - baseline,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }
    else:
        memory["cpu_peak_rss_bytes"] = peak_rss_bytes()

    scores = (
        {"mean_ms": float(np.mean(durations)), "p95_ms": float(np.percentile(durations, 95))}
        if latency else {"videos_per_second": len(inputs) * repeats / elapsed}
    )
    return {**scores, **memory}


@torch.inference_mode()
def model_timings(evaluator, video, settings, precision, scopes):
    device = evaluator.device
    throughput_batch = 1 if device.type == "cpu" else settings.benchmark_batch_size
    rows = []
    for scope in scopes:
        forward = evaluator.classify if scope == "classifier" else evaluator.forward
        for measurement, size in (("latency", 1), ("throughput", throughput_batch)):
            # Keep the timed inputs on the device for both scopes.
            inputs = video[:size].to(device)
            if scope == "classifier":
                with evaluator.autocast(precision):
                    inputs = evaluator.extractor(inputs)
            values = measure(
                lambda batch: forward(batch, precision), inputs, device,
                settings.warmup, settings.repeats, latency=measurement == "latency",
            )
            rows.append({
                **evaluator.identity, "architecture": evaluator.architecture,
                "record": "timing", "device": str(device), "precision": precision,
                "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else processor(),
                "scope": scope, "measurement": measurement, "batch_size": len(inputs),
                "warmup": settings.warmup, "repeats": settings.repeats,
                "cpu_threads": torch.get_num_threads(),
                "frame_batch_size": settings.frame_batch_size,
                **values,
            })
            del inputs
    return rows


def serialized_bytes(state):
    with io.BytesIO() as buffer:
        torch.save(state, buffer)
        return buffer.tell()


@torch.inference_mode()
def static_complexity(evaluator, video):
    from torch.utils.flop_counter import FlopCounterMode

    classifier, extractor = evaluator.model, evaluator.extractor
    head_state = classifier.state_dict()
    full_state = {"classifier": head_state, "extractor": extractor.state_dict()}

    # Expose the unfused attention operations to the registered FLOP counters.
    fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        features = extractor(video)
        rows = []
        for scope, forward, inputs, parameters, state in (
            ("classifier", evaluator.classify, features, list(classifier.parameters()), head_state),
            ("full_model", evaluator.forward, video,
             [*classifier.parameters(), *extractor.parameters()], full_state),
        ):
            with FlopCounterMode(display=False) as counter:
                forward(inputs, "fp32")
            flops = int(counter.get_total_flops())
            weight_bytes = serialized_bytes(state)
            rows.append({
                "record": "complexity", "architecture": evaluator.architecture,
                "scope": scope, "device": "cpu", "precision": "fp32", "batch_size": 1,
                "parameters": sum(p.numel() for p in parameters),
                "trainable_parameters": sum(p.numel() for p in parameters if p.requires_grad),
                "flops": flops, "macs": flops // 2,
                "weight_bytes": weight_bytes, "weight_mb": weight_bytes / 1_000_000,
            })
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)
    return rows


@torch.inference_mode()
def benchmark_cpu(checkpoint, dataset_root, settings, profiled):
    torch.set_num_threads(settings.cpu_threads)
    Reproducibility.setup(settings.seed)
    evaluator = Evaluator(checkpoint, "cpu", settings.frame_batch_size)
    video = JesterDataset(dataset_root, "test")[0][0].unsqueeze(0)
    evaluator.forward(video, "fp32")
    initial_peak = peak_rss_bytes()
    timings = model_timings(evaluator, video, settings, "fp32", ("full_model",))
    for row in timings:
        row["cpu_initial_peak_rss_bytes"] = initial_peak
    # This CPU worker profiles ATen ops only, so the optional Triton warning is irrelevant.
    logging.getLogger("torch.utils.flop_counter").setLevel(logging.ERROR)
    complexity = [] if evaluator.architecture in profiled else static_complexity(evaluator, video)
    return timings, complexity


def benchmark(inventory, dataset_name, dataset, settings):
    inventory = [checkpoint for checkpoint in inventory if checkpoint.model != "gesture_former_0_05"]
    count = settings.benchmark_batch_size
    if len(dataset) < count:
        raise ValueError("Benchmark batch exceeds the Jester test split")
    video = torch.stack([dataset[i][0] for i in range(count)])
    rows = []
    for checkpoint in inventory:
        evaluator = Evaluator(checkpoint, "cuda", settings.frame_batch_size)
        rows.extend(model_timings(evaluator, video, settings, "bf16_amp", ("classifier", "full_model")))
        for precision in ("fp32", "fp16_amp"):
            rows.extend(model_timings(evaluator, video, settings, precision, ("full_model",)))
        del evaluator

    profiled = set()
    stage2 = [item for item in inventory if item.stage == 2]
    # Each CPU peak RSS belongs to a fresh process and a single model.
    with ProcessPoolExecutor(max_workers=1, max_tasks_per_child=1) as pool:
        for checkpoint in stage2:
            timings, complexity = pool.submit(
                benchmark_cpu, checkpoint, dataset.root, settings, profiled
            ).result()
            rows.extend(timings)
            rows.extend(complexity)
            profiled.add(timings[0]["architecture"])

    for row in rows:
        row["dataset"] = dataset_name
    return rows
