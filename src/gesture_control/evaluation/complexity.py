import io
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

from gesture_control.data.loaders import JesterDataLoaders

from .evaluator import EvaluationConfig, Evaluator


class ComplexityBenchmark:
    @staticmethod
    def run(config):
        environment = os.environ.copy()
        python_path = [str(Path(__file__).resolve().parents[2])]
        if environment.get("PYTHONPATH"):
            python_path.append(environment["PYTHONPATH"])
        environment["PYTHONPATH"] = os.pathsep.join(python_path)
        command = [
            sys.executable, "-m", "gesture_control.evaluation.complexity",
            json.dumps(asdict(config)), str(torch.get_num_threads()),
        ]
        result = subprocess.run(
            command, env=environment, check=True, stdout=subprocess.PIPE, text=True
        )
        return json.loads(result.stdout)

    @staticmethod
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

    @staticmethod
    def weight_size(state):
        with io.BytesIO() as stream:
            torch.save(state, stream)
            size = stream.tell()
        return {"weight_bytes": size, "weight_mb": size / 1_000_000}

    @staticmethod
    def operation_counts(forward, inputs):
        with FlopCounterMode(display=False) as counter:
            forward(inputs)
        flops = int(counter.get_total_flops())
        return {"flops": flops, "macs": flops // 2}

    @classmethod
    @torch.inference_mode()
    def profile_cpu(cls, config):
        evaluator = Evaluator(config, device="cpu")
        loaders = JesterDataLoaders(config.data_root, 1, 0)
        video, _ = next(iter(loaders.loader(config.split)))
        evaluator.forward(video)
        peak_rss = cls.peak_rss_bytes()

        # Expose the attention operations to the FLOP counter.
        fastpath = torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)
        try:
            features = evaluator.extractor(video)
            head = cls.operation_counts(evaluator.classify, features)
            full = cls.operation_counts(evaluator.forward, video)
        finally:
            torch.backends.mha.set_fastpath_enabled(fastpath)

        classifier = evaluator.model.state_dict()
        extractor = evaluator.extractor.state_dict()
        return {
            "batch_size": 1,
            "cpu_threads": torch.get_num_threads(),
            "cpu_peak_rss_bytes": peak_rss,
            "cpu_memory_scope": "Fresh CPU process through model load and one forward",
            "operations_scope": "Registered MAC operations, two FLOPs per MAC",
            "weight_scope": "Serialized model state dicts including buffers",
            "classifier": {**head, **cls.weight_size(classifier)},
            "full_model": {**full, **cls.weight_size({
                "classifier": classifier, "extractor": extractor,
            })},
        }


if __name__ == "__main__":
    torch.set_num_threads(int(sys.argv[2]))
    config = EvaluationConfig(**json.loads(sys.argv[1]))
    print(json.dumps(ComplexityBenchmark.profile_cpu(config)))
