from time import perf_counter

import numpy as np
import torch


class ModelBenchmark:
    def __init__(self, evaluator, warmup=20, repeats=100):
        self.evaluator = evaluator
        self.device = evaluator.device
        self.warmup, self.repeats = warmup, repeats

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def measure(self, forward, inputs, latency):
        for _ in range(self.warmup):
            forward(inputs)
        self.synchronize()

        # Memory after warm-up 预热后记录已分配显存
        baseline = None
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            baseline = torch.cuda.memory_allocated(self.device)

        # Sync each inference for latency 测单次延迟时逐次等待 GPU 完成
        durations = []
        start = perf_counter()
        for _ in range(self.repeats):
            tick = perf_counter()
            forward(inputs)
            if latency:
                self.synchronize()
                durations.append((perf_counter() - tick) * 1000)

        # Wait for GPU before stopping 结束计时前等 GPU 完成
        self.synchronize()
        elapsed = perf_counter() - start

        result = {"batch_size": len(inputs), "repeats": self.repeats}
        # Latency in ms, throughput in clips/s 延迟用毫秒，吞吐量用段每秒
        if latency:
            result["mean_ms"] = float(np.mean(durations))
            result["p95_ms"] = float(np.percentile(durations, 95))
        else:
            result["videos_per_second"] = len(inputs) * self.repeats / elapsed

        peak = reserved = extra = None
        if baseline is not None:
            peak = torch.cuda.max_memory_allocated(self.device)
            reserved = torch.cuda.max_memory_reserved(self.device)
            # Peak minus starting memory 峰值显存减去计时开始时的显存
            extra = peak - baseline

        result.update(
            baseline_allocated_bytes=baseline,
            peak_allocated_bytes=peak,
            incremental_peak_bytes=extra,
            peak_reserved_bytes=reserved,
        )
        return result

    @torch.inference_mode()
    def compare_cuda_precision(self, video):
        if self.device.type != "cuda":
            return None

        evaluator = self.evaluator
        video = video.to(self.device)
        comparison = {}
        for precision, amp in (("fp32", False), ("fp16_amp", True)):
            def forward(batch):
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    return evaluator.model(evaluator.extractor(batch))

            comparison[precision] = {
                "latency": self.measure(forward, video[:1], latency=True),
                "throughput": self.measure(forward, video, latency=False),
            }
        return comparison

    @torch.inference_mode()
    def run(self, video):
        evaluator = self.evaluator
        measurements = {}
        scopes = {
            "full_model": evaluator.forward,
            "classifier": evaluator.classify,
        }

        for scope, forward in scopes.items():
            measurements[scope] = {}
            for name, batch in (("latency", video[:1]), ("throughput", video)):
                inputs = batch.to(self.device)

                # Time the classifier alone 先提取特征，再给分类头计时
                if scope == "classifier":
                    with evaluator.autocast():
                        inputs = evaluator.extractor(inputs)

                measurements[scope][name] = self.measure(forward, inputs, latency=name == "latency")
                # Release the current input 下一轮测速前释放当前输入
                del inputs

        model_parameters = list(evaluator.model.parameters())
        head_size = sum(p.numel() for p in model_parameters)
        backbone_size = sum(p.numel() for p in evaluator.extractor.parameters())
        return {
            "classifier_trainable_parameters": sum(
                p.numel() for p in model_parameters if p.requires_grad
            ),
            "classifier_parameters": head_size,
            "total_parameters": head_size + backbone_size,
            "warmup": self.warmup,
            **measurements,
            "scope": (
                "Device-resident model inference; "
                "excludes decoding, preprocessing and transfers"
            ),
            "memory_scope": (
                "PyTorch allocator; includes resident models and inputs; "
                "excludes external processes"
            ),
        }
