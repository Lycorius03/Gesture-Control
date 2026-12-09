import os
import platform
import random
from contextlib import contextmanager
from importlib.metadata import version

import numpy as np
import torch


class Reproducibility:
    @staticmethod
    def setup(seed):
        # Set deterministic CUDA behavior 为 CUDA 启用确定性设置
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    @staticmethod
    def device_settings(config):
        device = config.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(device)
        amp = config.amp and device.type == "cuda"
        # Prefer BF16 for mixed precision 混合精度优先用 BF16，不支持时用 FP16
        dtype = torch.float16 if amp and not torch.cuda.is_bf16_supported() else torch.bfloat16
        return device, amp, dtype

    @staticmethod
    def capture():
        # Store NumPy state as plain values 将 NumPy 随机状态中的数组转成列表
        numpy_state = np.random.get_state()
        return {
            "python": random.getstate(),
            "numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }

    @staticmethod
    def restore(state):
        random.setstate(state["python"])
        name, keys, *rest = state["numpy"]
        np.random.set_state((name, np.array(keys, dtype=np.uint32), *rest))
        torch.set_rng_state(state["torch"])
        if state["cuda"]:
            torch.cuda.set_rng_state_all(state["cuda"])

    @staticmethod
    def seed_worker(worker_id):
        seed = torch.initial_seed() % 2**32
        random.seed(seed)
        np.random.seed(seed)

    @staticmethod
    @contextmanager
    def data_seed(seed):
        # Set a temporary data seed 加载数据时临时设置随机种子
        python_state, numpy_state = random.getstate(), np.random.get_state()
        try:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                random.seed(seed)
                np.random.seed(seed % 2**32)
                yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)

    @classmethod
    def batches(cls, loader, seed, epoch):
        # Separate augmentation and model randomness 模型的随机操作不影响数据增强
        epoch_seed = seed + epoch * 1_000_003
        loader.generator = torch.Generator().manual_seed(epoch_seed)
        if hasattr(loader.sampler, "generator"):
            loader.sampler.generator = loader.generator
        loader.worker_init_fn = cls.seed_worker

        with cls.data_seed(epoch_seed):
            iterator = iter(loader)
        for index in range(len(loader)):
            # Seed each batch separately 逐批设置随机种子
            with cls.data_seed(epoch_seed + index + 1):
                batch = next(iterator)
            yield batch

    @staticmethod
    def environment(device, amp_dtype):
        return {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                name: version(name)
                for name in (
                    "torch",
                    "torchvision",
                    "numpy",
                    "scikit-learn",
                    "PyYAML",
                )
            },
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "amp_dtype": str(amp_dtype),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "cpu_threads": torch.get_num_threads(),
        }
