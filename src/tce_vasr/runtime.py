from __future__ import annotations

import os
from typing import Any

import torch


def apply_torch_runtime_settings(config: dict[str, Any]) -> None:
    runtime = config.get("runtime", {})
    if bool(runtime.get("cudnn_benchmark", True)):
        torch.backends.cudnn.benchmark = True
    if bool(runtime.get("allow_tf32", True)):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    precision = runtime.get("matmul_precision", "high")
    if precision:
        torch.set_float32_matmul_precision(precision)


def get_torch_device(config: dict[str, Any]) -> torch.device:
    """Return the configured torch device and make it the active CUDA device."""

    if not torch.cuda.is_available():
        return torch.device("cpu")

    runtime = config.get("runtime", {})
    cuda_device = int(runtime.get("cuda_device", 1))
    device_count = torch.cuda.device_count()
    if cuda_device < 0 or cuda_device >= device_count:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "<not set>")
        raise RuntimeError(
            f"Configured runtime.cuda_device={cuda_device}, but PyTorch sees {device_count} CUDA device(s). "
            f"CUDA_VISIBLE_DEVICES={visible}. To use the second physical GPU, expose both GPUs and keep "
            f"runtime.cuda_device: 1."
        )

    torch.cuda.set_device(cuda_device)
    return torch.device(f"cuda:{cuda_device}")


def describe_torch_device(device: torch.device) -> str:
    if device.type != "cuda":
        return "cpu"
    props = torch.cuda.get_device_properties(device)
    memory_gb = props.total_memory / 1024**3
    return f"{device} | {props.name} | total_memory={memory_gb:.1f} GB"
