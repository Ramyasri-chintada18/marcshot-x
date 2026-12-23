"""Device detection and GPU memory helpers supporting CPU, CUDA, and MPS."""

from __future__ import annotations

import gc
from typing import Any

import torch


def get_device(prefer: str = "auto") -> torch.device:
    """Select the execution device.

    Args:
        prefer: One of ``"auto"``, ``"cuda"``, ``"mps"``, or ``"cpu"``.
    """
    choice = prefer.strip().lower()
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    if choice == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        raise RuntimeError("MPS requested but torch.backends.mps.is_available() is False.")
    if choice == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    raise ValueError(f"Unsupported device preference '{prefer}'. Use auto/cuda/mps/cpu.")


def get_device_info(device: torch.device | None = None) -> dict[str, Any]:
    """Return structured hardware and precision metadata for logging."""
    if device is None:
        device = get_device("auto")
    info: dict[str, Any] = {
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "amp_supported": device.type == "cuda",
        "torch_version": torch.__version__,
    }
    if device.type == "cuda":
        idx = device.index or 0
        props = torch.cuda.get_device_properties(idx)
        info.update(
            {
                "gpu_name": props.name,
                "gpu_memory_gb": round(props.total_memory / (1024**3), 2),
                "cuda_version": torch.version.cuda,
            }
        )
    return info


def clear_memory() -> None:
    """Release cached GPU memory and trigger garbage collection safely."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
