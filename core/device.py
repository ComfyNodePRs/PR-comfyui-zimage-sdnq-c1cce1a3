"""Device and dtype helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

_DTYPE_ALIASES = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
}

_MPS_BF16_AVAILABLE: Optional[bool] = None


def _mps_supports_bf16() -> bool:
    global _MPS_BF16_AVAILABLE
    if _MPS_BF16_AVAILABLE is not None:
        return _MPS_BF16_AVAILABLE
    if not torch.backends.mps.is_available():
        _MPS_BF16_AVAILABLE = False
        return _MPS_BF16_AVAILABLE
    try:
        torch.zeros(1, device="mps", dtype=torch.bfloat16)
        _MPS_BF16_AVAILABLE = True
    except Exception:
        _MPS_BF16_AVAILABLE = False
    return _MPS_BF16_AVAILABLE


def _auto_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def resolve_device(device_override: Optional[str]) -> torch.device:
    if device_override is None:
        return _auto_device()
    device_text = device_override.strip().lower()
    if device_text in {"", "auto"}:
        return _auto_device()
    if device_text == "gpu":
        device_text = "cuda"
    device = torch.device(device_text)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available but was requested.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available but was requested.")
    return device


def resolve_dtype(dtype_override: Optional[str], device: torch.device) -> torch.dtype:
    if dtype_override is not None:
        dtype_text = dtype_override.strip().lower()
        if dtype_text and dtype_text != "auto":
            dtype = _DTYPE_ALIASES.get(dtype_text)
            if dtype is None:
                raise ValueError(f"Unsupported dtype override: {dtype_override}")
            if device.type == "mps" and dtype == torch.bfloat16 and not _mps_supports_bf16():
                raise RuntimeError("MPS does not support bfloat16 on this system.")
            return dtype

    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.bfloat16 if _mps_supports_bf16() else torch.float16
    return torch.float32


@dataclass(frozen=True)
class DeviceContext:
    device: torch.device
    dtype: torch.dtype

    @property
    def device_type(self) -> str:
        return self.device.type

    @property
    def dtype_name(self) -> str:
        return str(self.dtype).replace("torch.", "")


def resolve_device_and_dtype(
    device_override: Optional[str],
    dtype_override: Optional[str],
) -> DeviceContext:
    device = resolve_device(device_override)
    dtype = resolve_dtype(dtype_override, device)
    return DeviceContext(device=device, dtype=dtype)
