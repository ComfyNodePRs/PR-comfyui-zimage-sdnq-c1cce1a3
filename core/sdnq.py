"""SDNQ integration helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import torch


def sdnq_available() -> bool:
    return importlib.util.find_spec("sdnq") is not None


def is_triton_available() -> bool:
    return importlib.util.find_spec("triton") is not None


def find_quantization_configs(model_path: str) -> List[Path]:
    root = Path(model_path)
    if not root.exists():
        return []
    configs = []
    root_config = root / "quantization_config.json"
    if root_config.is_file():
        configs.append(root_config)
    for child in root.iterdir():
        if child.is_dir():
            candidate = child / "quantization_config.json"
            if candidate.is_file():
                configs.append(candidate)
    return configs


def is_quantized_checkpoint(model_path: str) -> bool:
    return bool(find_quantization_configs(model_path))


def resolve_quantized_matmul(
    requested: bool,
    device: torch.device,
) -> Tuple[bool, str]:
    if not requested:
        return False, "disabled"
    if device.type != "cuda":
        return False, "cuda_only"
    if not torch.cuda.is_available():
        return False, "cuda_unavailable"
    if not is_triton_available():
        return False, "triton_missing"
    return True, "enabled"


def apply_sdnq_options_to_model(
    model,
    dtype: Optional[torch.dtype] = None,
    dequantize_fp32: Optional[bool] = None,
    use_quantized_matmul: Optional[bool] = None,
):
    if not sdnq_available():
        return model
    from sdnq.loader import apply_sdnq_options_to_model as _apply

    return _apply(
        model,
        dtype=dtype,
        dequantize_fp32=dequantize_fp32,
        use_quantized_matmul=use_quantized_matmul,
    )


def cast_non_sdnq_modules(
    model,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
):
    if device is None and dtype is None:
        return model

    def _cast(module):
        if hasattr(module, "sdnq_dequantizer"):
            return
        for child in module.children():
            _cast(child)
        for name, param in module.named_parameters(recurse=False):
            if param is None:
                continue
            if dtype is not None and param.dtype.is_floating_point and param.dtype != dtype:
                param.data = param.data.to(device=device or param.device, dtype=dtype)
            elif device is not None and param.device != device:
                param.data = param.data.to(device=device)
        for name, buffer in module.named_buffers(recurse=False):
            if buffer is None:
                continue
            if dtype is not None and buffer.dtype.is_floating_point and buffer.dtype != dtype:
                module._buffers[name] = buffer.to(device=device or buffer.device, dtype=dtype)
            elif device is not None and buffer.device != device:
                module._buffers[name] = buffer.to(device=device)

    _cast(model)
    return model
