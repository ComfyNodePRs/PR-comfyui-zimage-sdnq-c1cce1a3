"""Node definitions for Z-Image SDNQ."""

from __future__ import annotations

import gc
import os
import random
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torchvision import transforms
import yaml

import folder_paths

from .core.device import resolve_device, resolve_device_and_dtype
from .core.image import comfy_image_to_torch, comfy_mask_to_torch, comfy_to_pil, pil_to_comfy
from .core.sdnq import (
    apply_sdnq_options_to_model,
    cast_non_sdnq_modules,
    is_quantized_checkpoint,
    resolve_quantized_matmul,
    sdnq_available,
)

_DEFAULT_MODEL_IDS = {
    "full": "Tongyi-MAI/Z-Image-Turbo",
    "q8": "Z-Image-Turbo-SDNQ-int8",
    "q4": "Z-Image-Turbo-SDNQ-uint4-svd-r32",
}

_MANUAL_ENTRY = "<manual>"
_MAX_SEED = 0xFFFFFFFFFFFFFFFF

_CONTROL_CONFIGS = {
    "default": {
        "control_layers_places": [0, 5, 10, 15, 20, 25],
        "control_in_dim": 16,
    },
    "union": {
        "control_layers_places": [0, 5, 10, 15, 20, 25],
        "control_refiner_layers_places": [0, 1],
        "add_control_noise_refiner": True,
        "add_control_noise_refiner_correctly": True,
        "control_in_dim": 16,
    },
    "2.0": {
        "control_layers_places": [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28],
        "control_refiner_layers_places": [0, 1],
        "add_control_noise_refiner": True,
        "add_control_noise_refiner_correctly": False,
        "control_in_dim": 33,
    },
    "2.1": {
        "control_layers_places": [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28],
        "control_refiner_layers_places": [0, 1],
        "add_control_noise_refiner": True,
        "add_control_noise_refiner_correctly": True,
        "control_in_dim": 33,
    },
}

_PIPELINE_CACHE: Dict[str, Any] = {"key": None, "bundle": None}
_CONTROL_PIPELINE_CACHE: Dict[str, Any] = {"key": None, "bundle": None}
_DEPTH_CACHE: Dict[Tuple[str, str], Tuple[torch.nn.Module, Callable]] = {}


def _log_info(message: str) -> None:
    print(f"[ZImage SDNQ] {message}")


def _default_precision_for_device(device_type: str) -> str:
    if device_type == "mps":
        return "q8"
    if device_type == "cuda":
        return "q8"
    return "full"

def _list_diffusers_models() -> list[str]:
    paths = []
    for search_path in folder_paths.get_folder_paths("diffusers"):
        if os.path.exists(search_path):
            for root, _subdir, files in os.walk(search_path, followlinks=True):
                if "model_index.json" in files:
                    paths.append(os.path.relpath(root, start=search_path))
    if not paths:
        return [_MANUAL_ENTRY]
    return [_MANUAL_ENTRY] + sorted(paths)


def _list_loras() -> list[str]:
    entries = folder_paths.get_filename_list("loras")
    if not entries:
        return [_MANUAL_ENTRY]
    return [_MANUAL_ENTRY] + entries


def _list_controlnet_weights() -> list[str]:
    entries = folder_paths.get_filename_list("controlnet")
    if not entries:
        return [_MANUAL_ENTRY]
    return [_MANUAL_ENTRY] + entries


def _resolve_diffusers_path(model_name: str) -> str:
    for search_path in folder_paths.get_folder_paths("diffusers"):
        if not os.path.exists(search_path):
            continue
        candidate = os.path.join(search_path, model_name)
        if os.path.exists(candidate):
            return candidate
    return model_name


def _resolve_model_source_selection(model_source: str, model_source_custom: Optional[str]) -> str:
    custom = (model_source_custom or "").strip()
    if custom:
        return _resolve_diffusers_path(custom)
    if model_source and model_source != _MANUAL_ENTRY:
        return _resolve_diffusers_path(model_source)
    return ""


def _resolve_control_weights_selection(
    control_weights_path: str, control_weights_path_custom: Optional[str]
) -> str:
    custom = (control_weights_path_custom or "").strip()
    if custom:
        resolved = folder_paths.get_full_path("controlnet", custom)
        return resolved or custom
    if control_weights_path and control_weights_path != _MANUAL_ENTRY:
        resolved = folder_paths.get_full_path("controlnet", control_weights_path)
        return resolved or control_weights_path
    return ""


def _resolve_model_source(model_source: str, precision: str, device_type: str) -> Tuple[str, str]:
    model_source = (model_source or "").strip()
    if model_source:
        selected_precision = precision if precision != "auto" else "auto"
        return model_source, selected_precision
    selected_precision = precision if precision != "auto" else _default_precision_for_device(device_type)
    if selected_precision not in _DEFAULT_MODEL_IDS:
        raise ValueError(f"Unsupported precision: {selected_precision}")
    return _DEFAULT_MODEL_IDS[selected_precision], selected_precision


def _component_has_quant_config(component: Any) -> bool:
    if component is None:
        return False
    if hasattr(component, "quantization_config"):
        return True
    config = getattr(component, "config", None)
    if config is None:
        return False
    if hasattr(config, "quantization_config"):
        return True
    if isinstance(config, dict) and config.get("quantization_config") is not None:
        return True
    return False


def _pipeline_is_quantized(pipeline: Any, model_source: str) -> bool:
    if _component_has_quant_config(getattr(pipeline, "transformer", None)):
        return True
    if _component_has_quant_config(getattr(pipeline, "text_encoder", None)):
        return True
    if Path(model_source).exists():
        return is_quantized_checkpoint(model_source)
    return False


def _clear_cached_pipeline() -> None:
    bundle = _PIPELINE_CACHE.get("bundle")
    if not bundle:
        return
    pipeline = bundle.get("pipeline")
    if pipeline is not None:
        del pipeline
    _PIPELINE_CACHE["bundle"] = None
    _PIPELINE_CACHE["key"] = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _clear_cached_control_pipeline() -> None:
    bundle = _CONTROL_PIPELINE_CACHE.get("bundle")
    if not bundle:
        return
    pipeline = bundle.get("pipeline")
    if pipeline is not None:
        del pipeline
    _CONTROL_PIPELINE_CACHE["bundle"] = None
    _CONTROL_PIPELINE_CACHE["key"] = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _make_generator(device: torch.device, seed: int) -> torch.Generator:
    try:
        generator = torch.Generator(device=device)
    except Exception:
        generator = torch.Generator()
    return generator.manual_seed(seed)


def _resolve_seed(seed: int) -> int:
    if seed < 0:
        return random.randint(0, _MAX_SEED)
    return seed


def _images_from_result(result: Any) -> list:
    images = result.images
    if not isinstance(images, list):
        raise RuntimeError("Pipeline did not return a list of PIL images.")
    return images


def _load_midas_model(model_name: str, device: torch.device) -> Tuple[torch.nn.Module, Callable]:
    cache_key = (model_name, str(device))
    cached = _DEPTH_CACHE.get(cache_key)
    if cached is not None:
        return cached
    model = torch.hub.load("intel-isl/MiDaS", model_name)
    model.to(device)
    model.eval()
    if model_name in {"DPT_Large", "DPT_Hybrid"}:
        target_size = 384
    else:
        target_size = 256
    transform = transforms.Compose(
        [
            transforms.Resize(target_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    _DEPTH_CACHE[cache_key] = (model, transform)
    return model, transform


def _resolve_lora_path(lora_source: str) -> str:
    lora_source = (lora_source or "").strip()
    if not lora_source:
        return ""
    candidate = Path(lora_source)
    if candidate.exists():
        return str(candidate)
    try:
        import folder_paths

        if lora_source in folder_paths.get_filename_list("loras"):
            resolved = folder_paths.get_full_path("loras", lora_source)
            if resolved:
                return resolved
    except Exception:
        pass
    return lora_source


def _resolve_lora_selection(lora_name: str, lora_source_custom: Optional[str]) -> str:
    custom = (lora_source_custom or "").strip()
    if custom:
        return _resolve_lora_path(custom)
    if lora_name and lora_name != _MANUAL_ENTRY:
        return _resolve_lora_path(lora_name)
    return ""


def _load_lora_state(lora_path: str) -> Tuple[Dict[str, torch.Tensor], Dict[str, str]]:
    if Path(lora_path).suffix.lower() == ".safetensors":
        from safetensors.torch import load_file, safe_open

        state_dict = load_file(lora_path)
        metadata = {}
        try:
            with safe_open(lora_path, framework="pt", device="cpu") as handle:
                metadata = handle.metadata() or {}
        except Exception:
            metadata = {}
        return state_dict, metadata
    return torch.load(lora_path, map_location="cpu"), {}


def _lora_uses_kohya_format(state_dict: Dict[str, torch.Tensor]) -> bool:
    for key in state_dict:
        if key.endswith(".lora_down.weight") or key.endswith(".lora_up.weight"):
            if key.startswith(("lora_unet_", "lora_te_", "lora_unet__", "lora_te__")):
                return True
    return False


def _extract_metadata_alpha(metadata: Dict[str, str]) -> Optional[float]:
    for key in ("ss_network_alpha", "network_alpha", "lora_alpha", "alpha"):
        if key not in metadata:
            continue
        try:
            alpha = float(metadata[key])
        except (TypeError, ValueError):
            continue
        if alpha > 0:
            return alpha
    return None


def _collect_lora_ranks(state_dict: Dict[str, torch.Tensor]) -> Dict[str, int]:
    ranks = {}
    for key, value in state_dict.items():
        if key.endswith(".lora_down.weight") and value.ndim >= 2:
            base = key[: -len(".lora_down.weight")]
            ranks[base] = int(value.shape[0])
    if not ranks:
        raise ValueError("LoRA weights do not contain any lora_down matrices.")
    return ranks


def _pad_lora_weight(weight: torch.Tensor, target_rank: int, dim: int) -> torch.Tensor:
    if weight.shape[dim] == target_rank:
        return weight
    new_shape = list(weight.shape)
    new_shape[dim] = target_rank
    padded = weight.new_zeros(new_shape)
    slices = tuple(slice(0, size) for size in weight.shape)
    padded[slices] = weight
    return padded


def _normalize_lora_state(
    state_dict: Dict[str, torch.Tensor],
    metadata: Dict[str, str],
    target_rank: Optional[int] = None,
) -> Tuple[Dict[str, torch.Tensor], int]:
    normalized = dict(state_dict)
    alpha_map: Dict[str, float] = {}
    for key, value in list(normalized.items()):
        if key.endswith(".alpha") and isinstance(value, torch.Tensor) and value.numel() == 1:
            base = key[: -len(".alpha")]
            alpha_map[base] = float(value.detach().cpu().item())
            normalized.pop(key, None)

    rank_map = _collect_lora_ranks(normalized)
    ranks = sorted(set(rank_map.values()))
    max_rank = max(ranks)
    if target_rank is not None and target_rank < max_rank:
        raise ValueError(f"LoRA rank {max_rank} exceeds existing adapter rank {target_rank}")
    used_rank = target_rank or max_rank
    if len(ranks) > 1:
        _log_info(f"LoRA has mixed ranks {ranks}; padding to {used_rank}")

    metadata_alpha = _extract_metadata_alpha(metadata)
    if metadata_alpha is not None and not alpha_map:
        _log_info(f"Using LoRA metadata alpha={metadata_alpha}")

    for base, rank in rank_map.items():
        alpha = alpha_map.get(base)
        if alpha is None:
            alpha = metadata_alpha if metadata_alpha is not None else float(rank)
        scale = alpha / float(rank)

        down_key = f"{base}.lora_down.weight"
        up_key = f"{base}.lora_up.weight"

        if down_key in normalized:
            normalized[down_key] = _pad_lora_weight(normalized[down_key], used_rank, dim=0)
        if up_key in normalized:
            up_weight = _pad_lora_weight(normalized[up_key], used_rank, dim=1)
            if scale != 1.0:
                up_weight = up_weight * scale
            normalized[up_key] = up_weight

    return normalized, used_rank


def _reset_lora_network(network: torch.nn.Module) -> None:
    with torch.no_grad():
        for module in network.modules():
            if hasattr(module, "lora_down") and hasattr(module, "lora_up"):
                module.lora_down.weight.zero_()
                module.lora_up.weight.zero_()


def _apply_lora(
    pipeline_bundle: Dict[str, Any],
    state_key: str,
    lora_source: str,
    strength: float,
    replace_existing: bool,
) -> Dict[str, Any]:
    from .zimage.lora.lora_utils import convert_peft_lora_to_kohya_lora, create_network

    lora_path = _resolve_lora_path(lora_source)
    lora_states = pipeline_bundle.setdefault("lora_states", {})
    prev_state = lora_states.get(state_key)

    if prev_state and prev_state["path"] == lora_path:
        if prev_state["strength"] == strength:
            return pipeline_bundle
        prev_state["network"].set_multiplier(strength)
        prev_state["strength"] = strength
        return pipeline_bundle

    if not lora_path or strength == 0:
        lora_states[state_key] = None
        return pipeline_bundle
    if not Path(lora_path).exists():
        raise FileNotFoundError(f"LoRA not found: {lora_path}")

    state_dict, metadata = _load_lora_state(lora_path)

    if _lora_uses_kohya_format(state_dict):
        converted = dict(state_dict)
    else:
        converted = convert_peft_lora_to_kohya_lora(state_dict)

    incoming_rank = max(_collect_lora_ranks(converted).values())
    has_text_encoder = any("lora_te" in key for key in converted)

    if replace_existing and prev_state:
        existing_rank = prev_state.get("rank")
        if existing_rank and incoming_rank <= existing_rank:
            converted, _ = _normalize_lora_state(converted, metadata, target_rank=existing_rank)
            network = prev_state["network"]
            _reset_lora_network(network)
            info = network.load_state_dict(converted, strict=False)
            if info.missing_keys:
                _log_info(f"LoRA missing keys: {len(info.missing_keys)}")
            if info.unexpected_keys:
                _log_info(f"LoRA unexpected keys: {len(info.unexpected_keys)}")
            network.set_multiplier(strength)
            lora_states[state_key] = {
                "path": lora_path,
                "strength": strength,
                "network": network,
                "rank": existing_rank,
            }
            _log_info(f"Reused LoRA adapter (rank={existing_rank})")
            return pipeline_bundle
        if existing_rank:
            _log_info(
                f"LoRA rank {incoming_rank} exceeds existing adapter rank {existing_rank}; creating a new adapter."
            )

    if prev_state:
        prev_state["network"].set_multiplier(0.0)
        lora_states[state_key] = None

    converted, lora_rank = _normalize_lora_state(converted, metadata)

    pipeline = pipeline_bundle["pipeline"]
    network = create_network(
        multiplier=strength,
        network_dim=lora_rank,
        network_alpha=float(lora_rank),
        text_encoder=pipeline.text_encoder,
        transformer=pipeline.transformer,
    )
    network.apply_to(
        pipeline.text_encoder,
        pipeline.transformer,
        apply_text_encoder=has_text_encoder,
        apply_unet=True,
    )
    network.to(device=pipeline_bundle["device"], dtype=pipeline_bundle["dtype"])
    info = network.load_state_dict(converted, strict=False)
    if info.missing_keys:
        _log_info(f"LoRA missing keys: {len(info.missing_keys)}")
    if info.unexpected_keys:
        _log_info(f"LoRA unexpected keys: {len(info.unexpected_keys)}")

    lora_states[state_key] = {
        "path": lora_path,
        "strength": strength,
        "network": network,
        "rank": lora_rank,
    }
    return pipeline_bundle


def _load_control_config(selection: str, config_path: str) -> Dict[str, Any]:
    selection = (selection or "").strip().lower()
    if selection in _CONTROL_CONFIGS:
        return dict(_CONTROL_CONFIGS[selection])
    if selection in {"custom", "path"}:
        if not config_path:
            raise ValueError("control_config_path must be provided when control_config is custom.")
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Control config not found: {config_path}")
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        if isinstance(data, dict) and "transformer_additional_kwargs" in data:
            data = data.get("transformer_additional_kwargs") or {}
        if not isinstance(data, dict):
            raise ValueError("Control config must be a mapping.")
        return dict(data)
    raise ValueError(f"Unknown control_config selection: {selection}")


class ZImageSDNQPipelineLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_source": (
                    _list_diffusers_models(),
                    {
                        "default": _MANUAL_ENTRY,
                        "tooltip": "Local diffusers model folder. Use <manual> to provide a custom path or HF ID.",
                    },
                ),
                "precision": (["auto", "full", "q8", "q4"], {"default": "auto"}),
                "device": ("STRING", {"default": "auto"}),
                "dtype": ("STRING", {"default": "auto"}),
                "quantized_matmul": (["auto", "enable", "disable"], {"default": "auto"}),
                "trust_remote_code": ("BOOLEAN", {"default": False}),
                "local_files_only": ("BOOLEAN", {"default": True}),
                "low_cpu_mem_usage": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "model_source_custom": (
                    "STRING",
                    {"default": "", "multiline": False, "tooltip": "Overrides model_source when set."},
                )
            },
        }

    RETURN_TYPES = ("ZIMAGE_PIPELINE",)
    RETURN_NAMES = ("pipeline",)
    FUNCTION = "load"
    CATEGORY = "ZImage SDNQ/Loaders"

    def load(
        self,
        model_source: str,
        precision: str,
        device: str,
        dtype: str,
        quantized_matmul: str,
        trust_remote_code: bool,
        local_files_only: bool,
        low_cpu_mem_usage: bool,
        model_source_custom: Optional[str] = None,
    ):
        model_source = _resolve_model_source_selection(model_source, model_source_custom)
        device_ctx = resolve_device_and_dtype(device, dtype)
        model_source, selected_precision = _resolve_model_source(
            model_source,
            precision,
            device_ctx.device_type,
        )
        requested_qmm = quantized_matmul == "enable"
        if quantized_matmul == "auto" and device_ctx.device_type == "cuda":
            requested_qmm = True
        use_qmm, qmm_reason = resolve_quantized_matmul(requested_qmm, device_ctx.device)

        cache_key = (
            model_source,
            selected_precision,
            device_ctx.device_type,
            device_ctx.dtype,
            use_qmm,
            trust_remote_code,
            local_files_only,
            low_cpu_mem_usage,
        )
        if _PIPELINE_CACHE["key"] == cache_key:
            return (_PIPELINE_CACHE["bundle"],)

        _clear_cached_control_pipeline()
        _clear_cached_pipeline()

        from .zimage.pipelines import ZImagePipeline

        _log_info(
            f"Loading model={model_source} device={device_ctx.device_type} "
            f"dtype={device_ctx.dtype_name} quantized_matmul={use_qmm}"
        )

        model_path = Path(model_source)
        is_local = model_path.exists()
        is_quantized = is_local and is_quantized_checkpoint(model_source)

        if is_quantized:
            if not sdnq_available():
                raise RuntimeError("SDNQ is required to load quantized checkpoints.")
            from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
            from sdnq.loader import load_sdnq_model
            from transformers import AutoModelForCausalLM, AutoTokenizer

            from .zimage.models import AutoencoderKL, ZImageTransformer2DModel

            tokenizer = AutoTokenizer.from_pretrained(
                model_source,
                subfolder="tokenizer",
                trust_remote_code=trust_remote_code,
                local_files_only=local_files_only,
            )
            text_encoder = load_sdnq_model(
                str(model_path / "text_encoder"),
                model_cls=None,
                dtype=device_ctx.dtype,
                device=device_ctx.device,
                use_quantized_matmul=False,
            )
            transformer = load_sdnq_model(
                str(model_path / "transformer"),
                model_cls=ZImageTransformer2DModel,
                dtype=device_ctx.dtype,
                device=device_ctx.device,
                use_quantized_matmul=use_qmm,
            )
            vae = AutoencoderKL.from_pretrained(
                model_source,
                subfolder="vae",
                torch_dtype=device_ctx.dtype,
                trust_remote_code=trust_remote_code,
                local_files_only=local_files_only,
                low_cpu_mem_usage=low_cpu_mem_usage,
            )
            scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
                model_source,
                subfolder="scheduler",
                trust_remote_code=trust_remote_code,
                local_files_only=local_files_only,
            )
            pipeline = ZImagePipeline(
                vae=vae,
                tokenizer=tokenizer,
                text_encoder=text_encoder,
                transformer=transformer,
                scheduler=scheduler,
            ).to(device_ctx.device)
        else:
            pipeline = ZImagePipeline.from_pretrained(
                model_source,
                torch_dtype=device_ctx.dtype,
                trust_remote_code=trust_remote_code,
                local_files_only=local_files_only,
                low_cpu_mem_usage=low_cpu_mem_usage,
            )
            pipeline = pipeline.to(device_ctx.device)

        if not hasattr(pipeline, "text_encoder_2"):
            pipeline.text_encoder_2 = None
        if not hasattr(pipeline, "text_encoder_3"):
            pipeline.text_encoder_3 = None

        if not is_quantized:
            detected_quant = _pipeline_is_quantized(pipeline, model_source)
            if sdnq_available() and (detected_quant or use_qmm):
                if getattr(pipeline, "transformer", None) is not None:
                    pipeline.transformer = apply_sdnq_options_to_model(
                        pipeline.transformer,
                        dtype=device_ctx.dtype,
                        use_quantized_matmul=use_qmm,
                    )
                if getattr(pipeline, "text_encoder", None) is not None:
                    pipeline.text_encoder = apply_sdnq_options_to_model(
                        pipeline.text_encoder,
                        dtype=device_ctx.dtype,
                        use_quantized_matmul=use_qmm,
                    )
            elif use_qmm and qmm_reason != "enabled":
                _log_info(f"Quantized matmul disabled: {qmm_reason}")

        bundle = {
            "pipeline": pipeline,
            "device": device_ctx.device,
            "dtype": device_ctx.dtype,
            "model_source": model_source,
            "precision": selected_precision,
            "quantized_matmul": use_qmm,
        }
        _PIPELINE_CACHE["key"] = cache_key
        _PIPELINE_CACHE["bundle"] = bundle
        return (bundle,)


class ZImageSDNQControlPipelineLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_source": (
                    _list_diffusers_models(),
                    {
                        "default": _MANUAL_ENTRY,
                        "tooltip": "Local diffusers model folder. Use <manual> to provide a custom path or HF ID.",
                    },
                ),
                "precision": (["auto", "full", "q8", "q4"], {"default": "auto"}),
                "device": ("STRING", {"default": "auto"}),
                "dtype": ("STRING", {"default": "auto"}),
                "quantized_matmul": (["auto", "enable", "disable"], {"default": "auto"}),
                "control_config": (["default", "2.0", "2.1", "custom"], {"default": "default"}),
                "control_config_path": ("STRING", {"default": ""}),
                "control_weights_path": (_list_controlnet_weights(), {"default": _MANUAL_ENTRY}),
                "trust_remote_code": ("BOOLEAN", {"default": False}),
                "local_files_only": ("BOOLEAN", {"default": True}),
                "low_cpu_mem_usage": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "model_source_custom": (
                    "STRING",
                    {"default": "", "multiline": False, "tooltip": "Overrides model_source when set."},
                ),
                "control_weights_path_custom": (
                    "STRING",
                    {"default": "", "multiline": False, "tooltip": "Overrides control_weights_path when set."},
                ),
            },
        }

    RETURN_TYPES = ("ZIMAGE_CONTROL_PIPELINE",)
    RETURN_NAMES = ("pipeline",)
    FUNCTION = "load"
    CATEGORY = "ZImage SDNQ/Loaders"

    def load(
        self,
        model_source: str,
        precision: str,
        device: str,
        dtype: str,
        quantized_matmul: str,
        control_config: str,
        control_config_path: str,
        control_weights_path: str,
        trust_remote_code: bool,
        local_files_only: bool,
        low_cpu_mem_usage: bool,
        model_source_custom: Optional[str] = None,
        control_weights_path_custom: Optional[str] = None,
    ):
        model_source = _resolve_model_source_selection(model_source, model_source_custom)
        control_weights_path = _resolve_control_weights_selection(
            control_weights_path,
            control_weights_path_custom,
        )
        device_ctx = resolve_device_and_dtype(device, dtype)
        model_source, selected_precision = _resolve_model_source(
            model_source,
            precision,
            device_ctx.device_type,
        )
        requested_qmm = quantized_matmul == "enable"
        if quantized_matmul == "auto" and device_ctx.device_type == "cuda":
            requested_qmm = True
        use_qmm, qmm_reason = resolve_quantized_matmul(requested_qmm, device_ctx.device)

        control_kwargs = _load_control_config(control_config, control_config_path)
        control_key = repr(control_kwargs)

        cache_key = (
            model_source,
            selected_precision,
            device_ctx.device_type,
            device_ctx.dtype,
            use_qmm,
            trust_remote_code,
            local_files_only,
            low_cpu_mem_usage,
            control_config,
            control_config_path,
            control_weights_path,
            control_key,
        )
        if _CONTROL_PIPELINE_CACHE["key"] == cache_key:
            return (_CONTROL_PIPELINE_CACHE["bundle"],)

        _clear_cached_pipeline()
        _clear_cached_control_pipeline()

        from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from .zimage.models import (
            AutoencoderKL,
            ZImageControlTransformer2DModel,
            ZImageTransformer2DModel,
        )
        from .zimage.pipelines import ZImageControlPipeline

        _log_info(
            f"Loading control model={model_source} device={device_ctx.device_type} "
            f"dtype={device_ctx.dtype_name} quantized_matmul={use_qmm}"
        )

        model_path = Path(model_source)
        is_local = model_path.exists()
        is_quantized = is_local and is_quantized_checkpoint(model_source)

        tokenizer = AutoTokenizer.from_pretrained(
            model_source,
            subfolder="tokenizer",
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )
        vae = AutoencoderKL.from_pretrained(
            model_source,
            subfolder="vae",
            torch_dtype=device_ctx.dtype,
            low_cpu_mem_usage=low_cpu_mem_usage,
            local_files_only=local_files_only,
        )
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            model_source,
            subfolder="scheduler",
            local_files_only=local_files_only,
        )

        if is_quantized:
            if not sdnq_available():
                raise RuntimeError("SDNQ is required to load quantized checkpoints.")
            import json
            from sdnq.loader import load_sdnq_model, post_process_model
            from sdnq.quantizer import get_quant_args_from_config, sdnq_post_load_quant

            text_encoder = load_sdnq_model(
                str(model_path / "text_encoder"),
                model_cls=None,
                dtype=device_ctx.dtype,
                device=device_ctx.device,
                use_quantized_matmul=False,
            )

            base_transformer = load_sdnq_model(
                str(model_path / "transformer"),
                model_cls=ZImageTransformer2DModel,
                dtype=device_ctx.dtype,
                device="cpu",
                use_quantized_matmul=use_qmm,
            )
            base_state = base_transformer.state_dict()
            del base_transformer

            transformer_config = {}
            config_path = model_path / "transformer" / "config.json"
            if config_path.exists():
                with config_path.open("r", encoding="utf-8") as handle:
                    transformer_config = json.load(handle) or {}
            transformer_config.update(control_kwargs)

            if hasattr(ZImageControlTransformer2DModel, "load_config") and hasattr(
                ZImageControlTransformer2DModel, "from_config"
            ):
                config_obj = ZImageControlTransformer2DModel.load_config(str(model_path / "transformer"))
                config_dict = (
                    config_obj.to_dict() if hasattr(config_obj, "to_dict") else dict(config_obj)
                )
                config_dict.update(transformer_config)
                transformer = ZImageControlTransformer2DModel.from_config(config_dict)
            else:
                transformer = ZImageControlTransformer2DModel(**transformer_config)

            quant_config_path = model_path / "transformer" / "quantization_config.json"
            quant_config = {}
            if quant_config_path.exists():
                with quant_config_path.open("r", encoding="utf-8") as handle:
                    quant_config = json.load(handle) or {}
            skip_modules = list(quant_config.get("modules_to_not_convert", []) or [])
            skip_modules.extend(
                [
                    "control_layers",
                    "control_noise_refiner",
                    "control_all_x_embedder",
                ]
            )
            quant_config["modules_to_not_convert"] = list(dict.fromkeys(skip_modules))

            transformer = sdnq_post_load_quant(
                transformer,
                torch_dtype=device_ctx.dtype,
                add_skip_keys=False,
                use_dynamic_quantization=False,
                **get_quant_args_from_config(quant_config),
            )
            try:
                transformer.load_state_dict(base_state, strict=False, assign=True)
            except TypeError:
                transformer.load_state_dict(base_state, strict=False)
            del base_state

            transformer = post_process_model(transformer)
            transformer = apply_sdnq_options_to_model(
                transformer,
                dtype=device_ctx.dtype,
                use_quantized_matmul=use_qmm,
            )
            transformer = transformer.to(device_ctx.device)
        else:
            text_encoder = AutoModelForCausalLM.from_pretrained(
                model_source,
                subfolder="text_encoder",
                torch_dtype=device_ctx.dtype,
                low_cpu_mem_usage=low_cpu_mem_usage,
                trust_remote_code=trust_remote_code,
                local_files_only=local_files_only,
            )
            transformer = ZImageControlTransformer2DModel.from_pretrained(
                model_source,
                subfolder="transformer",
                torch_dtype=device_ctx.dtype,
                low_cpu_mem_usage=low_cpu_mem_usage,
                local_files_only=local_files_only,
                **control_kwargs,
            )

        if control_weights_path:
            weights_path = Path(control_weights_path)
            if not weights_path.exists():
                raise FileNotFoundError(f"Control weights not found: {control_weights_path}")
            if weights_path.suffix == ".safetensors":
                from safetensors.torch import load_file

                state_dict = load_file(str(weights_path))
            else:
                state_dict = torch.load(str(weights_path), map_location="cpu")
            if isinstance(state_dict, dict) and "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
            missing, unexpected = transformer.load_state_dict(state_dict, strict=False)
            _log_info(
                f"Loaded control weights: missing={len(missing)} unexpected={len(unexpected)}"
            )

        if is_quantized and device_ctx.device_type == "mps":
            cast_non_sdnq_modules(
                transformer,
                device=device_ctx.device,
                dtype=device_ctx.dtype,
            )

        if not is_quantized:
            transformer = transformer.to(device_ctx.device)
            text_encoder = text_encoder.to(device_ctx.device)
        vae = vae.to(device_ctx.device)

        if not is_quantized:
            detected_quant = (
                _component_has_quant_config(transformer)
                or _component_has_quant_config(text_encoder)
                or (Path(model_source).exists() and is_quantized_checkpoint(model_source))
            )
            if sdnq_available() and (detected_quant or use_qmm):
                transformer = apply_sdnq_options_to_model(
                    transformer,
                    dtype=device_ctx.dtype,
                    use_quantized_matmul=use_qmm,
                )
                text_encoder = apply_sdnq_options_to_model(
                    text_encoder,
                    dtype=device_ctx.dtype,
                    use_quantized_matmul=False,
                )
            elif use_qmm and qmm_reason != "enabled":
                _log_info(f"Quantized matmul disabled: {qmm_reason}")

        pipeline = ZImageControlPipeline(
            vae=vae,
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            transformer=transformer,
            scheduler=scheduler,
        ).to(device_ctx.device)

        bundle = {
            "pipeline": pipeline,
            "device": device_ctx.device,
            "dtype": device_ctx.dtype,
            "model_source": model_source,
            "precision": selected_precision,
            "quantized_matmul": use_qmm,
            "control_config": control_config,
            "control_weights_path": control_weights_path,
        }
        _CONTROL_PIPELINE_CACHE["key"] = cache_key
        _CONTROL_PIPELINE_CACHE["bundle"] = bundle
        return (bundle,)


class ZImageSDNQLoRAApply:
    def __init__(self):
        self._state_key = f"lora-{id(self)}"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline": ("ZIMAGE_PIPELINE",),
                "lora_name": (
                    _list_loras(),
                    {
                        "default": _MANUAL_ENTRY,
                        "tooltip": "LoRA file from models/loras. Use <manual> to provide a custom path.",
                    },
                ),
                "strength": ("FLOAT", {"default": 1.0, "min": -5.0, "max": 5.0, "step": 0.05}),
                "enabled": ("BOOLEAN", {"default": True}),
                "replace_existing": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "lora_source_custom": (
                    "STRING",
                    {"default": "", "multiline": False, "tooltip": "Overrides lora_name when set."},
                )
            },
        }

    RETURN_TYPES = ("ZIMAGE_PIPELINE",)
    RETURN_NAMES = ("pipeline",)
    FUNCTION = "apply"
    CATEGORY = "ZImage SDNQ/LoRA"

    def apply(
        self,
        pipeline: Dict[str, Any],
        lora_name: str,
        strength: float,
        enabled: bool,
        replace_existing: bool,
        lora_source_custom: Optional[str] = None,
    ):
        if not enabled:
            strength = 0.0
        lora_source = _resolve_lora_selection(lora_name, lora_source_custom)
        pipeline = _apply_lora(
            pipeline,
            self._state_key,
            lora_source,
            strength,
            replace_existing,
        )
        return (pipeline,)


class ZImageSDNQControlLoRAApply:
    def __init__(self):
        self._state_key = f"lora-{id(self)}"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline": ("ZIMAGE_CONTROL_PIPELINE",),
                "lora_name": (
                    _list_loras(),
                    {
                        "default": _MANUAL_ENTRY,
                        "tooltip": "LoRA file from models/loras. Use <manual> to provide a custom path.",
                    },
                ),
                "strength": ("FLOAT", {"default": 1.0, "min": -5.0, "max": 5.0, "step": 0.05}),
                "enabled": ("BOOLEAN", {"default": True}),
                "replace_existing": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "lora_source_custom": (
                    "STRING",
                    {"default": "", "multiline": False, "tooltip": "Overrides lora_name when set."},
                )
            },
        }

    RETURN_TYPES = ("ZIMAGE_CONTROL_PIPELINE",)
    RETURN_NAMES = ("pipeline",)
    FUNCTION = "apply"
    CATEGORY = "ZImage SDNQ/LoRA"

    def apply(
        self,
        pipeline: Dict[str, Any],
        lora_name: str,
        strength: float,
        enabled: bool,
        replace_existing: bool,
        lora_source_custom: Optional[str] = None,
    ):
        if not enabled:
            strength = 0.0
        lora_source = _resolve_lora_selection(lora_name, lora_source_custom)
        pipeline = _apply_lora(
            pipeline,
            self._state_key,
            lora_source,
            strength,
            replace_existing,
        )
        return (pipeline,)


class ZImageSDNQSamplerT2I:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline": ("ZIMAGE_PIPELINE",),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 100}),
                "width": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 8}),
                "height": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 8}),
                "guidance_scale": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "control_after_generate": True,
                    },
                ),
                "num_images": ("INT", {"default": 1, "min": 1, "max": 8}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "sample"
    CATEGORY = "ZImage SDNQ/Samplers"

    def sample(
        self,
        pipeline: Dict[str, Any],
        prompt: str,
        negative_prompt: str,
        steps: int,
        width: int,
        height: int,
        guidance_scale: float,
        seed: int,
        num_images: int,
    ):
        pipe = pipeline["pipeline"]
        device = pipeline.get("device", torch.device("cpu"))

        seed = _resolve_seed(seed)
        generator = _make_generator(device, seed)

        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt if negative_prompt else None,
            num_inference_steps=steps,
            width=width,
            height=height,
            guidance_scale=guidance_scale,
            num_images_per_prompt=num_images,
            generator=generator,
            output_type="pil",
            return_dict=True,
            comfyui_progressbar=True,
        )
        return (pil_to_comfy(_images_from_result(result)),)


class ZImageSDNQSamplerI2I:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline": ("ZIMAGE_PIPELINE",),
                "image": ("IMAGE",),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 100}),
                "guidance_scale": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "strength": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.01}),
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "control_after_generate": True,
                    },
                ),
                "num_images": ("INT", {"default": 1, "min": 1, "max": 8}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "sample"
    CATEGORY = "ZImage SDNQ/Samplers"

    def sample(
        self,
        pipeline: Dict[str, Any],
        image: torch.Tensor,
        prompt: str,
        negative_prompt: str,
        steps: int,
        guidance_scale: float,
        strength: float,
        seed: int,
        num_images: int,
    ):
        pipe = pipeline["pipeline"]
        device = pipeline.get("device", torch.device("cpu"))

        image_tensor = comfy_image_to_torch(image).to(device=device)
        height = image_tensor.shape[2]
        width = image_tensor.shape[3]

        seed = _resolve_seed(seed)
        generator = _make_generator(device, seed)

        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt if negative_prompt else None,
            image=image_tensor,
            num_inference_steps=steps,
            width=width,
            height=height,
            guidance_scale=guidance_scale,
            strength=strength,
            num_images_per_prompt=num_images,
            generator=generator,
            output_type="pil",
            return_dict=True,
            comfyui_progressbar=True,
        )
        return (pil_to_comfy(_images_from_result(result)),)


class ZImageSDNQSamplerInpaint:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline": ("ZIMAGE_CONTROL_PIPELINE",),
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 100}),
                "guidance_scale": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "control_context_scale": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 2.0, "step": 0.05}),
                "strength": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.01}),
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "control_after_generate": True,
                    },
                ),
                "num_images": ("INT", {"default": 1, "min": 1, "max": 8}),
            },
            "optional": {
                "control_image": ("IMAGE",),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "sample"
    CATEGORY = "ZImage SDNQ/Samplers"

    def sample(
        self,
        pipeline: Dict[str, Any],
        image: torch.Tensor,
        mask: torch.Tensor,
        prompt: str,
        negative_prompt: str,
        steps: int,
        guidance_scale: float,
        control_context_scale: float,
        strength: float,
        seed: int,
        num_images: int,
        control_image: Optional[torch.Tensor] = None,
    ):
        pipe = pipeline["pipeline"]
        device = pipeline.get("device", torch.device("cpu"))

        image_tensor = comfy_image_to_torch(image).to(device=device)
        mask_tensor = comfy_mask_to_torch(mask).to(device=device)
        control_tensor = None
        if control_image is not None:
            control_tensor = comfy_image_to_torch(control_image).to(device=device)
        height = image_tensor.shape[2]
        width = image_tensor.shape[3]

        seed = _resolve_seed(seed)
        generator = _make_generator(device, seed)

        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt if negative_prompt else None,
            image=image_tensor,
            mask_image=mask_tensor,
            control_image=control_tensor,
            control_context_scale=control_context_scale,
            num_inference_steps=steps,
            width=width,
            height=height,
            guidance_scale=guidance_scale,
            strength=strength,
            num_images_per_prompt=num_images,
            generator=generator,
            output_type="pil",
            return_dict=True,
            comfyui_progressbar=True,
        )
        return (pil_to_comfy(_images_from_result(result)),)


class ZImageSDNQSamplerControl:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline": ("ZIMAGE_CONTROL_PIPELINE",),
                "control_image": ("IMAGE",),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 100}),
                "guidance_scale": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "control_context_scale": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 2.0, "step": 0.05}),
                "strength": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.01}),
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "control_after_generate": True,
                    },
                ),
                "num_images": ("INT", {"default": 1, "min": 1, "max": 8}),
            },
            "optional": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "sample"
    CATEGORY = "ZImage SDNQ/Samplers"

    def sample(
        self,
        pipeline: Dict[str, Any],
        control_image: torch.Tensor,
        prompt: str,
        negative_prompt: str,
        steps: int,
        guidance_scale: float,
        control_context_scale: float,
        strength: float,
        seed: int,
        num_images: int,
        image: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ):
        pipe = pipeline["pipeline"]
        device = pipeline.get("device", torch.device("cpu"))

        control_tensor = comfy_image_to_torch(control_image).to(device=device)
        image_tensor = None
        mask_tensor = None
        if image is not None:
            image_tensor = comfy_image_to_torch(image).to(device=device)
        if mask is not None:
            if image_tensor is None:
                raise ValueError("mask requires an image input for control inpaint.")
            mask_tensor = comfy_mask_to_torch(mask).to(device=device)

        if image_tensor is not None:
            height = image_tensor.shape[2]
            width = image_tensor.shape[3]
        else:
            height = control_tensor.shape[2]
            width = control_tensor.shape[3]

        seed = _resolve_seed(seed)
        generator = _make_generator(device, seed)

        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt if negative_prompt else None,
            image=image_tensor,
            mask_image=mask_tensor,
            control_image=control_tensor,
            control_context_scale=control_context_scale,
            num_inference_steps=steps,
            width=width,
            height=height,
            guidance_scale=guidance_scale,
            strength=strength,
            num_images_per_prompt=num_images,
            generator=generator,
            output_type="pil",
            return_dict=True,
            comfyui_progressbar=True,
        )
        return (pil_to_comfy(_images_from_result(result)),)


class ZImageSDNQClearCaches:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "clear_torch_cache": ("BOOLEAN", {"default": True}),
                "clear_pipeline_cache": ("BOOLEAN", {"default": False}),
                "clear_control_pipeline_cache": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "pipeline": ("ZIMAGE_PIPELINE",),
                "control_pipeline": ("ZIMAGE_CONTROL_PIPELINE",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "clear"
    CATEGORY = "ZImage SDNQ/Utilities"

    def clear(
        self,
        image: torch.Tensor,
        clear_torch_cache: bool,
        clear_pipeline_cache: bool,
        clear_control_pipeline_cache: bool,
        pipeline: Optional[Dict[str, Any]] = None,
        control_pipeline: Optional[Dict[str, Any]] = None,
    ):
        del pipeline
        del control_pipeline
        gc.collect()
        if clear_pipeline_cache:
            _clear_cached_pipeline()
        if clear_control_pipeline_cache:
            _clear_cached_control_pipeline()
        if clear_torch_cache:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        return (image,)


class ZImageSDNQCannyPreprocess:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "low_threshold": ("FLOAT", {"default": 0.4, "min": 0.01, "max": 0.99, "step": 0.01}),
                "high_threshold": ("FLOAT", {"default": 0.8, "min": 0.01, "max": 0.99, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "preprocess"
    CATEGORY = "ZImage SDNQ/Preprocessors"

    def preprocess(self, image: torch.Tensor, low_threshold: float, high_threshold: float):
        import kornia

        image_tensor = comfy_image_to_torch(image).to(dtype=torch.float32, device="cpu")
        edges = kornia.filters.canny(image_tensor, low_threshold, high_threshold)[1]
        edges = edges.repeat(1, 3, 1, 1).movedim(1, -1).clamp(0, 1)
        return (edges,)


class ZImageSDNQDepthPreprocess:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model": (["MiDaS_small", "DPT_Hybrid", "DPT_Large"], {"default": "MiDaS_small"}),
                "device": (["cpu", "auto", "mps", "cuda"], {"default": "cpu"}),
                "invert": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "preprocess"
    CATEGORY = "ZImage SDNQ/Preprocessors"

    def preprocess(self, image: torch.Tensor, model: str, device: str, invert: bool):
        target_device = resolve_device(device)
        depth_model, transform = _load_midas_model(model, target_device)
        pil_images = comfy_to_pil(image)
        depth_maps = []
        with torch.no_grad():
            for pil_image in pil_images:
                input_batch = transform(pil_image).unsqueeze(0).to(target_device)
                prediction = depth_model(input_batch)
                prediction = F.interpolate(
                    prediction.unsqueeze(1),
                    size=(pil_image.height, pil_image.width),
                    mode="bicubic",
                    align_corners=False,
                ).squeeze(1)
                depth = prediction[0].float().cpu()
                depth = depth - depth.min()
                denom = depth.max()
                if denom > 0:
                    depth = depth / denom
                if invert:
                    depth = 1.0 - depth
                depth_maps.append(depth)
        depth_tensor = torch.stack(depth_maps, dim=0)
        depth_tensor = depth_tensor.unsqueeze(1).repeat(1, 3, 1, 1).movedim(1, -1)
        return (depth_tensor,)


NODE_CLASS_MAPPINGS = {
    "ZImageSDNQPipelineLoader": ZImageSDNQPipelineLoader,
    "ZImageSDNQControlPipelineLoader": ZImageSDNQControlPipelineLoader,
    "ZImageSDNQLoRAApply": ZImageSDNQLoRAApply,
    "ZImageSDNQControlLoRAApply": ZImageSDNQControlLoRAApply,
    "ZImageSDNQSamplerT2I": ZImageSDNQSamplerT2I,
    "ZImageSDNQSamplerI2I": ZImageSDNQSamplerI2I,
    "ZImageSDNQSamplerInpaint": ZImageSDNQSamplerInpaint,
    "ZImageSDNQSamplerControl": ZImageSDNQSamplerControl,
    "ZImageSDNQClearCaches": ZImageSDNQClearCaches,
    "ZImageSDNQCannyPreprocess": ZImageSDNQCannyPreprocess,
    "ZImageSDNQDepthPreprocess": ZImageSDNQDepthPreprocess,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ZImageSDNQPipelineLoader": "ZImage SDNQ Loader",
    "ZImageSDNQControlPipelineLoader": "ZImage SDNQ Control Loader",
    "ZImageSDNQLoRAApply": "ZImage SDNQ LoRA Apply",
    "ZImageSDNQControlLoRAApply": "ZImage SDNQ Control LoRA Apply",
    "ZImageSDNQSamplerT2I": "ZImage SDNQ T2I Sampler",
    "ZImageSDNQSamplerI2I": "ZImage SDNQ I2I Sampler",
    "ZImageSDNQSamplerInpaint": "ZImage SDNQ Inpaint Sampler",
    "ZImageSDNQSamplerControl": "ZImage SDNQ Control Sampler",
    "ZImageSDNQClearCaches": "ZImage SDNQ Clear Caches",
    "ZImageSDNQCannyPreprocess": "ZImage SDNQ Canny Preprocess",
    "ZImageSDNQDepthPreprocess": "ZImage SDNQ Depth Preprocess",
}
