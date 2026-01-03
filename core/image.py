"""Image conversion helpers."""

from __future__ import annotations

from typing import Iterable, List, Sequence

import numpy as np
import torch
from PIL import Image


def _ensure_batch(images: torch.Tensor) -> torch.Tensor:
    if images.dim() == 3:
        return images.unsqueeze(0)
    if images.dim() != 4:
        raise ValueError(f"Expected image tensor with 3 or 4 dims, got {images.shape}")
    return images


def comfy_to_pil(images: torch.Tensor) -> List[Image.Image]:
    images = _ensure_batch(images).detach().cpu().clamp(0, 1)
    np_images = (images * 255.0).round().to(torch.uint8).numpy()
    pil_images = []
    for image in np_images:
        if image.shape[-1] == 1:
            pil_images.append(Image.fromarray(image[:, :, 0], mode="L"))
        elif image.shape[-1] == 4:
            pil_images.append(Image.fromarray(image, mode="RGBA"))
        else:
            pil_images.append(Image.fromarray(image[:, :, :3], mode="RGB"))
    return pil_images


def comfy_image_to_torch(images: torch.Tensor) -> torch.Tensor:
    images = _ensure_batch(images).detach().clamp(0, 1)
    if images.shape[-1] not in {1, 3, 4}:
        raise ValueError(f"Expected IMAGE with 1/3/4 channels, got {images.shape}")
    images = images[..., :3]
    return images.permute(0, 3, 1, 2).contiguous()


def comfy_mask_to_torch(mask: torch.Tensor) -> torch.Tensor:
    if mask.dim() == 2:
        mask = mask.unsqueeze(0)
    if mask.dim() != 3:
        raise ValueError(f"Expected MASK with 2 or 3 dims, got {mask.shape}")
    mask = mask.detach().clamp(0, 1)
    return mask.unsqueeze(1).contiguous()


def pil_to_comfy(images: Sequence[Image.Image]) -> torch.Tensor:
    np_images = []
    for image in images:
        if image.mode != "RGB":
            image = image.convert("RGB")
        np_images.append(np.asarray(image, dtype=np.float32) / 255.0)
    return torch.from_numpy(np.stack(np_images, axis=0))
