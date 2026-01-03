# ComfyUI Z-Image SDNQ

Custom ComfyUI nodes for running Z-Image Turbo with SDNQ quantization (q8/q4). Supports text-to-image, image-to-image, inpaint, ControlNet, and LoRA.

## Layout

- `core/`: device selection, SDNQ helpers, image conversion.
- `zimage/`: adapted Z-Image pipelines/models.
- `vendor/`: upstream snapshots for reference only.
- `workflows/`: minimal ComfyUI graphs.

## Model placement

Place models under ComfyUI's standard folders so they show up in dropdowns:

- Diffusers models:
  - `models/diffusers/Z-Image-Turbo-SDNQ-int8`
  - `models/diffusers/Z-Image-Turbo-SDNQ-uint4-svd-r32`
- ControlNet weights:
  - `models/controlnet/Z-Image-Turbo-Fun-Controlnet-Union-2.1-8steps.safetensors`

The loader dropdown enumerates `models/diffusers/**/model_index.json`.

## Workflows

Minimal graphs are in `custom_nodes/comfyui_zimage_sdnq/workflows/`:

- `zimage_sdnq_t2i.json`
- `zimage_sdnq_i2i.json`
- `zimage_sdnq_inpaint.json`
- `zimage_sdnq_control_canny.json`

## Notes

- On MPS, SDNQ quantized matmul is disabled automatically (Triton is not available). This is expected.
- Control-only runs use a full-white mask internally (no inpaint). Inpaint requires an explicit mask.
- If you want full determinism, set a fixed seed. The seed input is marked with ComfyUI's "control after generate" behavior.
