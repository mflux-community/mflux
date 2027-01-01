# DreamLite2

Pure Apple Silicon MLX implementation of [ByteDance/DreamLite2](https://huggingface.co/ByteDance/DreamLite2) (0.39B Hybrid U-DiT + `Qwen3.5-0.8B` text tower + `TAEF2` tiny autoencoder), supporting text-to-image, single-image instruction editing, freehand annotation editing, and multi-image reference composition (up to 4 images).

> **License note**: DreamLite2 code is Apache-2.0; upstream model weights are **CC-BY-NC-4.0** (non-commercial use only).

## Variants

| Model | Alias | Default steps | Guidance |
| --- | --- | ---: | --- |
| `DreamLite2-base` | `dreamlite2` | 20 | CFG (`--guidance 7.5` T2I; `--text-guidance 4.0 --image-guidance 1.5` edit/compose) |
| `DreamLite2-mobile` | `dreamlite2-mobile` | 4 | CFG-free (distilled) |

## Usage

### Text-to-image

```sh
mflux-generate-dreamlite2 \
  --model-path ./models/DreamLite2-mobile \
  --base-model dreamlite2-mobile \
  --prompt "Editorial portrait behind vertical ribbed glass, soft daylight" \
  --width 1024 \
  --height 1024 \
  --seed 42 \
  --output out.png
```

### Single-image editing, freehand annotations, and 4-image composition

```sh
mflux-generate-dreamlite2-edit \
  --model-path ./models/DreamLite2-base \
  --base-model dreamlite2 \
  --image-paths scene.jpg dog.jpg bag.jpg camera.jpg \
  --prompt "Keep image 1 as the base scene. Place the dog from image 2 beside the bag from image 3 and camera from image 4." \
  --seed 42 \
  --output composed.png
```

### Quantization

Pass `--quantize 8` or `--quantize 4` to quantize linear transformer and `Qwen3.5-0.8B` layers while keeping conditioning MLPs, norms, and `TAEF2` dense.

## Notes

- Use `dreamlite2-mobile` (4 steps) for fast text-to-image and single-image edits.
- Use `dreamlite2` (`base`, 20 steps with 3-branch CFG) for multi-image composition (3–4 references), where distilled 4-step sampling can distort fine object geometry.
- Requires `--model-path` pointing at either `DreamLite2-base/` or `DreamLite2-mobile/` downloaded from `ByteDance/DreamLite2`.
