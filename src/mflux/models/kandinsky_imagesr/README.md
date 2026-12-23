# Kandinsky ImageSR 2.0

This directory contains MFLUX's native MLX implementation of **Kandinsky ImageSR 2.0** (4B) and **Kandinsky ImageSR 2.0 Flash** (2B) by [Kandinsky Lab](https://github.com/kandinskylab/kandinsky-image-sr).

Both models are prompt-free, deterministic one-step diffusion super-resolution and enhancement models built on Kandinsky 5 DiT with precomputed zero-text conditioning and visual modulation for 26 fixed timesteps, paired with the FLUX.1-schnell VAE. A single checkpoint handles native-resolution enhancement (`×1`) as well as `×2` and `×4` upscaling.

| Model | Alias(es) | HF Repo | Params | Size (BF16 / `-q 8`) | Mode |
| --- | --- | --- | --- | --- | --- |
| Kandinsky ImageSR 2.0 | `kandinsky-imagesr-2.0`, `kandinsky-imagesr`, `imagesr-2.0`, `imagesr` | `kandinskylab/Kandinsky-ImageSR-2.0` | 4B (50 blocks) | 8.10 GB / 4.41 GB | 1024 px tiled RGB + boundary-aware Hann blending |
| Kandinsky ImageSR 2.0 Flash | `kandinsky-imagesr-2.0-flash`, `kandinsky-imagesr-flash`, `imagesr-2.0-flash`, `imagesr-flash` | `kandinskylab/Kandinsky-ImageSR-2.0-Flash` | 2B (47 blocks) | 4.24 GB / 2.36 GB | Shared latent grid + 31×31 neighborhood attention + 5-level wavelet color correction |

## Upscale (`×4` default)

```sh
mflux-upscale-kandinsky-imagesr \
  --image-path "input.png" \
  --upscale-factor 4 \
  --creativity 4 \
  -q 8 \
  --output "output.png"
```

<details>
<summary>Python API</summary>

```python
from mflux.models.common.config import ModelConfig
from mflux.models.kandinsky_imagesr import KandinskyImageSR

model = KandinskyImageSR(
    model_config=ModelConfig.kandinsky_imagesr_2_0(),
    quantize=8,
)
image = model.generate_image(
    image_path="input.png",
    upscale_factor=4,
    creativity=4,
)
image.save("output.png")
```
</details>

## ImageSR 2.0 Flash (2B)

Pass `--model kandinsky-imagesr-2.0-flash` (or `--model imagesr-flash`) for the faster 2B Flash variant:

```sh
mflux-upscale-kandinsky-imagesr \
  --model kandinsky-imagesr-2.0-flash \
  --image-path "input.png" \
  --upscale-factor 4 \
  --creativity 4 \
  -q 8 \
  --output "output_flash.png"
```

<details>
<summary>Python API</summary>

```python
from mflux.models.common.config import ModelConfig
from mflux.models.kandinsky_imagesr import KandinskyImageSR

model = KandinskyImageSR(
    model_config=ModelConfig.kandinsky_imagesr_2_0_flash(),
    quantize=8,
)
image = model.generate_image(
    image_path="input.png",
    upscale_factor=4,
    creativity=4,
)
image.save("output_flash.png")
```
</details>

## Native-Resolution Enhancement (`×1`) & `×2` Upscaling

Use `--upscale-factor 1` to enhance and clean up an image at its original resolution, or `--upscale-factor 2` for `2×` upscaling:

```sh
mflux-upscale-kandinsky-imagesr \
  --image-path "input.png" \
  --upscale-factor 1 \
  --creativity 4 \
  --output "enhanced.png"
```

### Creativity vs. Raw Timestep

`--creativity` accepts integers `0..8` (default `4`). Lower levels preserve fine text and original pixels more closely; higher levels synthesize more high-frequency texture. Alternatively, pass a raw baked flow timestep with `--one-step-t` (mutually exclusive with `--creativity`).

| Factor | Default `t` (Creativity 4) | Calibrated Creativity `0..8` Range |
| ---: | ---: | ---: |
| `×1` | `0.05` | `0.005` – `0.118` |
| `×2` | `0.15` | `0.07` – `0.30` |
| `×4` | `0.244` | `0.17` – `0.38` |

## Save a Quantized Copy

Use `mflux-save` to write a quantized copy of either the 4B or Flash 2B model to disk, then pass that folder to `--model`:

```sh
mflux-save --model kandinsky-imagesr-2.0-flash --quantize 8 --path ~/models/kandinsky-imagesr-flash-q8
mflux-upscale-kandinsky-imagesr \
  --model ~/models/kandinsky-imagesr-flash-q8 \
  --image-path "input.png" \
  --upscale-factor 4 \
  --output "output.png"
```

## Upscale a Directory

Pass a directory (or multiple image paths) to `--image-path` to process all images in one model load:

```sh
mflux-upscale-kandinsky-imagesr \
  --model kandinsky-imagesr-2.0-flash \
  --image-path "./inputs" \
  --upscale-factor 2 \
  -q 8 \
  --output "upscaled.png"
```

## Notes

- **Prompt-free and deterministic:** Neither variant takes a text prompt or random noise seed; the same input and settings always produce the same output.
- **Shared VAE:** Reuses MFLUX's FLUX.1 VAE implementation (`scaling_factor=0.3611`, `shift_factor=0.0`, matching the upstream `KandinskyImageSRPipeline`).
- **Omitted upstream options:** The optional lossy `madebyollin/taef1` tiny autoencoder preview mode, GGUF/ConvRot CUDA kernels, and multi-GPU tile parallelism are not included in this MLX port.
- **Memory:** For large 4K/8K outputs, try `-q 8` or `-q 4`, `--low-ram`, or `--mlx-cache-limit-gb 16`.
