# Ideogram 4.6
This directory contains MFLUX's MLX implementation of **Ideogram 4.6 dev**.

MFLUX supports [Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) from Ideogram: a 9.3B-parameter single-stream transformer with a Qwen3-VL-8B text encoder and the FLUX.2 VAE. One model does text-to-image generation and editing with reference images. It runs 12 steps without guidance and is strong at rendering text inside images.

It is a different network from [Ideogram 4](../ideogram4/README.md) (one transformer, not two; plain prompts, not JSON captions; no classifier-free guidance), and it has its own commands.

**Supported in mflux:** text-to-image, editing with one or more reference images, snapback, quantization (`-q 4`, `-q 6`, `-q 8`), LoRA (including DoRA), `mflux-save`, `--low-ram`, stepwise output and metadata export.

**Not supported yet:** training, and the magic prompt (the LoRA in the Hugging Face repo that rewrites prompts).

![Ideogram 4.6 Example](../../assets/ideogram4_6.jpg)

*1024×1024, 12 steps, seed 42, bf16: the four prompts of the quantization table below.*

> [!WARNING]
> The weights are released under the [Ideogram 4.6 Non-Commercial License](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL): non-commercial use only. Read the license and accept it on the Hugging Face model page (and log in with `hf auth login`) before the first download. If you share a converted checkpoint, the license asks for a copy of the agreement and a notice file with it.

## Example

```sh
mflux-generate-ideogram4.6 \
  --prompt 'A hand-painted wooden shop sign that reads "FRESH BREAD" hanging above a bakery door, morning light' \
  --seed 42 \
  --width 1024 \
  --height 1024
```

`--steps` defaults to 12, the schedule the checkpoint was distilled for.

<details>
<summary>Python API</summary>

```python
from mflux.models.common.config import ModelConfig
from mflux.models.ideogram4_6 import Ideogram46

model = Ideogram46(model_config=ModelConfig.ideogram4_6_dev(), quantize=8)
image = model.generate_image(
    seed=42,
    prompt='A hand-painted wooden shop sign that reads "FRESH BREAD" hanging above a bakery door, morning light',
    width=1024,
    height=1024,
)
image.save("sign.png")
```
</details>

## Image sizes
- Width and height must be multiples of 16, each from 256 to 8192.
- The image may have at most 4096 × 4096 pixels in total, and an aspect ratio of at most 6:1.

The command checks these before it loads any weights.

## Editing with reference images
`mflux-generate-ideogram4.6-edit` takes one or more reference images and an instruction:

```sh
mflux-generate-ideogram4.6-edit \
  --image-paths sign.png \
  --prompt "Repaint the sign cobalt blue. Keep everything else the same." \
  --seed 7
```

- **Size.** Without `--width` and `--height` the result has the size of the first reference. To choose another size, pass both; each also takes a scale factor of the first reference (`--width 2x --height 2x`). Without them, the size limits above apply to the size the model generates at, not to the result: a reference over 4096 × 4096 pixels is scaled down to that, the size is rounded down to multiples of 32 (multiples of 16 when 32 would break a limit), and the image is then resized to the reference size. A 257 × 257 reference is generated at 256 × 256 and comes back at 257 × 257. A reference smaller than 256 pixels on a side, or with an aspect ratio over 6:1, needs an explicit size.
- **References.** Each reference is resized to multiples of 32 (at most 4096 × 4096 pixels). One token is 32 × 32 pixels, and all references together may use at most 20480 tokens, which is about 20 images of 1024 × 1024.
- **Snapback.** When the result has the size of the first reference, mflux restores the reference where the edit did not change it. A pixel counts as changed when the blurred difference between the result and the reference is 15 or more (of 255). Around the changed areas the result fades into the reference over 60 pixels, so only pixels further than that from any change are exactly the reference; nearer ones are a blend. `--no-snapback` returns the model output as it is. Snapback does not run when the output size differs from the reference.
- **Metadata.** The sidecar records whether the edit followed the reference size and whether snapback was asked for, and `--config-from-metadata` repeats both.

The command checks the sizes and the reference token budget before it loads any weights.

<details>
<summary>Python API</summary>

```python
from mflux.models.common.config import ModelConfig
from mflux.models.ideogram4_6 import Ideogram46Edit

model = Ideogram46Edit(model_config=ModelConfig.ideogram4_6_dev(), quantize=8)
image = model.generate_image(
    seed=7,
    prompt="Repaint the sign cobalt blue. Keep everything else the same.",
    image_paths=["sign.png"],
)
image.save("sign_blue.png")
```
</details>

## Quantization
Measured on an M4 Pro (64 GB) at 1024×1024, 12 steps, with MLX 0.32.0. The times are the generation time without the model load:

| | On disk (`mflux-save`) | Peak memory | Peak memory with `--low-ram` | Time per image |
|---|---|---|---|---|
| bf16 | – | 34.2 GB | 34.2 GB | 146 s |
| `-q 8` | 18 GB | 20.1 GB | 19.0 GB | 166 s |

Over four prompts (a shop sign, a concert poster, a portrait and a product photograph, seed 42, MLX 0.32.5) the PSNR of the 8-bit image against the bf16 one was 19 to 33 dB, 25.7 dB on average. The 8-bit images differ from the bf16 ones in layout detail, not in quality: the requested text was correct in all eight images. `-q 4` and `-q 6` were not measured.

Quantization saves memory, not time. Save a quantized model once and load it from disk:

```sh
mflux-save --model ideogram-4.6-dev --quantize 8 --path ~/models/ideogram-4.6-dev-q8
mflux-generate-ideogram4.6 --model ~/models/ideogram-4.6-dev-q8 --prompt "..."
```

The two Ideogram 4.6 commands load a saved model from any directory. `mflux-check model` identifies a saved model by its directory name, so keep `ideogram-4.6` or `ideogram4.6` in the name (or pass `--base-model ideogram-4.6-dev`). The VAE is not quantized.

> [!WARNING]
> mflux downloads about 35 GB for the bf16 checkpoint.

## LoRA

Both commands take `--lora-paths` and `--lora-scales`:

```sh
mflux-generate-ideogram4.6 \
  --prompt 'cel-shaded anime style illustration of a girl with a red umbrella at a rainy train station' \
  --lora-paths ideogram4.6-anime-classic-hd.safetensors \
  --seed 3
```

Adapters saved by ComfyUI and ai-toolkit name the attention as Ideogram's fused `attention.qkv` and `attention.o`; diffusers-style files use `to_q`/`to_k`/`to_v` and `to_out.0`. Both load. DoRA adapters (a `.dora_scale` next to the LoRA matrices) are applied with their magnitudes.

## Notes
- `--negative-prompt` is not supported and exits with an error. The model has no classifier-free guidance.
- `--guidance` and `--scheduler` are ignored with a warning.
- The VAE decodes the full image at full precision. `--vae-tiling` does not change the decode; in the edit command it still tiles the encode of the reference images.
- Both commands accept `--model ideogram-4.6-dev` (default; aliases `ideogram4.6-dev`, `ideogram-4.6`, `ideogram4.6`). The Ideogram 4 names belong to `mflux-generate-ideogram4`.
- The VAE is the FLUX.2 VAE.
- The model keeps the text features in `model.prompt_cache`, one entry per distinct prompt (about 0.2 MB per prompt token). A long-lived Python process that runs many prompts can empty it with `model.prompt_cache.clear()`.
- Results depend on the MLX version: the same seed gave a different picture on MLX 0.32.0 and on 0.32.5.
- Slow golden tests run at 512×512 or smaller: `tests/image_generation/test_generate_image_ideogram4_6.py`.
- The transformer, the weight layout and snapback come from the first MLX port by [@felix-ab](https://github.com/felix-ab) ([felix-ab/mflux@ideogram-4.6](https://github.com/felix-ab/mflux/tree/ideogram-4.6)).
