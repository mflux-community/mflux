# Krea 2

This directory contains MFLUX's MLX implementation of **Krea 2 Turbo**
([`krea/Krea-2-Turbo`](https://huggingface.co/krea/Krea-2-Turbo)).

MFLUX supports [Krea 2 Turbo](https://huggingface.co/krea/Krea-2-Turbo) from Krea.ai — an
open-weights single-stream MMDiT built on the Qwen-Image stack (Qwen3-VL-4B text encoder,
Qwen-Image VAE). Turbo is a timestep-distilled 8-step checkpoint; see the
[Krea 2 technical report](https://www.krea.ai/blog/krea-2-technical-report) for details.

All the standard modes such as img2img, LoRA and quantizations are supported for this model.

![Krea 2 showcase](../../assets/krea2_example.jpg)

*Showcase collage: official style LoRAs from the
[Krea 2 LoRAs collection](https://huggingface.co/collections/krea/krea-2-loras)
(rainy window, neon drip, sunset blur, retro anime) plus a plain Turbo portrait — seed 42,
8 steps, q8.*

## Example

The following generates a photorealistic fox image with Turbo defaults (8 steps,
guidance 1.0, `er_sde` sampler):

```sh
mflux-generate-krea2 \
  --prompt "a photograph of a red fox sitting in a sunlit forest clearing, sharp focus, bokeh" \
  --width 1024 \
  --height 1024 \
  --seed 42 \
  --steps 8 \
  -q 8
```

Weights download automatically from [`krea/Krea-2-Turbo`](https://huggingface.co/krea/Krea-2-Turbo)
on first run (accept the model's terms and set a Hugging Face token if prompted).
No `--model` is needed; pass `--model /path/to/local/dir` only to use a local copy.
A checkpoint saved with `mflux-save` loads from its directory or its Hugging Face repo, e.g.
`--model mflux-community/krea-2-turbo-mflux-q4 --base-model krea-2`.

<details>
<summary>Python API</summary>

```python
from mflux.models.common.config import ModelConfig
from mflux.models.krea2 import Krea2

model = Krea2(
    model_config=ModelConfig.krea2(),
    quantize=8,
)
image = model.generate_image(
    seed=42,
    prompt="a photograph of a red fox sitting in a sunlit forest clearing, sharp focus, bokeh",
    num_inference_steps=8,
    width=1024,
    height=1024,
    guidance=1.0,
)
image.save("krea2_fox.png")
```

You can also call the steps of `mflux-generate-krea2` from Python. `Krea2Command` in `mflux.models.krea2.cli.krea2_generate` has `validate(args)`, `load(args)` and `generate(model, args, seed, prompt)`. They work like the Z-Image Turbo steps; the [Z-Image README](../z_image/README.md#z-image-turbo-example) has a full script and the rules for keeping a model loaded. `generate()` uses guidance 1.0 when `--guidance` is not set. Only the command line warns that `--negative-prompt` has no effect at that guidance. The model keeps each prompt's text features in `model.prompt_cache`, which grows by one entry per distinct combination of prompt, negative prompt and guidance. A process that stays up should clear it from time to time with `model.prompt_cache.clear()`, then `gc.collect()` and `mx.clear_cache()`.

</details>

## Image-to-image

Strength-based img2img via `--image` (or `--image-path` / `--image-strength`). The
init image is VAE-encoded, noised to the requested strength, then denoised with
your prompt. This differs from Krea's hosted **style-reference** path, which
feeds reference images through the Qwen3-VL vision tower.

```sh
mflux-generate-krea2 \
  --image path/to/photo.jpg 0.65 \
  --prompt "a pair of futuristic chrome sunglasses on a marble pedestal" \
  --steps 8 \
  --scheduler euler \
  -q 8
```

When `--image` is set, omitted `--width` / `--height` default to the source image
size (rounded to multiples of 16).

## LoRA

Krea 2 supports community LoRAs via `--lora-paths`. Train on
[`krea/Krea-2-Raw`](https://huggingface.co/krea/Krea-2-Raw), run on Turbo (Krea's
recommended workflow). Krea publishes nine official style adapters in the
[Krea 2 LoRAs collection](https://huggingface.co/collections/krea/krea-2-loras)
(`krea/Krea-2-LoRA-*`). Paths can be local files, Hugging Face repos, or
`org/repo:filename.safetensors` when a repo ships multiple adapters.

```sh
mflux-generate-krea2 \
  --prompt "A close-up portrait of a woman, glowing neon highlights and vivid paint dripping down her face. Textured abstract style" \
  --lora-paths krea/Krea-2-LoRA-neondrip \
  --lora-scales 1.0 \
  --steps 8 \
  -q 8
```

Supported export formats include official Krea (`transformer.*`), diffusers/PEFT
(`base_model.model.*`), Comfy (`diffusion_model.*`), and flat `lora_unet_*` keys.

> [!WARNING]
> Note: Krea 2 Turbo requires downloading model weights (~24 GB for `turbo.safetensors`
> plus text encoder and VAE, ~33 GB total on first run). Use `-q 8` at inference or save
> a quantized copy with `mflux-save`; see [quantization docs](../common/README.md#quantization).

## Streaming from the SSD (`--ssd-stream`)

`mflux-generate-krea2` supports `--ssd-stream` (Python: `ssd_stream=True`) on checkpoints saved in the
mflux layout (`mflux-save` or an `mflux-community` repo). The 36 Qwen3-VL text-encoder layers and the
28 transformer blocks run one at a time from the SSD. See
[SSD streaming](../common/README.md#ssd-streaming---ssd-stream) for how it works.

```sh
mflux-generate-krea2 \
  --model /path/to/krea2-mflux \
  --ssd-stream --mlx-cache-limit-gb 0.5 \
  --prompt "a photograph of a red fox sitting in a sunlit forest clearing, sharp focus, bokeh"
```

- `--ssd-stream` stops with an error before reading weights when combined with a quantizing
  `-q/--quantize` bit width (`3`–`8`), with `-q none` (`off`/`0`) on a built-in model name, with an
  explicit upstream repository id (`krea/Krea-2-Turbo` or `krea/Krea-2-Raw`), or with `--bake-lora`
  and a `--lora`. Stream a pre-quantized checkpoint without passing `-q`, or use `-q bf16` (`-q 16`)
  with a built-in model name to select the `mflux-community` bf16 repo. With `--ssd-stream`, the CLI
  keeps `--lora` as runtime layers unless `--bake-lora` is explicitly passed (in Python, pass
  `bake_lora=False`).
- `save_model()` raises on a streamed model.
- `mflux-generate-krea2-controlnet` does not support `--ssd-stream`.

## Depth ControlNet

`mflux-generate-krea2-controlnet` steers a Krea 2 Turbo image with the depth of a reference. It uses the
community depth ControlNet by Tanmay Patil
([`Patil/Krea-2-depth-controlnet`](https://huggingface.co/Patil/Krea-2-depth-controlnet)), which downloads
on first use (822 MB). The checkpoint was trained on Krea 2 Raw. Its model card says it works on Turbo too and
recommends Turbo, which is what this command runs.

```sh
mflux-generate-krea2-controlnet \
  --image-path path/to/photo.jpg \
  --prompt "a bronze statue of a tiger swimming, museum photo" \
  --save-depth-map \
  -q 8
```

- `--image-path` estimates the depth with Depth Pro. `--depth-image-path` takes a ready-made depth map
  instead (near is white, as in Depth-Anything-V2, which the ControlNet was trained on) and skips Depth Pro.
- `--controlnet-strength` scales the ControlNet's attention and MLP deltas (default 1.0). It is applied at
  load. At 0 the depth input is still used, so the image is not the plain Krea 2 one.
- `--controlnet-path` takes a local copy of the checkpoint or another repo.
- LoRAs work as with `mflux-generate-krea2`.

On the original checkpoint the ControlNet is merged into the weights at load, and `-q` quantizes after the
merge. A quantized save works too: pass it with `--model <path> --base-model krea-2-controlnet-depth`, and
the ControlNet runs as an adapter beside the quantized weights. On an M5 Max at 1024x1024 and 8 steps, `-q 8`
peaks at 29 GB with a depth map and 38 GB when Depth Pro estimates it; a `-q 6` save peaks at 27 GB. The depth map is always encoded in one pass,
so `--low-ram` tiles only the final decode and doesn't lower that peak.

## Training

Train a LoRA on **Krea 2 Raw** ([`krea/Krea-2-Raw`](https://huggingface.co/krea/Krea-2-Raw)),
the base checkpoint Krea recommends for finetuning, then run the trained adapter on Turbo. Pass a
config to `mflux-train`; for the images/captions folder layout see the common
[training docs](../common/README.md#training-lora).

```sh
mflux-train --config /path/to/train.json
```

A minimal config (QLoRA over the q8 base, attention + MLP on all 28 blocks):

```json
{
  "model": "krea-2-raw",
  "data": "/path/to/images",
  "seed": 42,
  "steps": 20,
  "guidance": 0.0,
  "quantize": 8,
  "max_resolution": 512,
  "training_loop": { "num_epochs": 16, "batch_size": 1 },
  "optimizer": { "name": "AdamW", "learning_rate": 2e-4 },
  "checkpoint": { "output_path": "output", "save_frequency": 96 },
  "lora_layers": { "targets": [
    { "module_path": "blocks.{block}.attn.wq",     "blocks": { "start": 0, "end": 28 }, "rank": 16 },
    { "module_path": "blocks.{block}.attn.wk",     "blocks": { "start": 0, "end": 28 }, "rank": 16 },
    { "module_path": "blocks.{block}.attn.wv",     "blocks": { "start": 0, "end": 28 }, "rank": 16 },
    { "module_path": "blocks.{block}.attn.wo", "blocks": { "start": 0, "end": 28 }, "rank": 16 },
    { "module_path": "blocks.{block}.mlp.gate",       "blocks": { "start": 0, "end": 28 }, "rank": 16 },
    { "module_path": "blocks.{block}.mlp.up",         "blocks": { "start": 0, "end": 28 }, "rank": 16 },
    { "module_path": "blocks.{block}.mlp.down",       "blocks": { "start": 0, "end": 28 }, "rank": 16 }
  ] }
}
```

Captions come from a sibling `.txt` per image (plain text, or an Ideogram-style JSON object whose
`high_level_description` is used). The base is quantized and only the LoRA trains over it (QLoRA),
with gradient checkpointing across the 28 blocks to keep memory in range. The trained adapter
loads on Turbo with `--lora-paths` (see [LoRA](#lora) above), Krea's recommended workflow.
