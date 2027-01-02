# FLUX 3 Image Klein
This directory contains MFLUX's MLX implementation of **FLUX 3 Image Klein**.

MFLUX supports [FLUX 3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein) (distilled, 16 steps) and [FLUX 3 Image Klein Base](https://huggingface.co/black-forest-labs/flux-3-image-klein-base) (undistilled, 50 steps with guidance) from Black Forest Labs. It is a 5.6B-parameter transformer with a Qwen3-VL-4B text encoder. One model does text-to-image generation, single-reference editing and multi-reference composition (up to 10 reference images). It also reads bounding boxes in the prompt and renders text inside images.

All the standard modes of mflux apply: quantization (`-q 4`, `-q 6`, `-q 8`), `mflux-save`, `--low-ram`, metadata export and `--config-from-metadata`, and `--compute-precision float16`.

![FLUX 3 Image Klein Example](../../assets/flux3_klein.jpg)

*Distilled model, 1024×1024, 16 steps: the bakery prompt below, an oil-painting lighthouse, a bison in a geothermal landscape and a fox in snow.*

> [!WARNING]
> The weights are released under the [FLUX Kommunity License v.1.0](https://huggingface.co/black-forest-labs/flux-3-image-klein-base/blob/main/LICENSE.md): non-commercial use, plus commercial output generation by Qualifying Users (less than US$5M gross annualized revenue, including affiliates), subject to the license terms. Read the license and accept it on the Hugging Face model page (and log in with `hf auth login`) before the first download. The Qwen3-VL text encoder is under Apache-2.0.

## Example
The following uses the distilled model (16 steps, no guidance) for a text-to-image generation:

```sh
mflux-generate-flux3 \
  --prompt "A cozy corner bakery storefront in the early morning, a wooden sign above the door reading 'MORNING GLORY BAKERY' in cream-colored letters, a window full of fresh bread and pastries, warm light inside, wet cobblestone street, photograph" \
  --seed 3 \
  --width 1024 \
  --height 1024
```

`--steps` defaults to 16. Width and height must be multiples of 16.

<details>
<summary>Python API</summary>

```python
from mflux.models.common.config import ModelConfig
from mflux.models.flux3.variants import Flux3Klein

model = Flux3Klein(model_config=ModelConfig.flux3_image_klein())
image = model.generate_image(
    seed=3,
    prompt="A cozy corner bakery storefront in the early morning, a wooden sign above the door reading 'MORNING GLORY BAKERY' in cream-colored letters, a window full of fresh bread and pastries, warm light inside, wet cobblestone street, photograph",
    width=1024,
    height=1024,
)
image.save("bakery.png")
```
</details>

## Base model example
The Base checkpoint is undistilled. It runs 50 steps with classifier-free guidance (`--guidance` defaults to 3.5), so every step is two transformer passes. It is meant for fine-tuning and research; for generating and editing images use the distilled model.

```sh
mflux-generate-flux3 \
  --model flux3-image-klein-base \
  --prompt "A wide-angle photograph of a lone American bison in a misty geothermal landscape, half hidden by white steam, a slate-blue stream and evergreens fading into the mist behind. Muted, cool palette, soft overcast light." \
  --seed 0
```

For the distilled model `--guidance` has no effect and mflux prints a warning.

## Image-conditioned editing
`mflux-generate-flux3-edit` takes one to ten reference images. The width and height default to the size of the first reference (a single reference is cropped back to its own aspect ratio); pass `--width` and `--height` to choose another size.

![FLUX 3 Image Klein Edit Example](../../assets/flux3_klein_edit.jpg)

Edit with a single reference, here as a full caption of the result (the golden test of this repository runs this edit):

```sh
mflux-generate-flux3-edit \
  --image-paths dog.jpg \
  --prompt "A golden retriever puppy sitting upright on a gray stone patio at night under a full moon, holding a yellow tulip in its mouth, cool blue moonlight, deep shadows, stars in the sky above dark cypress trees and a wooden lattice fence, photograph" \
  --seed 42
```

Combine several references (the picture above: a fox, a scarf and the result):

```sh
mflux-generate-flux3-edit \
  --image-paths fox.png scarf.png \
  --prompt "A red fox sitting in fresh snow at the edge of a pine forest, wearing the dark green wool scarf with a cream stripe wrapped around its neck, soft morning light, shallow depth of field." \
  --seed 1
```

<details>
<summary>Python API</summary>

```python
from mflux.models.common.config import ModelConfig
from mflux.models.flux3.variants import Flux3KleinEdit

model = Flux3KleinEdit(model_config=ModelConfig.flux3_image_klein())
image = model.generate_image(
    seed=1,
    prompt="A red fox sitting in fresh snow at the edge of a pine forest, wearing the dark green wool scarf with a cream stripe wrapped around its neck, soft morning light, shallow depth of field.",
    image_paths=["fox.png", "scarf.png"],
)
image.save("fox_scarf.png")
```
</details>

## Writing prompts
The caption controls the composition; reference images anchor content but do not lock structure. The model card recommends:

- **Write full scene captions** (framing, subject, background, lighting). A short prompt gives generic output, and a one-line instruction such as "make it blue" reframes the whole shot.
- **For edits, describe the target image** as a complete caption of the reference with the edit folded in, like the examples above. For style, describe attributes (palette, stroke, texture) rather than naming an artwork.
- **mflux does not rewrite prompts.** The reference code runs a separate prompt upsampler (`black-forest-labs/flux-3-image-klein-pup`) that turns a short request into a full caption. You can use it yourself, or write the caption by hand.

### Bounding boxes
For layout control, append a JSON list of elements to the caption. Each box is `[top, left, bottom, right]` on a 0 to 1000 grid, and the caption tags the element with `<id>`. There is no flag for this; the list is part of the prompt:

```sh
mflux-generate-flux3 \
  --prompt 'Minimalist graphic illustration featuring a black silhouette of a person <silhouette_1> centered against a solid, vibrant chartreuse background <background_1>. The figure is captured in a dynamic, mid-stride running pose, facing toward the left side of the frame. [{"id": "background_1", "bbox": [0, 0, 1000, 1000], "desc": "A flat field of neon yellow-green with a subtle paper texture and fine, organic grain."}, {"id": "silhouette_1", "bbox": [150, 150, 850, 850], "desc": "A black silhouette of a person in motion, made of dense stippled ink."}]' \
  --seed 1
```

For edits by box, refer to the n-th reference as `<ref_image_n>` and give each element `from`, `src_bbox` and `tgt_bbox` (a `null` target removes the element). Boxes set placement and scale, not a hard mask. See the [BFL documentation](https://docs.bfl.ai/flux_3/flux3_image_bounding_boxes) for the full format.

## LoRA
Both commands take `--lora PATH [SCALE]` (repeatable) and `--no-bake-lora`, as described in the [common README](../common/README.md#lora-basics). mflux reads FLUX 3 LoRAs in the BFL key names that ComfyUI and ai-toolkit write (`diffusion_model.content_mode_blocks.image.0.q_proj.lora_A.weight`, `single_blocks.N.mlp_in`, ...), in diffusers/PEFT names (`transformer.mode_blocks.image.0.attn.to_q.lora_A.weight`), and in kohya `lora_unet_` names, on every linear layer of the transformer. For example, [ausboss/FLUX-3-Image-Klein-Outpaint-LoRA](https://huggingface.co/ausboss/FLUX-3-Image-Klein-Outpaint-LoRA) extends a picture padded with flat gray `#808080`:

```sh
mflux-generate-flux3-edit \
  --image-paths padded.png \
  --lora ausboss/FLUX-3-Image-Klein-Outpaint-LoRA 1.5 \
  --prompt "Outpaint the image: replace the solid gray areas with a seamless continuation of the scene, keeping the existing picture unchanged. Scene: A tiger swimming in a calm jungle river, lush green ferns and trees on both banks, warm sunlight through the canopy" \
  --seed 42 -q 8
```

On a picture padded on the left and the top (distilled model, `-q 8`, seed 42), the original part moved by 86 px without the LoRA (the model zoomed in by 7%) and by 0 px with it. A LoRA trained on the distilled model that also adapts `ref_time_in` (the target time embedding) cannot load on the Base model, which has no such layer, and stops with an error.

A LoRA extracted from the difference between Base and the distilled model, such as [WAS/flux3_klein](https://huggingface.co/WAS/flux3_klein), also changes the q and k norm scales of each attention, with ComfyUI `.diff` keys (`diffusion_model.single_blocks.0.norm.query_norm.diff`). mflux adds these to the norms when it bakes the LoRA, which is the default. Such a LoRA moves the weights of Base toward the distilled model, so use it with `--model flux3-image-klein-base`. Base keeps its own layers and its default steps and guidance; for the distilled model itself, use the default model without the LoRA. On the distilled model, the LoRA adds the difference a second time. With `--no-bake-lora`, such a LoRA stops with an error before it changes the model.

## LoRA training

Use `mflux-train` with `flux3-image-klein-base` to train a text-to-image LoRA locally on Apple Silicon. The
[Q8 training example](../common/training/_example/train_flux3_klein_base.json) uses 512 px, gradient checkpointing,
and a disk cache for encoded data. Use MLX 0.32.4 or later for the memory-efficient attention backward pass.

Copy the JSON example to your training directory. Set `data` to a folder of training images with matching
`.txt` scene captions, and set `checkpoint.output_path` to the directory for outputs. The example uses the
community Q8 weights. Set `model_path` to your local Q8 checkpoint if you already have it.

```sh
mflux-train --config /path/to/train_flux3_klein_base.json --dry-run
mflux-train --config /path/to/train_flux3_klein_base.json
mflux-train --resume /path/to/checkpoint.zip
```

Train with unquantized, 4-bit, or 8-bit weights. Set `training_loop.timestep_type` to `sigmoid` (default),
`shift`, or `uniform`. Klein Base samples continuous noise levels, so omit `timestep_low` and `timestep_high`.
Training previews use the Base guidance default of 3.5 when `guidance` is omitted or set to `null`.
An explicit value, including `0.0`, overrides the default.
The [common training guide](../common/README.md#training-lora) covers data layout and checkpoint files.

From the training output directory, extract the adapter from its checkpoint ZIP. Replace `0000050` in both filenames
with the seven-digit step number of the checkpoint you want to use.

```sh
unzip checkpoints/0000050_checkpoint.zip 0000050_adapter.safetensors
```

Load the extracted adapter on the Base or Distilled checkpoint. This command uses Distilled and applies the adapter
as runtime layers at strength 0.75.

```sh
mflux-generate-flux3 --model flux3-image-klein -q 8 --no-bake-lora \
  --lora ./0000050_adapter.safetensors 0.75 \
  --seed 42 --prompt "A lighthouse on a cliff above the sea at dawn."
```

## Quantization
`-q 4`, `-q 6` and `-q 8` quantize the model when it loads. Measured on an M4 Pro (64 GB), distilled model, 1024×1024, 16 steps, seed fixed. The PSNR compares each image with the unquantized one (the quantized images look clean; the difference is in fine detail):

| | On disk (`mflux-save`) | Peak memory | Time per step | PSNR vs bf16 |
|---|---|---|---|---|
| bf16 | – | 30.7 GB | 6.4 s | – |
| `-q 8` | 9.2 GB | 22.8 GB | 7.0 s | 44.5 dB |
| `-q 6` | 7.1 GB | 20.6 GB | 7.1 s | 28.2 dB |
| `-q 4` | 5.0 GB | 18.5 GB | 7.0 s | 25.2 dB |

These peaks were measured with the earlier full-image VAE decode. The [VAE decode](#vae-decode) now needs less memory, so the peaks are lower.

Quantization saves memory, not time. Save a quantized model once and load it from disk:

```sh
mflux-save --model flux3-image-klein --quantize 4 --path ~/models/flux3-klein-q4
mflux-generate-flux3 --model ~/models/flux3-klein-q4 --prompt "..."
```

> [!IMPORTANT]
> A saved model is identified by its directory name. A saved **Base** model loads as the distilled model unless its directory name contains `flux3-klein-base` or `flux-3-image-klein-base` (or another alias of the Base entry), or you pass `--base-model flux3-klein-base`. For example, save Base to `~/models/flux3-klein-base-q8`.

## VAE decode
FLUX 3 decodes the image in bf16 row strips of 128 rows. Each GroupNorm uses statistics from the full image, so the strips do not change the colours, and the image has no seams. The decoder releases the temporary data of each block before the next block starts, and the attention runs in chunks of 4096 queries.

Measured as a decode of saved latents, with only the VAE loaded (`-q 8` latents, 14 prompts, MLX 0.32.0). The 2048×2048 peaks of the earlier decode and of `--vae-full-precision` come from an M4 Pro with 64 GB:

| Decode | Peak at 1024×1024 | Peak at 2048×2048 | Time at 1024×1024 | PSNR vs earlier decode |
|---|---|---|---|---|
| Earlier full-image decode | 13.8 GB | 52.5 GB | 1.0 s | – |
| Earlier `--vae-tiling` | 4.3 GB | – | 1.4 s | 26–35 dB (visible colour shift) |
| Default (strips) | 1.6 GB | 5.6 GB | 1.3 s | 43–52 dB |
| `--vae-full-precision` | 8.6 GB | approximately 34 GB | 1.1 s | identical on the Macs tested |

- `--vae-full-precision` decodes each block on the full image, at the precision of the earlier decode. The earlier decode and this mode both change each GroupNorm output to bf16. On the M4 Macs tested, the pixels were identical to the earlier decode. Other chips can round differently: an M5 Pro gave 43.6 dB. The metadata records the flag, so `--config-from-metadata` uses it again.
- At 2048×2048, `--vae-full-precision` needs approximately 34 GB for the decode. It does not fit on a Mac with 32 GB or 36 GB. Use the default decode on these Macs.
- `--vae-tiling` and `--vae-tile-size` do not change the decode, and the CLI shows a warning. In `mflux-generate-flux3-edit` they still tile the encode of the reference images. This saves little memory: approximately 0.6 GB with one 1024×1024 reference.
- `--low-ram` still releases the text encoder and the transformer before the decode. It does not change the decode.

## Speed and size
- Distilled, 1024×1024, bf16: about 105 s per image including model load on an M4 Pro (6.4 s per step).
- Base, 1024×1024: about 630 s for text-to-image and about 1400 s for an edit with one reference.
- `--compute-precision float16` runs attention and feed-forward in float16 (no inf/NaN at 1024²; PSNR against bf16 of 39 to 49 dB). It is meant for Apple M1-family GPUs, see the [common README](../common/README.md#float16-compute-apple-m1-family).

> [!WARNING]
> mflux downloads about 20 GB per checkpoint: the transformer (11.1 GB), the text encoder (8.9 GB) and the VAE (0.3 GB). The Hugging Face repositories also hold the BFL-format `model.safetensors` and `ae.safetensors` (about 11 GB more) that mflux does not fetch. The distilled and the Base checkpoint are separate downloads. Use quantization for smaller sizes on disk and in memory.

## Streaming from the SSD (`--ssd-stream`)
`mflux-generate-flux3` and `mflux-generate-flux3-edit` support `--ssd-stream` (Python: `ssd_stream=True`) on checkpoints saved in the mflux layout (`mflux-save` or an `mflux-community` repo). The Qwen3-VL text-encoder layers and the transformer's per-mode and single-stream blocks run one at a time from the SSD. See [SSD streaming](../common/README.md#ssd-streaming---ssd-stream) for how it works.

```sh
mflux-generate-flux3 \
  --model /path/to/flux3-klein-mflux \
  --ssd-stream --mlx-cache-limit-gb 0.5 \
  --prompt "A red fox sitting in fresh snow at the edge of a pine forest."
```

- `--ssd-stream` stops with an error before reading weights when combined with a quantizing `-q/--quantize` bit width (`3`–`8`), with `-q none` (`off`/`0`) on a built-in model name, with an explicit upstream repository id (`black-forest-labs/flux-3-image-klein` or `black-forest-labs/flux-3-image-klein-base`), or with `--bake-lora` and a `--lora`. Stream a pre-quantized checkpoint without passing `-q`, or use `-q bf16` (`-q 16`) with a built-in model name to select the `mflux-community` bf16 repo. With `--ssd-stream`, the CLI keeps `--lora` as runtime layers unless `--bake-lora` is explicitly passed (in Python, pass `bake_lora=False`).
- `--compute-precision` is applied before wrapping, so streamed weights are cast to the layer's compute dtype as they load.
- `save_model()` raises on a streamed model.

## Notes
- `--negative-prompt` is not supported and exits with an error.
- `--guidance` only matters for the Base checkpoint. The distilled checkpoint ignores it with a warning.
- Both commands accept `--model flux3-image-klein` (default, aliases `flux3-klein`, `flux3`, `flux-3-image-klein`) and `--model flux3-image-klein-base` (aliases `flux3-klein-base`, `flux3-base`, `flux-3-image-klein-base`).
- The VAE is the FLUX.2 VAE (identical weights).
- Not ported from the reference implementation: the prompt upsampler (a separate 18.8 GB model), the NSFW safety classifier, and the FP8 and NVFP4 transformer variants.
- Slow golden tests run at 512×512 or smaller: `tests/image_generation/test_generate_image_flux3_klein.py` and `..._flux3_klein_edit.py`.
