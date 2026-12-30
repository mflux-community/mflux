# Ming-Image

Ming-Image Design generates **RGBA** images from text prompts for posters, cards, UI layouts and typography.

| Checkpoint | `--model` names |
|---|---|
| [0.1 Design](https://huggingface.co/inclusionAI/Ming-Image-0.1-Design) (default) | `ming-image-design`, `ming-image`, `ming-design`, `ming` |
| [0.2 Design](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design) | `ming-image-0.2-design`, `ming-image-0.2`, `ming-image-0-2`, `ming-0.2` |

Both versions use the same architecture. Version 0.2 updates the DiT, connector and projection heads.

| Part | Architecture | Size |
|---|---|---|
| Text encoder | Ling-mini-2.0 (`bailing_moe_v2`): 20 layers, 256 experts (top-8, 1 shared), 3D `video_rope` | ~16B (1.4B active) |
| Connector | Qwen2-1.5B stack run bidirectionally over 256 learned query tokens | 1.5B |
| DiT | Z-Image single-stream DiT (30 layers + 2+2 refiners, dim 3840) | 6.15B |
| VAE | Qwen-Image VAE retrained for RGBA | 0.25B |

The prompt is encoded twice: the 256 query tokens' final states go through the connector
(`cap_feats`), and the prompt tokens' hidden states from layers 5, 12 and 20 are projected
straight to DiT width (`cap_feats_2`). The DiT reuses the Z-Image blocks and weight layout.
The Qwen2.5 ViT inside the checkpoint's `mllm/` folder is not used for text-to-image and is
never loaded.

## Select a version

Omit `--model` to use 0.1. To select 0.2, use the following command.

> **Storage and memory:** Each upstream checkpoint contains about 53 GB of weights.
> Both versions load the upstream weights before quantization, even with `-q`.
> On a Mac with limited memory, use a model that you saved on a larger machine.

```sh
mflux-generate-ming \
  --model ming-image-0.2-design \
  --prompt "A minimalist poster that says HELLO MAC" \
  --width 1024 --height 1024 \
  --steps 12 \
  --seed 42
```

Output PNGs keep the alpha channel. Pass `--flatten-alpha` for an RGB image on white.
For a local checkpoint, replace the model name with the folder path. If its name does not
identify the version, add `--base-model ming-image-0.2-design` for 0.2.

Defaults follow the official pipeline: 12 steps (the schedule's last step has sigma 0, so 11
DiT evaluations), guidance 1.0 (CFG off; `--guidance` > 1 uses the official zeroed-condition
negative), and the flow-match Euler schedule with the checkpoint's static shift of 6. The
model was trained on aspect-ratio buckets around 1024² and 2048²; any size that is a multiple
of 16 works.

## Quantization

The [MFLUX community](https://huggingface.co/models?author=mflux-community&search=ming)
publishes pre-quantized checkpoints for 0.1 only. Neither version selects these automatically.
Use `--model` with the saved folder or an explicit repository ID to load a pre-quantized model.

For upstream weights, `-q` accepts 3, 4, 5, 6 or 8 bits. The text encoder uses the same
level unless you pass `--text-encoder-quantize`. The routers, norms, learned query tokens
and projection heads stay in full precision.

```sh
# 8-bit DiT and connector, 4-bit MoE text encoder
mflux-generate-ming --model ming-0.2 --prompt "A poster that says HELLO MAC" -q 8 --text-encoder-quantize 4
```

To save a model, allow space for both the original weights and the saved copy.

```sh
mflux-save --model ming-image-0.2-design --path ming-image-0.2-design-q8 -q 8
mflux-generate-ming --model ./ming-image-0.2-design-q8 --prompt "A poster that says HELLO MAC"
```

`mflux-save` uses one level for all eligible layers. To save a mixed model, pass
`quantize=8, text_encoder_quantize=4` to the Python constructor below and call
`model.save_model(path)`. Each layer reloads at its stored precision.

The CLI encodes the prompt once and frees the text encoder before denoising, so peak memory
is the larger of the two stages rather than their sum.

## Measurements for 0.1 Design

These size, quality and performance results apply to 0.1 only. At 4 bits the 0.1 DiT
can break strokes in large letters. For typography, keep the DiT at 8 bits.

| Text encoder bits (DiT q8) | Size on disk | Fidelity vs official (same noise) |
|---|---|---|
| 8 | 25.2 GB | matches |
| 6 | 21.2 GB | matches |
| 5 | 19.3 GB | matches (recommended for 24 GB Macs) |
| 4 | 17.3 GB | clean typography, but scene details drift |

### Performance

Base M4 Mac mini (10-core GPU, 24 GB), q8 DiT + q5 text encoder, 12 steps:

| Stage | Time | Peak GPU memory |
|---|---|---|
| Prompt encode (then released) | 4 s warm, 18 s cold disk cache | 12.5 GB |
| 512² denoise + decode | 63 s | 9.8 GB |
| 1024² denoise + decode | 4–4.5 min | 14.5 GB |

The DiT is compute-bound on this GPU (~20 s per step at 1024²); `mx.compile` does not change it.

### Fidelity notes

Verified stage by stage against tensors dumped from the official PyTorch pipeline (cosine
similarity, bf16): DiT step outputs 0.9999+, VAE 0.99999, connector 0.9999; the text
encoder's hidden states match to within the official model's own eager-vs-flash-attention
spread. Two upstream behaviours are reproduced on purpose:

- The official pipeline encodes the prompt under `torch.autocast(bfloat16)`, which makes the
  MoE router's logits, sigmoid scores and `scores + expert_bias` bf16 (group sums and mixing
  weights stay float32). With expert biases near 17.25 most experts tie at bf16 resolution and
  `torch.topk` resolves ties towards the lower index. `LingGate` reproduces this exactly;
  routing in float32 selects noticeably different experts.
- The scheduler's `use_dynamic_shifting` override in the official code never reaches the
  frozen config, so the effective schedule is the static shift of 6.

## Python API

Use `MingImage()` for 0.1. For 0.2, pass its model configuration explicitly.

<details>
<summary>Generate with 0.2</summary>

```python
from mflux.models.common.config import ModelConfig
from mflux.models.ming_image import MingImage

model = MingImage(model_config=ModelConfig.ming_image_0_2_design())
image = model.generate_image(
    seed=42,
    prompt="A minimalist poster that says HELLO MAC",
    width=1024,
    height=1024,
    num_inference_steps=12,
)
image.save(path="ming.png")
```

</details>
