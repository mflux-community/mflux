# Comfy-Tatami PBR Variant (`mflux-generate-tatami`)

Pure Apple Silicon MLX port of [`Comfy-Org/Comfy-Tatami`](https://huggingface.co/Comfy-Org/Comfy-Tatami) (Apache-2.0) on top of `mflux`'s `QwenTransformer` and `QwenVAE`, turning one flat texture photo into 5 seamless 3D PBR maps (`basecolor`, `roughness`, `height` 16-bit, `ao`, `normal` OpenGL `+Y`).

## Key Design Decisions

- **No 7B text encoder required**: Loads the 3 official precomputed Marigold v2 conditionings (`7.5 MB`, `0.002s`), eliminating ~16 GB of memory and PyTorch runtime.
- **Complete Qwen LoRA mapping (`1446/1446` keys)**: Adds `img_in`, `txt_in`, and `norm_out.linear` to `QwenLoRAMapping` (fixes the 6 non-block keys dropped by previous block-only mappings).
- **Zero-reload hot-swapping**: Swaps all 5 rank-128 PBR LoRAs (`723` layers) in `0.43–0.70s` per map onto the resident transformer.
- **Torus RoPE + `SEAMLESS_PAD=18`**: Exact MLX port of circular RoPE attention (`< 1e-5` aligned shift invariance) plus periodic wrap padding for VAE encode/decode.
- **Hybrid `4/8-bit` rescue**: Uniform `4-bit` quantization collapses `img_mod_linear` into horizontal stripes (`8.57 dB` vs `q8`). Passing `--hybrid-q8-mod-path` lazily loads only the 60 `img_mod_linear` layers in `8-bit` via byte-offset safetensors reads, cutting MLX peak by `7.93 GB` while preserving near-identical PBR output (`33.79 dB` BaseColor, `1.85°` median normal diff vs `q8`).

## Usage

```bash
# 8-bit reference (recommended on 48GB+ Macs)
mflux-generate-tatami \
  --image input.png \
  --output-dir out/brick_q8 \
  --model-path /path/to/qwen_edit_2509_8bit \
  --tatami-assets /path/to/tatami_assets

# Hybrid 4/8-bit (saves 8.51 GB weights and 7.93 GB MLX peak, zero stripe collapse)
mflux-generate-tatami \
  --image input.png \
  --output-dir out/brick_hybrid \
  --model-path /path/to/qwen_edit_2509_4bit \
  --hybrid-q8-mod-path /path/to/qwen_edit_2509_8bit/transformer \
  --tatami-assets /path/to/tatami_assets
```

## M3 Max 128GB Benchmarks (`1024×1024`, 5 Maps, `tiling=on`, `vae_reuse=on`)

| Precision | Weights | 5-Map Time | Peak RSS | MLX Peak | Phys Footprint | BaseColor vs `q8` / GT |
|---|---:|---:|---:|---:|---:|---|
| **`hybrid_q4_mod8`** (clean) | **`13.20 GB`** | **`71.97s`** | **`15.02 GB`** | **`22.22 GB`** | `34.0 GB` | `33.79 dB` vs `q8` (`1.85°` med norm) |
| **`q8`** | `21.71 GB` | `76.19s` | `22.97 GB` | `30.15 GB` | `36.0 GB` | GT `22.69 dB`, `r=0.842` (`8.01°` med norm) |
| Uniform `q4` | `10.71 GB` | `74.71s` | `13.45 GB` | `20.64 GB` | `32.0 GB` | **`8.57 dB` (broken stripes)** |
| `q8` (`tiling=OFF`) | `21.71 GB` | `54.69s` | `22.87 GB` | `27.55 GB` | `32.0 GB` | Height X seam `14.0×` worse |

### Honest Caveats

- `Roughness` tends to skew higher (more matte) than artist-authored Poly Haven maps on both `red_brick_03` and `asphalt_02`.
- On very low-relief vertical-crack textures (`asphalt_02`), `Height` exhibits slow cross-crack drift (`r=-0.208`), while `Normal` remains crisp (`9.91°` median error, `seam_ratio 0.69–0.94`).
- Older `mflux` `0.16–0.21` exports dropped `norm_out.linear.bias`; place `norm_out_linear_bias.bin` inside `--tatami-assets` if using an older checkpoint.
- Attribution: evaluated on Poly Haven CC0 (`red_brick_03`, `asphalt_02`).
