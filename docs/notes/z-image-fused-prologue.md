# Fusing the Z-Image attention prologue

## Status

PR #1009 is merged. Z-Image attention now does QK-RMSNorm, RoPE and the layout change in one Metal
pass. It reuses `fused_qk_norm_rope` from Qwen-Image 2.1
(`qwen21_fused_kernels.py`). The call is in `attention.py:80-91`. This note keeps the reasoning that
led to the port, and the checks a similar port needs.

## Why the change was worth trying

A measured breakdown of one Z-Image DiT block put the linear layers at about 81% of block time and
attention at about 17%, at S=4224. The rest is a small residual. It is computed by subtraction, so it
absorbs the error of both other terms.

The estimates vary across the measured configurations. The table in `spikes/zimage_dit/README.md` gives 3.8% at
S=1152, 1.4% at S=4224 (1024x1024) and 6.8% at S=5952 (about 1.5 MP). Treat these as estimates, not as
ceilings. The 1.4% value is smaller than the run-to-run band of about plus or minus 1.5% of block
time. Separate timings also do not prove that the costs add up inside one compiled block. Do not
quote 4.7%. That value is from an earlier draft and the measurement does not support it.

Figures from 2026-11-18 on an M4 Max, one compiled block at S=4224, random bf16 weights. The harness
is on `main` at `spikes/zimage_dit/`. Its README carries the result tables and their provenance.

## What PR #1009 measured

The port was measured, so these numbers replace the estimate above. On the PR's own run:

- Op time at 4224 tokens: 7.65 ms (old), 0.54 ms (fused).
- Image time for Z-Image Turbo q8 at 1024x1024, 8 steps: 46.05 s (old), 44.78 s (fused). That is
  1.27 s, or 2.8%, faster.
- Output in bf16 is bit-identical to the composed path, at the op level and at the attention level.

## How the three gaps were closed

1. **Epsilon.** The kernel took a fixed `1e-6`. It now takes `eps` as an argument. The kernel
   argument defaults to `1e-6`. The Z-Image constructor defaults to `eps=1e-5` (`attention.py:26`)
   and forwards `self.eps` (`attention.py:89`). A port must pass its own value. The value
   differs from `1e-5` if the constructor receives an override. The Qwen default is unchanged.
2. **Table layout.** The kernel reads `rope_cos` and `rope_sin` through their strides. Z-Image passes
   the two slice views `freqs_cis[..., 0]` and `freqs_cis[..., 1]` (`attention.py:85-86`).
3. **The `--float32` path.** The fused path is off when `self.float32` is set (`attention.py:76`),
   so that option keeps the composed path and its float32 RoPE output.

## Two limits to keep in mind

- **No gradient.** The kernel has no backward pass. `ZImageAttention.set_fused` switches it off
  (`attention.py:152`), and training uses the composed path.
- **Escape hatch.** `MFLUX_ZIMAGE_DISABLE_FUSED_QKNORM_ROPE=1` selects the composed path
  (`attention.py:15`, read at `:18-19`). A port to another model needs the same kind of switch.

## Pairing convention

An earlier analysis claimed Qwen rotates half the head while Z-Image rotates interleaved pairs. That
claim was wrong. Both rotate adjacent pairs, so no pairing change was needed.

- Kernel: `out[c] = nqa * cosine - nqb * sine` and `out[c + 1] = nqa * sine + nqb * cosine`, where
  `p = c / 2` (`qwen21_fused_kernels.py`).
- Z-Image composed path: reshape to `(..., head_dim // 2, 2)`, take `x[..., 0]` and `x[..., 1]`, and
  apply the same two formulas (`attention.py:137-146`).

## Tests

`tests/test_zimage_fused_qknorm_rope.py` compares the fused and composed paths.
`tests/test_qwen21_perf.py`, `TestFusedQkNormRopeKernel`, covers the kernel at head_dim 128. Keep the
bitwise comparison in any new test.
