# Server retracing in the Z-Image `mx.compile` graph

## The problem

`ZImage._predict` returns `mx.compile(predict)` (`variants/z_image.py:270-272`). The DiT sequence
length is image tokens plus caption tokens. Image tokens depend only on resolution. Caption tokens
depend on prompt length, and `_patchify` pads them up to a multiple of 32 (`transformer.py:201`).
A new caption length therefore produces a new input shape.

Two exceptions matter for any measurement of this. First, `variants/z_image.py:270-272` returns the
uncompiled `predict` when `AppleSiliconUtil.is_m1_or_m2()` is true. That predicate tests for "max" or
"ultra" first. It returns false when either appears (`utils/apple_silicon.py:15-17`), so it is true
only for the base and Pro members of those two generations. Four chips skip `mx.compile` for `predict`: M1,
M1 Pro, M2 and M2 Pro. Every other chip takes the compiled path, including M1 Max, M1 Ultra, M2 Max
and M2 Ultra. A first-step measurement on one of those four says nothing about retracing of the
DiT graph, because `predict` never traces there. The scheduler step is a separate case and holds
only for the flow-match scheduler. Its `_step`
(`src/mflux/models/common/schedulers/flow_match_euler_discrete_scheduler.py:13`) is compiled with `shapeless=True` on every
chip, so those four chips still run one compiled function there. It does not retrace on a shape
change. Z-Image Turbo does not use it: with no guidance the default scheduler is `linear`
(`variants/z_image.py:81-82`), whose `step` is plain MLX operations
(`src/mflux/models/common/schedulers/linear_scheduler.py:70-72`) and has no compiled `_step`. The base `z-image` command sets
`flow_match_euler_discrete` (`cli/z_image_generate.py:56`).

Second, `--ssd-stream` skips the compile on every chip. `generate_image` passes
`compile_predict=not self.ssd_stream` (`variants/z_image.py:119`), and `_predict` returns the uncompiled
`predict` when that flag is false (`:270-272`). A first-step timing taken with `--ssd-stream` says
nothing about retracing, on any chip.

MLX recompiles a compiled function when an input shape changes. The `shapeless` option exists
specifically to stop that: `mx.compile(fun, shapeless=True)` is documented in
the `mx.compile` docstring in the installed MLX type stub (`mlx/core/__init__.pyi`) as "will not be recompiled when the input shape changes". A server that
serves varied prompts can pay a fresh trace on most requests without it.

No measurement of the retrace cost exists yet. Measure that before choosing an approach.

## Option 1: compile shapeless

Blockers are the places where a shape becomes a Python int. PR #1001 is merged, so these are the
reads on `main`. It removed the three reads that only sized the all-True masks, two of which varied
with caption length.

Reads that change with caption length, so these are the ones that matter per request:

| read | location |
|---|---|
| `cap_ori_len = cap_feats.shape[0]` | `transformer.py:201` |
| `batch_size, seq_len, _ = hidden_states.shape` | `attention.py:64` |
| `batch_size, seq_len, n_heads, head_dim = x.shape` | `attention.py:137` |

The last read sits in `apply_rotary_emb`, which only the composed path calls. The fused QK-norm and
RoPE path from PR #1009 skips it, and `--float32` and
`MFLUX_ZIMAGE_DISABLE_FUSED_QKNORM_ROPE=1` bring it back.

Reads that change only with resolution, so they are stable across prompts on a fixed-size server:

| read | location |
|---|---|
| `x_len = x_emb.shape[1]` | `transformer.py:138` |
| `C, F, H, W = image.shape` | `transformer.py:208` |
| `image_ori_len = image.shape[0]` | `transformer.py:217` |

Start with the caption-dependent reads. The ones in `attention.py` only build reshape targets, which
is the easiest case. Whether MLX accepts them under `shapeless` tracing is untested, so try it first
and read the error before refactoring anything. PR #1001 did not fix this problem on its own:
`cap_feats.shape[0]` and the `attention.py` unpacks still vary with prompt length.

## Option 2: bucket the caption length

Bucketing the padding modulus inside `_patchify` does **not** work. The trace key is the shape that
enters the compiled function, and `_patchify` runs inside it (`transformer.py:97`, padding at
`:201`). Coarsening the modulus therefore buys nothing on its own. Take 33 tokens and 45 tokens.
`(-33) % 32` is 31 and `(-45) % 32` is 19, so both pad to 64 and share a bucket. They still arrive at
`predict` as `(33, D)` and `(45, D)`, which are two trace keys. The padding has to happen before the
compiled call, on `text_encodings` in the caller, for bucketing to reduce traces at all.

That is a wider change than it sounds, because `cap_ori_len = cap_feats.shape[0]` (`:201`) is also how
the model learns which caption rows are real. If the caller pads first, those pad rows become real
rows: `cap_pos_ids` spreads over them, and `cap_pad_mask` marks none of them. So the caller must pass
the true length alongside the padded tensor, or the padding and position work has to move out of
`_patchify` altogether. Either way this is a signature change, not a constant change.

Two further costs. Extra pad tokens run through the whole network, and attention cost grows with the
square of the sequence length. Also, pad tokens are not excluded from attention. They take the pad
token embedding and then attend and are attended to, so a larger bucket changes the output image, not
just the runtime. A real pad-excluding mask would be needed to make bucketing output-neutral. It must keep the tokens
the model attends to today, which run up to the original length rounded up to a multiple of 32. It
may exclude only the padding added beyond that length. A mask that also excludes the existing
multiple-of-32 padding changes the output even with no bucketing. Either mask is a model-behaviour
change rather than a caching change.

If such a mask is ever added, keep it broadcast-shaped. Measured at S=4224, an additive or boolean
mask of shape `(1,1,1,S)` costs about 2.6% of the attention call, while a materialised
`(B,H,S,S)` mask costs about 11%. These are isolated attention-call measurements from one synthetic
benchmark (M4 Max, MLX 0.32.0, `spikes/zimage_dit/README.md`). The block-level mask cost did not
reproduce there: two runs disagreed in sign.

## How to measure it

Compare the first denoising step against later steps for a caption length the process has not seen.
That separates trace cost from step cost only if the scheduler is already warm. On the flow-match
scheduler, the first denoising step also calls the compiled `_step` for the first time
(`variants/z_image.py:136`, `src/mflux/models/common/schedulers/flow_match_euler_discrete_scheduler.py:132-134`). Run one
warm-up `step` call on the scheduler first, or use the `linear` scheduler, which has no compiled
step. Otherwise the first-versus-later difference includes scheduler compilation as well as the DiT
trace.

The measurement harness is on `main` at `spikes/zimage_dit/`. A prefill timer that records `prefill_s`
and `step1_excl_prefill_s` behind `MFLUX_TIMING=1` existed on a local branch
`improvement/z-image-perf-uplift`. That branch is not in this repo, and neither is its driver script
`tools/z_image_prefill_bench.py`. Add a timer to `main` before relying on those field names.

Also confirm whether a new `mx.compile` wrapper per `generate_image` call reuses the previous trace.
On the compiled path, `_predict` builds a fresh compiled function on every call
(`variants/z_image.py:119` calls it, and `:270-272` creates the `mx.compile` wrapper), so the
per-request cost may be larger than the per-caption-length cost.
