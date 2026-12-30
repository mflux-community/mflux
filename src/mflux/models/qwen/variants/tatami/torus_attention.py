"""Exact MLX port of ComfyUI's torus RoPE seamless attention for Qwen-Image DiT.

Reference: Comfy-Org/ComfyUI comfy/ldm/modules/torus.py
Each ~16x16 query block (with golden-ratio per-layer phase offset) attends to all
image keys wrapped into a torus window centered on that block, plus text keys
shifted by the same offset. Text queries attend normally without wrapping.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
from mlx.core.fast import scaled_dot_product_attention

from mflux.models.qwen.model.qwen_transformer.qwen_attention import QwenAttention


def _torus_blocks(n: int, wrap: bool, layer: int) -> tuple[int, list[tuple[int, int, int]]]:
    if not wrap:
        return 0, [(0, n, 0)]
    blocks = min(n, max(2, n // 16))
    size = n // blocks
    phase = int(layer * 0.618034 * size) % size
    edges = [j * n // blocks for j in range(blocks + 1)]
    return phase, [(a, b, (a + b) // 2 + phase - n // 2) for a, b in zip(edges[:-1], edges[1:])]


def _axis_omegas(dim: int, theta: int = 10000) -> np.ndarray:
    scales = np.arange(0, dim, 2, dtype=np.float32) / dim
    return 1.0 / (theta**scales)


def _shift_cos_sin(
    dy: int,
    dx: int,
    axes_dim: tuple[int, int, int] = (16, 56, 56),
    theta: int = 10000,
) -> tuple[mx.array, mx.array]:
    """Return (cos, sin) arrays of shape (1, 1, 1, sum(axes_dim)//2) for a (dy, dx) RoPE shift."""
    c_f = np.ones(axes_dim[0] // 2, dtype=np.float32)
    s_f = np.zeros(axes_dim[0] // 2, dtype=np.float32)
    wy = _axis_omegas(axes_dim[1], theta)
    wx = _axis_omegas(axes_dim[2], theta)
    ang_y = dy * wy
    ang_x = dx * wx
    c = np.concatenate([c_f, np.cos(ang_y), np.cos(ang_x)], axis=0).astype(np.float32)
    s = np.concatenate([s_f, np.sin(ang_y), np.sin(ang_x)], axis=0).astype(np.float32)
    return mx.array(c)[None, None, None, :], mx.array(s)[None, None, None, :]


def _rotate_by(x_bhsd: mx.array, cos_s: mx.array, sin_s: mx.array) -> mx.array:
    """Apply complex-pair RoPE rotation to (B, H, ..., D) using (1, 1, 1, D//2) cos/sin."""
    x_f = x_bhsd.astype(mx.float32)
    pairs = mx.reshape(x_f, (*x_f.shape[:-1], -1, 2))
    xr = pairs[..., 0]
    xi = pairs[..., 1]
    out_r = xr * cos_s - xi * sin_s
    out_i = xr * sin_s + xi * cos_s
    return mx.reshape(mx.stack([out_r, out_i], axis=-1), x_bhsd.shape).astype(x_bhsd.dtype)


def _torus_img_attention(
    q_img_bhsd: mx.array,
    k_img_bhsd: mx.array,
    v_img_bhsd: mx.array,
    k_txt_bhsd: mx.array,
    v_txt_bhsd: mx.array,
    h: int,
    w: int,
    wrap_y: bool,
    wrap_x: bool,
    layer: int,
    scale_value: float,
    axes_dim: tuple[int, int, int] = (16, 56, 56),
    theta: int = 10000,
) -> mx.array:
    """Compute torus-wrapped attention for a single-frame (h*w) image token grid.

    All inputs are (B, H, L, D). Returns (B, H, h*w, D).
    """
    bsz, heads, _, dim = q_img_bhsd.shape
    phase_y, blocks_y = _torus_blocks(h, wrap_y, layer)
    phase_x, blocks_x = _torus_blocks(w, wrap_x, layer)

    # Reshape image tokens to (B, H, h, w, D) and roll queries so no block crosses the edge.
    qg = mx.reshape(q_img_bhsd, (bsz, heads, h, w, dim))
    if phase_y or phase_x:
        qg = mx.roll(qg, shift=(-phase_y, -phase_x), axis=(2, 3))
        if phase_y:
            cy, sy = _shift_cos_sin(h, 0, axes_dim, theta)
            q_top = qg[:, :, : h - phase_y, :, :]
            q_bot = _rotate_by(qg[:, :, h - phase_y :, :, :], cy.reshape(1, 1, 1, 1, -1), sy.reshape(1, 1, 1, 1, -1))
            qg = mx.concatenate([q_top, q_bot], axis=2)
        if phase_x:
            cx, sx = _shift_cos_sin(0, w, axes_dim, theta)
            q_left = qg[:, :, :, : w - phase_x, :]
            q_right = _rotate_by(qg[:, :, :, w - phase_x :, :], cx.reshape(1, 1, 1, 1, -1), sx.reshape(1, 1, 1, 1, -1))
            qg = mx.concatenate([q_left, q_right], axis=3)

    # Precompute image key rotations for period multiples my, mx in {-1, 0, +1}.
    k_img_grid = mx.reshape(k_img_bhsd, (bsz, heads, h, w, dim))
    k_img_shifted: dict[tuple[int, int], mx.array] = {(0, 0): k_img_grid}
    for my in (-1, 0, 1):
        for mx_m in (-1, 0, 1):
            if my == 0 and mx_m == 0:
                continue
            if (not wrap_y and my != 0) or (not wrap_x and mx_m != 0):
                continue
            cs, sn = _shift_cos_sin(my * h, mx_m * w, axes_dim, theta)
            k_img_shifted[(my, mx_m)] = _rotate_by(k_img_grid, cs.reshape(1, 1, 1, 1, -1), sn.reshape(1, 1, 1, 1, -1))

    # Coordinate indices for period-shift selection per query block.
    ys = np.arange(h)
    xs = np.arange(w)

    # Values never change across blocks.
    v_joint = mx.concatenate([v_txt_bhsd, v_img_bhsd], axis=2)

    row_outputs: list[mx.array] = []
    for y0, y1, sy_off in blocks_y:
        if sy_off >= 0:
            my_arr = np.where(ys < sy_off, 1, 0)
        else:
            my_arr = np.where(ys >= sy_off + h, -1, 0)

        col_outputs: list[mx.array] = []
        for x0, x1, sx_off in blocks_x:
            if sx_off >= 0:
                mx_arr = np.where(xs < sx_off, 1, 0)
            else:
                mx_arr = np.where(xs >= sx_off + w, -1, 0)

            # Build wrapped k_img by selecting each (ry, rx) from its period-shifted copy.
            my_grid = mx.array(my_arr[:, None])  # (h, 1)
            mx_grid = mx.array(mx_arr[None, :])  # (1, w)
            kw_img = k_img_shifted[(0, 0)]
            for (my, mx_m), k_rot in k_img_shifted.items():
                if my == 0 and mx_m == 0:
                    continue
                sel = ((my_grid == my) & (mx_grid == mx_m))[None, None, :, :, None]
                kw_img = mx.where(sel, k_rot, kw_img)

            kw_img_flat = mx.reshape(kw_img, (bsz, heads, h * w, dim))
            cs_t, sn_t = _shift_cos_sin(sy_off, sx_off, axes_dim, theta)
            kw_txt = _rotate_by(k_txt_bhsd, cs_t, sn_t)
            kw_joint = mx.concatenate([kw_txt, kw_img_flat], axis=2)

            qb = mx.reshape(qg[:, :, y0:y1, x0:x1, :], (bsz, heads, (y1 - y0) * (x1 - x0), dim))
            ob = scaled_dot_product_attention(qb, kw_joint, v_joint, scale=scale_value, mask=None)
            col_outputs.append(mx.reshape(ob, (bsz, heads, y1 - y0, x1 - x0, dim)))

        row_outputs.append(mx.concatenate(col_outputs, axis=3))

    out_grid = mx.concatenate(row_outputs, axis=2)
    if phase_y or phase_x:
        out_grid = mx.roll(out_grid, shift=(phase_y, phase_x), axis=(2, 3))
    return mx.reshape(out_grid, (bsz, heads, h * w, dim))


def make_torus_attention_call(
    attn: QwenAttention,
    grid_hw: tuple[int, int],
    wrap: tuple[bool, bool],
):
    """Wrap a QwenAttention instance's forward pass with torus RoPE seamless tiling."""
    orig_call = attn.__call__
    h, w = grid_hw
    wrap_y, wrap_x = wrap

    def torus_call(
        img_modulated: mx.array,
        txt_modulated: mx.array,
        encoder_hidden_states_mask: mx.array | None,
        image_rotary_emb: tuple[mx.array, mx.array],
        block_idx: int | None = None,
    ) -> tuple[mx.array, mx.array]:
        if not (wrap_y or wrap_x):
            return orig_call(img_modulated, txt_modulated, encoder_hidden_states_mask, image_rotary_emb, block_idx)

        img_query = attn.to_q(img_modulated)
        img_key = attn.to_k(img_modulated)
        img_value = attn.to_v(img_modulated)

        txt_query = attn.add_q_proj(txt_modulated)
        txt_key = attn.add_k_proj(txt_modulated)
        txt_value = attn.add_v_proj(txt_modulated)

        bsz = img_query.shape[0]
        img_len = img_query.shape[1]
        txt_len = txt_query.shape[1]
        assert img_len == h * w, f"Expected single-frame image tokens {h * w}, got {img_len}"

        img_query = mx.reshape(img_query, (bsz, img_len, attn.num_heads, attn.head_dim))
        img_key = mx.reshape(img_key, (bsz, img_len, attn.num_heads, attn.head_dim))
        img_value = mx.reshape(img_value, (bsz, img_len, attn.num_heads, attn.head_dim))

        txt_query = mx.reshape(txt_query, (bsz, txt_len, attn.num_heads, attn.head_dim))
        txt_key = mx.reshape(txt_key, (bsz, txt_len, attn.num_heads, attn.head_dim))
        txt_value = mx.reshape(txt_value, (bsz, txt_len, attn.num_heads, attn.head_dim))

        if attn.norm_q is not None:
            img_query = attn.norm_q(img_query)
        if attn.norm_k is not None:
            img_key = attn.norm_k(img_key)
        if attn.norm_added_q is not None:
            txt_query = attn.norm_added_q(txt_query)
        if attn.norm_added_k is not None:
            txt_key = attn.norm_added_k(txt_key)

        (img_cos, img_sin), (txt_cos, txt_sin) = image_rotary_emb
        img_query = QwenAttention._apply_rope_qwen(img_query, img_cos, img_sin)
        img_key = QwenAttention._apply_rope_qwen(img_key, img_cos, img_sin)
        txt_query = QwenAttention._apply_rope_qwen(txt_query, txt_cos, txt_sin)
        txt_key = QwenAttention._apply_rope_qwen(txt_key, txt_cos, txt_sin)

        q_img_bhsd = mx.transpose(img_query, (0, 2, 1, 3))
        k_img_bhsd = mx.transpose(img_key, (0, 2, 1, 3))
        v_img_bhsd = mx.transpose(img_value, (0, 2, 1, 3))
        q_txt_bhsd = mx.transpose(txt_query, (0, 2, 1, 3))
        k_txt_bhsd = mx.transpose(txt_key, (0, 2, 1, 3))
        v_txt_bhsd = mx.transpose(txt_value, (0, 2, 1, 3))

        scale_value = 1.0 / (attn.head_dim**0.5)

        # Text queries attend normally (ComfyUI torus_joint_attention "gaps").
        k_joint = mx.concatenate([k_txt_bhsd, k_img_bhsd], axis=2)
        v_joint = mx.concatenate([v_txt_bhsd, v_img_bhsd], axis=2)
        txt_out_bhsd = scaled_dot_product_attention(q_txt_bhsd, k_joint, v_joint, scale=scale_value, mask=None)

        # Image queries attend on the torus with golden-ratio block shifts.
        img_out_bhsd = _torus_img_attention(
            q_img_bhsd=q_img_bhsd,
            k_img_bhsd=k_img_bhsd,
            v_img_bhsd=v_img_bhsd,
            k_txt_bhsd=k_txt_bhsd,
            v_txt_bhsd=v_txt_bhsd,
            h=h,
            w=w,
            wrap_y=wrap_y,
            wrap_x=wrap_x,
            layer=block_idx or 0,
            scale_value=scale_value,
        )

        txt_out = mx.reshape(
            mx.transpose(txt_out_bhsd, (0, 2, 1, 3)), (bsz, txt_len, attn.num_heads * attn.head_dim)
        ).astype(txt_modulated.dtype)
        img_out = mx.reshape(
            mx.transpose(img_out_bhsd, (0, 2, 1, 3)), (bsz, img_len, attn.num_heads * attn.head_dim)
        ).astype(img_modulated.dtype)

        return attn.attn_to_out[0](img_out), attn.to_add_out(txt_out)

    return torus_call
