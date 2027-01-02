import mlx.core as mx
from mlx import nn

from mflux.models.dreamlite.model.dreamlite_unet.timestep_embedding import DreamLiteTimestepEmbedding
from mflux.models.dreamlite2.model.dreamlite2_transformer.rope import PlainFFN, apply_rope


class DreamLite2RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,)) if elementwise_affine else None

    def __call__(self, x: mx.array) -> mx.array:
        val = x.astype(mx.float32)
        normed = val * mx.rsqrt(mx.mean(val * val, axis=-1, keepdims=True) + self.eps)
        if self.weight is not None:
            normed = normed * self.weight.astype(mx.float32)
        return normed.astype(x.dtype)


class DreamLite2ConvNeXtBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        kernel_size: int = 7,
        ffn_ratio: int = 3,
        time_emb_dim: int | None = None,
        eps: float = 1e-6,
    ):
        super().__init__()
        padding = kernel_size // 2
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=padding, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=eps)
        self.pw1 = nn.Linear(dim, ffn_ratio * dim)
        self.act = nn.GELU()
        self.pw2 = nn.Linear(ffn_ratio * dim, dim)
        self.film = [nn.SiLU(), nn.Linear(time_emb_dim, 2 * dim)] if time_emb_dim is not None else None

    def __call__(self, x: mx.array, time_emb: mx.array | None = None) -> mx.array:
        # Operates directly in NHWC layout inside the Down/Up wing
        h = self.dwconv(x)
        h = self.pw2(self.act(self.pw1(self.norm(h))))
        if self.film is not None and time_emb is not None:
            scale_shift = self.film[1](self.film[0](time_emb))
            scale, shift = mx.split(scale_shift, 2, axis=-1)
            h = h * (1.0 + scale[:, None, None, :]) + shift[:, None, None, :]
        return x + h


class DreamLite2AdaLayerNormSingle(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.emb = DreamLite2TimestepEmbWrapper(embedding_dim)
        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, 6 * embedding_dim, bias=True)

    def __call__(self, timestep: mx.array, hidden_dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
        proj = DreamLiteTimestepEmbedding.sinusoidal(timestep, 256).astype(hidden_dtype)
        embedded = self.emb.timestep_embedder(proj)
        return self.linear(self.silu(embedded)), embedded


class DreamLite2TimestepEmbWrapper(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.timestep_embedder = DreamLiteTimestepEmbedding(256, embedding_dim)


class DreamLite2TextProjection(nn.Module):
    def __init__(self, in_features: int, hidden_size: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_features, hidden_size, bias=True)
        self.linear_2 = nn.Linear(hidden_size, hidden_size, bias=True)

    def __call__(self, caption: mx.array) -> mx.array:
        return self.linear_2(nn.gelu_approx(self.linear_1(caption)))


class DreamLite2SelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        head_dim: int,
        bias: bool = False,
        out_bias: bool = True,
        qk_norm: str | None = "rms_norm",
        norm_eps: float = 1e-6,
        full_attention: bool = False,
    ):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.full_attention = full_attention
        self.scale = head_dim**-0.5
        inner = heads * head_dim
        self.to_q = nn.Linear(dim, inner, bias=bias)
        self.to_k = nn.Linear(dim, inner, bias=bias)
        self.to_v = nn.Linear(dim, inner, bias=bias)
        self.norm_q = DreamLite2RMSNorm(head_dim, eps=norm_eps) if qk_norm == "rms_norm" else None
        self.norm_k = DreamLite2RMSNorm(head_dim, eps=norm_eps) if qk_norm == "rms_norm" else None
        self.to_out = [nn.Linear(inner, dim, bias=out_bias)]

    def __call__(
        self,
        hidden_states: mx.array,
        image_rotary_emb: tuple[mx.array, mx.array] | None = None,
    ) -> mx.array:
        orig_dtype = hidden_states.dtype
        batch, seq_len, _ = hidden_states.shape
        q = self.to_q(hidden_states).reshape(batch, seq_len, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.to_k(hidden_states).reshape(batch, seq_len, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.to_v(hidden_states).reshape(batch, seq_len, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        if self.norm_q is not None:
            q = self.norm_q(q)
        if self.norm_k is not None:
            k = self.norm_k(k)

        if self.full_attention:
            if image_rotary_emb is not None:
                cos, sin = image_rotary_emb
                q, k = apply_rope(q, k, cos, sin)
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
            out = out.transpose(0, 2, 1, 3).reshape(batch, seq_len, -1).astype(orig_dtype)
            return self.to_out[0](out)

        # SANA linear attention with 3D M-RoPE on numerator only, accumulated strictly in float32
        q_pos = nn.elu(q.astype(mx.float32)) + 1.0
        k_pos = nn.elu(k.astype(mx.float32)) + 1.0
        v_f32 = v.astype(mx.float32)
        if image_rotary_emb is not None:
            cos, sin = image_rotary_emb
            q_rot, k_rot = apply_rope(q_pos, k_pos, cos, sin)
        else:
            q_rot, k_rot = q_pos, k_pos

        kv = v_f32.transpose(0, 1, 3, 2) @ k_rot
        num = kv @ q_rot.transpose(0, 1, 3, 2)
        k_sum = mx.sum(k_pos, axis=2, keepdims=True).transpose(0, 1, 3, 2)
        den = mx.maximum(mx.sum(q_pos.transpose(0, 1, 3, 2) * k_sum, axis=2, keepdims=True), 1e-6)
        out = (num / den).transpose(0, 1, 3, 2).transpose(0, 2, 1, 3).reshape(batch, seq_len, -1)
        out = self.to_out[0](out.astype(orig_dtype))
        if orig_dtype == mx.float16:
            out = mx.clip(out, -65504.0, 65504.0)
        return out


class DreamLite2CrossAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        cross_attention_dim: int,
        heads: int,
        head_dim: int,
        bias: bool = True,
        out_bias: bool = True,
        qk_norm: str | None = "rms_norm",
        norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.scale = head_dim**-0.5
        inner = heads * head_dim
        self.to_q = nn.Linear(dim, inner, bias=bias)
        self.to_k = nn.Linear(cross_attention_dim, inner, bias=bias)
        self.to_v = nn.Linear(cross_attention_dim, inner, bias=bias)
        self.norm_q = DreamLite2RMSNorm(head_dim, eps=norm_eps) if qk_norm == "rms_norm" else None
        self.norm_k = DreamLite2RMSNorm(head_dim, eps=norm_eps) if qk_norm == "rms_norm" else None
        self.to_out = [nn.Linear(inner, dim, bias=out_bias)]

    def __call__(
        self,
        hidden_states: mx.array,
        encoder_hidden_states: mx.array,
        attention_mask: mx.array | None = None,
    ) -> mx.array:
        orig_dtype = hidden_states.dtype
        batch, q_len, _ = hidden_states.shape
        kv_len = encoder_hidden_states.shape[1]
        q = self.to_q(hidden_states).reshape(batch, q_len, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.to_k(encoder_hidden_states).reshape(batch, kv_len, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.to_v(encoder_hidden_states).reshape(batch, kv_len, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        if self.norm_q is not None:
            q = self.norm_q(q)
        if self.norm_k is not None:
            k = self.norm_k(k)

        mask = None
        if attention_mask is not None:
            mask = attention_mask[:, None, None, :].astype(q.dtype)
            mask = mx.broadcast_to(mask, (batch, 1, q_len, kv_len))
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(batch, q_len, -1).astype(orig_dtype)
        return self.to_out[0](out)


class DreamLite2TransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        num_cross_attention_heads: int,
        cross_attention_head_dim: int,
        cross_attention_dim: int,
        attention_bias: bool = False,
        attention_out_bias: bool = True,
        norm_elementwise_affine: bool = False,
        norm_eps: float = 1e-6,
        mlp_ratio: float = 2.5,
        qk_norm: str | None = "rms_norm",
        full_attention: bool = False,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, affine=False, eps=norm_eps)
        self.attn1 = DreamLite2SelfAttention(
            dim=dim,
            heads=num_attention_heads,
            head_dim=attention_head_dim,
            bias=attention_bias,
            out_bias=attention_out_bias,
            qk_norm=qk_norm,
            norm_eps=norm_eps,
            full_attention=full_attention,
        )
        self.norm2 = nn.LayerNorm(dim, affine=norm_elementwise_affine, eps=norm_eps)
        self.attn2 = DreamLite2CrossAttention(
            dim=dim,
            cross_attention_dim=cross_attention_dim,
            heads=num_cross_attention_heads,
            head_dim=cross_attention_head_dim,
            bias=True,
            out_bias=attention_out_bias,
            qk_norm=qk_norm,
            norm_eps=norm_eps,
        )
        self.ff = PlainFFN(dim, mlp_ratio=mlp_ratio)
        self.scale_shift_table = mx.zeros((6, dim))

    def __call__(
        self,
        hidden_states: mx.array,
        encoder_hidden_states: mx.array,
        encoder_attention_mask: mx.array | None,
        timestep_proj: mx.array,
        image_rotary_emb: tuple[mx.array, mx.array] | None,
    ) -> mx.array:
        batch = hidden_states.shape[0]
        chunks = mx.split(self.scale_shift_table[None] + timestep_proj.reshape(batch, 6, -1), 6, axis=1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = chunks

        norm_h = (self.norm1(hidden_states) * (1.0 + scale_msa) + shift_msa).astype(hidden_states.dtype)
        hidden_states = hidden_states + gate_msa * self.attn1(norm_h, image_rotary_emb=image_rotary_emb)

        hidden_states = hidden_states + self.attn2(hidden_states, encoder_hidden_states, encoder_attention_mask)

        norm_h = (self.norm2(hidden_states) * (1.0 + scale_mlp) + shift_mlp).astype(hidden_states.dtype)
        return hidden_states + gate_mlp * self.ff(norm_h)
