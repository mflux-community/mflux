import math
from dataclasses import dataclass

import mlx.core as mx
from mlx import nn
from mlx.core.fast import scaled_dot_product_attention

from mflux.models.common.config import ModelConfig
from mflux.models.ideogram4.model.ideogram4_transformer.modulation import (
    Ideogram4EmbedScalar,
    Ideogram4LayerNormNoAffine,
    Ideogram4RMSNorm,
)
from mflux.models.ideogram4.model.ideogram4_transformer.rope_embedder import Ideogram4MRoPE

LLM_TOKEN = 3
OUTPUT_IMAGE = 2
REFERENCE_LATENT = 5


@dataclass(slots=True)
class Ideogram46Config:
    emb_dim: int = 4608
    num_layers: int = 34
    num_heads: int = 18
    intermediate_size: int = 12288
    adanln_dim: int = 512
    in_channels: int = 128
    ref_in_channels: int = 512
    llm_features_dim: int = 4096 * 13
    rope_theta: int = 5_000_000
    mrope_section: tuple[int, ...] = (24, 20, 20)
    norm_eps: float = 1e-5


class Ideogram46Attention(nn.Module):
    # The diffusers checkpoint keeps q, k and v as separate projections, so the module does too.
    def __init__(self, hidden_size: int, num_heads: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scaling = 1.0 / math.sqrt(self.head_dim)
        self.to_q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.to_k = nn.Linear(hidden_size, hidden_size, bias=False)
        self.to_v = nn.Linear(hidden_size, hidden_size, bias=False)
        self.to_out = [nn.Linear(hidden_size, hidden_size, bias=False)]
        self.norm_q = Ideogram4RMSNorm(self.head_dim, eps=eps)
        self.norm_k = Ideogram4RMSNorm(self.head_dim, eps=eps)

    def __call__(self, x: mx.array, mask: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        b, n, d = x.shape
        q = self.norm_q(self.to_q(x).reshape(b, n, self.num_heads, self.head_dim)).transpose(0, 2, 1, 3)
        k = self.norm_k(self.to_k(x).reshape(b, n, self.num_heads, self.head_dim)).transpose(0, 2, 1, 3)
        v = self.to_v(x).reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        q, k = Ideogram4MRoPE.apply_rotary_pos_emb(q, k, cos, sin)
        out = scaled_dot_product_attention(q, k, v, scale=self.scaling, mask=mask)
        return self.to_out[0](out.transpose(0, 2, 1, 3).reshape(b, n, d))


class Ideogram46MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w2(nn.silu(self.w1(x)) * self.w3(x))


class Ideogram46Block(nn.Module):
    def __init__(self, c: Ideogram46Config) -> None:
        super().__init__()
        self.attention = Ideogram46Attention(c.emb_dim, c.num_heads)
        self.feed_forward = Ideogram46MLP(c.emb_dim, c.intermediate_size)
        self.attention_norm1 = Ideogram4RMSNorm(c.emb_dim, eps=c.norm_eps)
        self.ffn_norm1 = Ideogram4RMSNorm(c.emb_dim, eps=c.norm_eps)
        self.attention_norm2 = Ideogram4RMSNorm(c.emb_dim, eps=c.norm_eps)
        self.ffn_norm2 = Ideogram4RMSNorm(c.emb_dim, eps=c.norm_eps)
        self.adaln_modulation = nn.Linear(c.adanln_dim, 4 * c.emb_dim, bias=True)

    def __call__(self, x: mx.array, mask: mx.array, cos: mx.array, sin: mx.array, adaln_input: mx.array) -> mx.array:
        scale_msa, gate_msa, scale_mlp, gate_mlp = mx.split(self.adaln_modulation(adaln_input), 4, axis=-1)
        attn = self.attention(self.attention_norm1(x) * (1.0 + scale_msa), mask, cos, sin)
        x = x + mx.tanh(gate_msa) * self.attention_norm2(attn)
        ffn = self.feed_forward(self.ffn_norm1(x) * (1.0 + scale_mlp))
        return x + mx.tanh(gate_mlp) * self.ffn_norm2(ffn)


class Ideogram46EmbedScalar(Ideogram4EmbedScalar):
    def __init__(self, dim: int, input_range: tuple[float, float]) -> None:
        nn.Module.__init__(self)
        self.dim = dim
        self.range_min, self.range_max = input_range
        self.mlp_in = nn.Linear(dim, dim, bias=True)
        self.mlp_out = nn.Linear(dim, dim, bias=True)


class Ideogram46FinalLayer(nn.Module):
    def __init__(self, hidden_size: int, out_channels: int, adanln_dim: int) -> None:
        super().__init__()
        self.norm_final = Ideogram4LayerNormNoAffine(hidden_size, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)
        self.adaln_modulation = nn.Linear(adanln_dim, hidden_size, bias=True)

    def __call__(self, x: mx.array, c: mx.array) -> mx.array:
        return self.linear(self.norm_final(x) * (1.0 + self.adaln_modulation(nn.silu(c))))


class Ideogram46Transformer(nn.Module):
    def __init__(self, config: Ideogram46Config | None = None) -> None:
        super().__init__()
        c = self.config = config or Ideogram46Config()
        self.input_proj = nn.Linear(c.in_channels, c.emb_dim, bias=True)
        self.ref_latent_proj = nn.Linear(c.ref_in_channels, c.emb_dim, bias=True)
        self.llm_cond_norm = Ideogram4RMSNorm(c.llm_features_dim, eps=1e-6)
        self.llm_cond_proj = nn.Linear(c.llm_features_dim, c.emb_dim, bias=True)
        self.t_embedding = Ideogram46EmbedScalar(c.emb_dim, input_range=(0.0, 1.0))
        self.adaln_proj = nn.Linear(c.emb_dim, c.adanln_dim, bias=True)
        self.embed_image_indicator = nn.Embedding(2, c.emb_dim)
        self.reference_latent_indicator = nn.Embedding(2, c.emb_dim)
        self.rotary_emb = Ideogram4MRoPE(c.emb_dim // c.num_heads, c.rope_theta, c.mrope_section)
        self.layers = [Ideogram46Block(c) for _ in range(c.num_layers)]
        self.final_layer = Ideogram46FinalLayer(c.emb_dim, c.in_channels, c.adanln_dim)

    def embed_llm(self, llm_features: mx.array, indicator: mx.array) -> mx.array:
        # Independent of the timestep: callers project once per image instead of once per step.
        llm_mask = (indicator == LLM_TOKEN).astype(ModelConfig.precision)[..., None]
        return self.llm_cond_proj(self.llm_cond_norm(llm_features.astype(ModelConfig.precision) * llm_mask)) * llm_mask

    def __call__(
        self,
        *,
        x: mx.array,
        ref_latents: mx.array,
        t: mx.array,
        position_ids: mx.array,
        segment_ids: mx.array,
        indicator: mx.array,
        llm_features: mx.array | None = None,
        llm_embedding: mx.array | None = None,
    ) -> mx.array:
        dtype = ModelConfig.precision
        image_mask = (indicator == OUTPUT_IMAGE).astype(dtype)[..., None]
        ref_mask = (indicator == REFERENCE_LATENT).astype(dtype)[..., None]

        h = self.input_proj(x.astype(dtype) * image_mask) * image_mask
        h = h + self.ref_latent_proj(ref_latents.astype(dtype) * ref_mask) * ref_mask
        h = h + (llm_embedding if llm_embedding is not None else self.embed_llm(llm_features, indicator))
        h = h + self.embed_image_indicator((indicator == OUTPUT_IMAGE).astype(mx.int32))
        h = h + self.reference_latent_indicator((indicator == REFERENCE_LATENT).astype(mx.int32))

        t_cond = self.t_embedding(t.astype(dtype))
        if t.ndim == 1:
            t_cond = t_cond[:, None, :]
        adaln_input = nn.silu(self.adaln_proj(t_cond))

        cos, sin = self.rotary_emb(position_ids)
        cos, sin = cos.astype(h.dtype), sin.astype(h.dtype)
        same = segment_ids[:, :, None] == segment_ids[:, None, :]
        mask = mx.where(same[:, None], 0.0, -float("inf")).astype(h.dtype)
        for layer in self.layers:
            h = layer(h, mask, cos, sin, adaln_input)
        return self.final_layer(h, c=adaln_input).astype(mx.float32)
