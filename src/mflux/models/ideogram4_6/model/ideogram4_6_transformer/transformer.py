import mlx.core as mx
from mlx import nn

from mflux.models.common.config import ModelConfig
from mflux.models.ideogram4.model.ideogram4_transformer.modulation import Ideogram4RMSNorm
from mflux.models.ideogram4.model.ideogram4_transformer.rope_embedder import Ideogram4MRoPE
from mflux.models.ideogram4_6.model.ideogram4_6_transformer.config import Ideogram46Config, Ideogram46TokenType
from mflux.models.ideogram4_6.model.ideogram4_6_transformer.modulation import (
    Ideogram46EmbedScalar,
    Ideogram46FinalLayer,
)
from mflux.models.ideogram4_6.model.ideogram4_6_transformer.transformer_block import Ideogram46Block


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
        llm_mask = (indicator == Ideogram46TokenType.LLM_TOKEN).astype(ModelConfig.precision)[..., None]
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
        is_image = indicator == Ideogram46TokenType.OUTPUT_IMAGE
        is_reference = indicator == Ideogram46TokenType.REFERENCE_LATENT
        image_mask = is_image.astype(dtype)[..., None]
        ref_mask = is_reference.astype(dtype)[..., None]

        h = self.input_proj(x.astype(dtype) * image_mask) * image_mask
        h = h + self.ref_latent_proj(ref_latents.astype(dtype) * ref_mask) * ref_mask
        h = h + (llm_embedding if llm_embedding is not None else self.embed_llm(llm_features, indicator))
        h = h + self.embed_image_indicator(is_image.astype(mx.int32))
        h = h + self.reference_latent_indicator(is_reference.astype(mx.int32))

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
