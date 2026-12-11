import mlx.core as mx
from mlx import nn

from mflux.models.ideogram4.model.ideogram4_transformer.modulation import Ideogram4RMSNorm
from mflux.models.ideogram4_6.model.ideogram4_6_transformer.attention import Ideogram46Attention
from mflux.models.ideogram4_6.model.ideogram4_6_transformer.config import Ideogram46Config
from mflux.models.ideogram4_6.model.ideogram4_6_transformer.feed_forward import Ideogram46FeedForward


class Ideogram46Block(nn.Module):
    def __init__(self, c: Ideogram46Config) -> None:
        super().__init__()
        self.attention = Ideogram46Attention(c.emb_dim, c.num_heads)
        self.feed_forward = Ideogram46FeedForward(c.emb_dim, c.intermediate_size)
        self.attention_norm1 = Ideogram4RMSNorm(c.emb_dim, eps=c.norm_eps)
        self.ffn_norm1 = Ideogram4RMSNorm(c.emb_dim, eps=c.norm_eps)
        self.attention_norm2 = Ideogram4RMSNorm(c.emb_dim, eps=c.norm_eps)
        self.ffn_norm2 = Ideogram4RMSNorm(c.emb_dim, eps=c.norm_eps)
        self.adaln_modulation = nn.Linear(c.adanln_dim, 4 * c.emb_dim, bias=True)

    def __call__(
        self, x: mx.array, mask: mx.array | None, cos: mx.array, sin: mx.array, adaln_input: mx.array
    ) -> mx.array:
        scale_msa, gate_msa, scale_mlp, gate_mlp = mx.split(self.adaln_modulation(adaln_input), 4, axis=-1)
        attn = self.attention(self.attention_norm1(x) * (1.0 + scale_msa), mask, cos, sin)
        x = x + mx.tanh(gate_msa) * self.attention_norm2(attn)
        ffn = self.feed_forward(self.ffn_norm1(x) * (1.0 + scale_mlp))
        return x + mx.tanh(gate_mlp) * self.ffn_norm2(ffn)
