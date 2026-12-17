import math

import mlx.core as mx
from mlx import nn
from mlx.core.fast import scaled_dot_product_attention

from mflux.models.ideogram4.model.ideogram4_transformer.modulation import Ideogram4RMSNorm
from mflux.models.ideogram4.model.ideogram4_transformer.rope_embedder import Ideogram4MRoPE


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

    def __call__(self, x: mx.array, mask: mx.array | None, cos: mx.array, sin: mx.array) -> mx.array:
        b, n, d = x.shape
        q = self.norm_q(self.to_q(x).reshape(b, n, self.num_heads, self.head_dim)).transpose(0, 2, 1, 3)
        k = self.norm_k(self.to_k(x).reshape(b, n, self.num_heads, self.head_dim)).transpose(0, 2, 1, 3)
        v = self.to_v(x).reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        q, k = Ideogram4MRoPE.apply_rotary_pos_emb(q, k, cos, sin)
        out = scaled_dot_product_attention(q, k, v, scale=self.scaling, mask=mask)
        return self.to_out[0](out.transpose(0, 2, 1, 3).reshape(b, n, d))
