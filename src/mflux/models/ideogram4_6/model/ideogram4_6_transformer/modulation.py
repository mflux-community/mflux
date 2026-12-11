import mlx.core as mx
from mlx import nn

from mflux.models.ideogram4.model.ideogram4_transformer.modulation import (
    Ideogram4EmbedScalar,
    Ideogram4LayerNormNoAffine,
)


class Ideogram46EmbedScalar(Ideogram4EmbedScalar):
    # The Ideogram 4 embedding with plain linear layers: the 4.6 checkpoint is bf16, not fp8.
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
