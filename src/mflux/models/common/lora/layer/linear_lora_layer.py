import math

import mlx.core as mx
from mlx import nn

from mflux.models.common.lora.layer.dense_weight import dense_weight


class LoRALinear(nn.Module):
    @staticmethod
    def from_linear(
        linear: nn.Linear | nn.QuantizedLinear,
        r: int = 16,
        scale: float = 1.0,
    ):
        output_dims, input_dims = linear.weight.shape
        if isinstance(linear, nn.QuantizedLinear):
            input_dims = input_dims * 32 // linear.bits
        lora_lin = LoRALinear(
            input_dims=input_dims,
            output_dims=output_dims,
            r=r,
            scale=scale,
        )
        lora_lin.linear = linear
        return lora_lin

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        r: int = 8,
        scale: float = 1.0,
        bias: bool = False,
    ):
        super().__init__()
        self.linear = nn.Linear(input_dims, output_dims, bias=bias)
        self.scale = scale
        scale = 1 / math.sqrt(input_dims)

        self.lora_A = mx.random.uniform(
            low=-scale,
            high=scale,
            shape=(input_dims, r),
        )
        # Zero B so that a new adapter starts as the identity (Hu et al. 2021, section 4.1).
        self.lora_B = mx.zeros((r, output_dims))
        # DoRA magnitude, one value per output row (Liu et al. 2024). None for a plain LoRA.
        self.dora_scale = None

    def delta_weight(self, base_weight: mx.array | None = None, dtype: mx.Dtype | None = None) -> mx.array:
        # The weight delta at scale 1, shaped like the base weight. With DoRA it is the
        # decomposed weight minus the base, so scale s moves the base s of the way there,
        # as LoKrLinear does. dtype, when given, is the precision of the product.
        lora_a, lora_b = self.lora_A, self.lora_B
        if dtype is not None:
            lora_a, lora_b = lora_a.astype(dtype), lora_b.astype(dtype)
        delta = mx.transpose(mx.matmul(lora_a, lora_b))
        if self.dora_scale is None:
            return delta
        if base_weight is None:
            base_weight = dense_weight(self.linear)
        if delta.shape != base_weight.shape:
            # The sum below would broadcast a delta of one column over every input column.
            raise ValueError(
                f"DoRA shape mismatch: base weight {base_weight.shape} vs adapter delta {delta.shape}. "
                f"The adapter does not fit this model."
            )
        base_weight = base_weight.astype(mx.float32)
        merged = base_weight + delta.astype(mx.float32)
        norm = mx.linalg.norm(merged, axis=1, keepdims=True) + mx.finfo(mx.float32).eps
        magnitude = self.dora_scale.astype(mx.float32).reshape((-1, 1))
        return merged * (magnitude / norm) - base_weight

    def __call__(self, x):
        base_out = self.linear(x)
        if self.dora_scale is not None:
            return base_out + self.scale * mx.matmul(x, self.delta_weight().astype(x.dtype).T)
        # Cast the float32 master factors to the activation dtype. Without this cast,
        # MLX promotes the output to float32 and every later block runs in float32.
        lora_out = mx.matmul(mx.matmul(x, self.lora_A.astype(x.dtype)), self.lora_B.astype(x.dtype))
        return base_out + self.scale * lora_out
