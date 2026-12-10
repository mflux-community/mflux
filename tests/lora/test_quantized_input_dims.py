import mlx.core as mx
import pytest
from mlx import nn

from mflux.models.common.lora.layer.linear_lokr_layer import LoKrLinear
from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear

IN, OUT = 512, 64


def _quantized(bits: int) -> nn.QuantizedLinear:
    return nn.QuantizedLinear.from_linear(nn.Linear(IN, OUT, bias=False), group_size=64, bits=bits)


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
def test_lora_from_quantized_linear_keeps_input_dims(bits):
    lora = LoRALinear.from_linear(_quantized(bits), r=4)

    assert lora.lora_A.shape == (IN, 4)
    assert lora(mx.zeros((1, IN))).shape == (1, OUT)


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
def test_lokr_from_quantized_linear_keeps_input_dims(bits):
    # The Kronecker product (4x4) x (16x128) must match the dense (64, 512) weight.
    lokr = LoKrLinear.from_linear(_quantized(bits), lokr_w1=mx.ones((4, 4)), lokr_w2=mx.ones((16, 128)))

    assert lokr(mx.zeros((1, IN))).shape == (1, OUT)
