"""Mixed-precision checkpoints without a single global quantization level.

A checkpoint saved with per-layer precision (e.g. by rco-mlx) stamps no
usable global level (`quantization_level: "None"`), so resolution yields
bits=None. The applier must still structure each layer at its stored
precision instead of updating packed tensors into unquantized modules.
"""

import mlx.core as mx
import mlx.nn as nn
import pytest

from mflux.models.common.weights.loading.loaded_weights import LoadedWeights, MetaData
from mflux.models.common.weights.loading.weight_applier import WeightApplier
from mflux.models.common.weights.loading.weight_definition import ComponentDefinition


class TinyBlocks(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = [nn.Linear(64, 64), nn.Linear(64, 32)]
        self.head = nn.Linear(64, 64)
        self.out = nn.Linear(32, 64)

    def __call__(self, x):
        return self.out(self.blocks[1](self.blocks[0](x))) + self.head(x)


class _Definition:
    quantization_group_size = 64

    @staticmethod
    def get_components():
        return [ComponentDefinition(name="transformer", hf_subdir="transformer")]

    @staticmethod
    def quantization_predicate(path, module):
        return hasattr(module, "to_quantized")


def _saved_mixed_model() -> nn.Module:
    model = TinyBlocks()
    model.blocks[0] = model.blocks[0].to_quantized(bits=2, group_size=32)
    model.blocks[1] = model.blocks[1].to_quantized(bits=4, group_size=64)
    return model


@pytest.mark.fast
class TestMixedPrecisionWithoutGlobalLevel:
    def test_layers_structured_at_stored_precision(self):
        saved = _saved_mixed_model()
        weights = LoadedWeights(
            components={"transformer": saved.parameters()},
            meta_data=MetaData(quantization_level=None),
        )
        model = TinyBlocks()
        bits = WeightApplier.apply_and_quantize(weights, {"transformer": model}, None, _Definition)

        assert isinstance(model.blocks[0], nn.QuantizedLinear)
        assert model.blocks[0].bits == 2
        assert model.blocks[0].group_size == 32
        assert isinstance(model.blocks[1], nn.QuantizedLinear)
        assert model.blocks[1].bits == 4
        assert model.blocks[1].group_size == 64
        assert type(model.head) is nn.Linear
        assert bits is not None

        mx.random.seed(0)
        x = mx.random.normal((2, 64))
        mx.eval(model(x), saved(x))
        assert mx.allclose(model(x), saved(x))

    def test_dense_component_none_for_mixed_checkpoint(self):
        saved = _saved_mixed_model()
        weights = LoadedWeights(
            components={"transformer": saved.parameters()},
            meta_data=MetaData(quantization_level=None),
        )
        assert weights.dense_component("transformer") is None
