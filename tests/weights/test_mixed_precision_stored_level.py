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


class _IrisLikeBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.adaln = nn.Linear(64, 64)
        self.q = nn.Linear(64, 64)

    def __call__(self, x):
        return self.adaln(x) + self.q(x)


class _IrisLike(nn.Module):
    def __init__(self):
        super().__init__()
        self.pixel_blocks = [_IrisLikeBlock()]

    def __call__(self, x):
        return self.pixel_blocks[0](x)


class _IrisLikeDefinition:
    quantization_group_size = 64

    @staticmethod
    def get_components():
        return [ComponentDefinition(name="transformer", hf_subdir="transformer")]

    @staticmethod
    def quantization_predicate(path, module, bits=None):
        if not hasattr(module, "to_quantized"):
            return False
        # Mirrors Iris: adaLN projections stay dense at 4 bits and below when
        # quantizing on load. That must not veto a layer stored at 8 bits.
        if path.endswith(".adaln") and bits is not None and bits <= 4:
            return False
        return True


@pytest.mark.fast
class TestStoredShapesBeatOnLoadExclusions:
    def test_adaln_stored_at_8bit_under_nominal_4(self):
        saved = _IrisLike()
        block = saved.pixel_blocks[0]
        block.adaln = block.adaln.to_quantized(bits=8, group_size=64)
        block.q = block.q.to_quantized(bits=4, group_size=64)
        weights = LoadedWeights(
            components={"transformer": saved.parameters()},
            meta_data=MetaData(quantization_level=None),
        )
        model = _IrisLike()
        WeightApplier.apply_and_quantize(weights, {"transformer": model}, None, _IrisLikeDefinition)

        got = model.pixel_blocks[0]
        assert isinstance(got.adaln, nn.QuantizedLinear)
        assert got.adaln.bits == 8
        assert isinstance(got.q, nn.QuantizedLinear)
        assert got.q.bits == 4

        mx.random.seed(0)
        x = mx.random.normal((2, 64))
        assert mx.allclose(model(x), saved(x))


class _TinyDenseAll64(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = [nn.Linear(64, 64), nn.Linear(64, 64)]
        self.head = nn.Linear(64, 64)

    def __call__(self, x):
        return self.head(self.blocks[1](self.blocks[0](x)))


@pytest.mark.fast
class TestStoredQuantizationWithRequestedQuantize:
    def test_stored_precision_wins_over_requested_quantize(self):
        # Comment 2: when a no-global mixed checkpoint is loaded WITH -q, the
        # stored per-layer precision must win. Otherwise the guard is skipped
        # (bits comes from -q), packed tensors are treated as dense and
        # re-quantized, which corrupts the checkpoint.
        saved = _saved_mixed_model()  # blocks[0] 2-bit, blocks[1] 4-bit, head/out dense
        weights = LoadedWeights(
            components={"transformer": saved.parameters()},
            meta_data=MetaData(quantization_level=None),
        )
        model = TinyBlocks()
        bits = WeightApplier.apply_and_quantize(weights, {"transformer": model}, 4, _Definition)

        assert isinstance(model.blocks[0], nn.QuantizedLinear)
        assert model.blocks[0].bits == 2  # stored 2-bit, not the requested 4
        assert isinstance(model.blocks[1], nn.QuantizedLinear)
        assert model.blocks[1].bits == 4  # stored 4-bit
        assert type(model.head) is nn.Linear  # dense component stays dense
        assert type(model.out) is nn.Linear
        assert bits is not None

        mx.random.seed(0)
        x = mx.random.normal((2, 64))
        assert mx.allclose(model(x), saved(x))

    def test_dense_component_still_quantizes_on_request(self):
        # A genuinely dense component with no .scales must still take the
        # update-first -q path (not be misclassified as stored).
        saved = _TinyDenseAll64()  # all dense, last dims divisible by group size
        weights = LoadedWeights(
            components={"transformer": saved.parameters()},
            meta_data=MetaData(quantization_level=None),
        )
        model = _TinyDenseAll64()
        bits = WeightApplier.apply_and_quantize(weights, {"transformer": model}, 4, _Definition)

        assert isinstance(model.blocks[0], nn.QuantizedLinear)
        assert model.blocks[0].bits == 4  # requested, not stored
        assert isinstance(model.blocks[1], nn.QuantizedLinear)
        assert model.blocks[1].bits == 4
