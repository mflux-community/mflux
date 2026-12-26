import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mflux.models.common.lora.mapping.lora_loader import LoRALoader
from mflux.models.common.lora.mapping.lora_mapping import LoRATarget

pytestmark = pytest.mark.fast

OUT, IN, RANK, ALPHA = 8, 6, 2, 4.0


def _mapping() -> list[LoRATarget]:
    return [
        LoRATarget(
            model_path="proj",
            possible_up_patterns=["proj.lora_B.weight"],
            possible_down_patterns=["proj.lora_A.weight"],
            possible_alpha_patterns=["proj.alpha"],
        )
    ]


def _model(weight: np.ndarray) -> nn.Module:
    model = nn.Module()
    model.proj = nn.Linear(IN, OUT, bias=False)
    model.proj.weight = mx.array(weight)
    return model


def _expected(weight, down, up, magnitude, scale):
    # Liu et al. 2024, eq. 5: the row norm is taken of the merged weight. Scale s moves the
    # base s of the way to the decomposed weight, as ComfyUI's strength does.
    merged = weight + (ALPHA / RANK) * up @ down
    decomposed = magnitude * merged / np.linalg.norm(merged, axis=1, keepdims=True)
    return weight + scale * (decomposed - weight)


@pytest.mark.parametrize("bake_lora", [True, False])
@pytest.mark.parametrize("scale", [1.0, 0.6])
def test_dora_lora_matches_the_reference(tmp_path, bake_lora, scale):
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((OUT, IN)).astype(np.float32)
    down = rng.standard_normal((RANK, IN)).astype(np.float32) * 0.3
    up = rng.standard_normal((OUT, RANK)).astype(np.float32) * 0.3
    magnitude = rng.uniform(0.5, 2.0, (OUT, 1)).astype(np.float32)
    adapter = tmp_path / "dora.safetensors"
    mx.save_safetensors(
        str(adapter),
        {
            "proj.lora_A.weight": mx.array(down),
            "proj.lora_B.weight": mx.array(up),
            "proj.alpha": mx.array(ALPHA),
            "proj.dora_scale": mx.array(magnitude),
        },
    )
    model = _model(weight)
    LoRALoader.load_and_apply_lora(_mapping(), model, [str(adapter)], [scale], bake_lora=bake_lora)

    x = mx.array(rng.standard_normal((3, IN)).astype(np.float32))
    expected = np.array(x) @ _expected(weight, down, up, magnitude, scale).T
    assert np.allclose(np.array(model.proj(x)), expected, atol=1e-5)


def test_dora_magnitude_of_the_wrong_size_is_a_load_error(tmp_path):
    adapter = tmp_path / "dora.safetensors"
    mx.save_safetensors(
        str(adapter),
        {
            "proj.lora_A.weight": mx.ones((RANK, IN)),
            "proj.lora_B.weight": mx.ones((OUT, RANK)),
            "proj.dora_scale": mx.ones((OUT + 1, 1)),
        },
    )
    model = _model(np.ones((OUT, IN), dtype=np.float32))
    with pytest.raises(ValueError, match="could not be applied"):
        LoRALoader.load_and_apply_lora(_mapping(), model, [str(adapter)], [1.0])
    assert isinstance(model.proj, nn.Linear)


@pytest.mark.parametrize(
    "magnitude_key", ["lora_magnitude_vector", "lora_magnitude_vector.weight", "lora_magnitude_vector.default.weight"]
)
def test_peft_dora_is_still_rejected(tmp_path, magnitude_key):
    adapter = tmp_path / "dora.safetensors"
    mx.save_safetensors(
        str(adapter),
        {
            "proj.lora_A.weight": mx.ones((RANK, IN)),
            "proj.lora_B.weight": mx.ones((OUT, RANK)),
            f"proj.{magnitude_key}": mx.ones((OUT,)),
        },
    )
    model = _model(np.ones((OUT, IN), dtype=np.float32))
    with pytest.raises(ValueError, match="PEFT layout"):
        LoRALoader.load_and_apply_lora(_mapping(), model, [str(adapter)], [1.0])
    assert isinstance(model.proj, nn.Linear)


def test_per_column_dora_magnitude_on_a_square_layer_is_a_load_error(tmp_path):
    # Same number of values as one per row, but laid out per input column
    adapter = tmp_path / "dora.safetensors"
    mx.save_safetensors(
        str(adapter),
        {
            "proj.lora_A.weight": mx.ones((RANK, OUT)),
            "proj.lora_B.weight": mx.ones((OUT, RANK)),
            "proj.dora_scale": mx.ones((1, OUT)),
        },
    )
    model = nn.Module()
    model.proj = nn.Linear(OUT, OUT, bias=False)
    with pytest.raises(ValueError, match="could not be applied"):
        LoRALoader.load_and_apply_lora(_mapping(), model, [str(adapter)], [1.0])
    assert isinstance(model.proj, nn.Linear)


def test_a_one_dimensional_magnitude_on_a_fused_target_is_split_like_lora_b(tmp_path):
    from mflux.models.ideogram4_6.weights import Ideogram46LoRAMapping

    model = nn.Module()
    block = nn.Module()
    block.attention = nn.Module()
    for part in ("to_q", "to_k", "to_v"):
        setattr(block.attention, part, nn.Linear(IN, IN, bias=False))
    model.layers = [block]
    adapter = tmp_path / "qkv.safetensors"
    prefix = "diffusion_model.layers.0.attention.qkv"
    mx.save_safetensors(
        str(adapter),
        {
            f"{prefix}.lora_A.weight": mx.ones((RANK, IN)),
            f"{prefix}.lora_B.weight": mx.ones((3 * IN, RANK)) * 0.1,
            f"{prefix}.dora_scale": mx.arange(3 * IN, dtype=mx.float32) + 1,
        },
    )
    LoRALoader.load_and_apply_lora(Ideogram46LoRAMapping.get_mapping(), model, [str(adapter)], [1.0], bake_lora=False)
    magnitudes = [getattr(block.attention, part).dora_scale.reshape(-1) for part in ("to_q", "to_k", "to_v")]
    assert [m.tolist() for m in magnitudes] == [list(range(1 + i * IN, 1 + (i + 1) * IN)) for i in range(3)]


def test_a_magnitude_whose_layer_loaded_without_it_is_a_load_error(tmp_path):
    # A mapping spelling its up matrix in a way no magnitude pattern is derived from
    mapping = [
        LoRATarget(
            model_path="proj",
            possible_up_patterns=["proj.up_matrix"],
            possible_down_patterns=["proj.down_matrix"],
        )
    ]
    adapter = tmp_path / "dora.safetensors"
    mx.save_safetensors(
        str(adapter),
        {
            "proj.down_matrix": mx.ones((RANK, IN)),
            "proj.up_matrix": mx.ones((OUT, RANK)),
            "proj.dora_scale": mx.ones((OUT, 1)),
        },
    )
    model = _model(np.ones((OUT, IN), dtype=np.float32))
    with pytest.raises(ValueError, match="DoRA magnitudes"):
        LoRALoader.load_and_apply_lora(mapping, model, [str(adapter)], [1.0])


def test_a_magnitude_for_a_layer_this_model_lacks_is_only_a_warning(tmp_path):
    adapter = tmp_path / "dora.safetensors"
    mx.save_safetensors(
        str(adapter),
        {
            "proj.lora_A.weight": mx.ones((RANK, IN)),
            "proj.lora_B.weight": mx.ones((OUT, RANK)),
            "text_encoder.q.lora_A.weight": mx.ones((RANK, IN)),
            "text_encoder.q.lora_B.weight": mx.ones((OUT, RANK)),
            "text_encoder.q.dora_scale": mx.ones((OUT, 1)),
        },
    )
    model = _model(np.ones((OUT, IN), dtype=np.float32))
    LoRALoader.load_and_apply_lora(_mapping(), model, [str(adapter)], [1.0])


def test_dora_and_a_plain_lora_on_one_layer_without_baking_keep_the_whole_update(tmp_path):
    # The fused runtime path sums in float32; on a bf16 base it used to round the update to the base's grid
    rng = np.random.default_rng(2)
    weight = rng.standard_normal((OUT, IN)).astype(np.float32)
    down = rng.standard_normal((RANK, IN)).astype(np.float32) * 1e-3
    up = rng.standard_normal((OUT, RANK)).astype(np.float32) * 1e-3
    magnitude = np.linalg.norm(weight, axis=1, keepdims=True).astype(np.float32) * 1.001
    dora, plain = tmp_path / "dora.safetensors", tmp_path / "plain.safetensors"
    factors = {
        "proj.lora_A.weight": mx.array(down),
        "proj.lora_B.weight": mx.array(up),
        "proj.alpha": mx.array(float(RANK)),
    }
    mx.save_safetensors(str(dora), {**factors, "proj.dora_scale": mx.array(magnitude)})
    mx.save_safetensors(str(plain), factors)
    model = _model(weight)
    model.proj.weight = model.proj.weight.astype(mx.bfloat16)
    base = np.array(model.proj.weight.astype(mx.float32))
    LoRALoader.load_and_apply_lora(_mapping(), model, [str(dora), str(plain)], [1.0, 1.0], bake_lora=False)

    merged = base + up @ down
    after_dora = magnitude * merged / np.linalg.norm(merged, axis=1, keepdims=True)
    expected_delta = (after_dora - base) + up @ down
    x = np.eye(IN, dtype=np.float32)
    # float32 input keeps the output in float32, so the check sees the update and not the bf16 output grid
    actual_delta = (np.array(model.proj(mx.array(x))) - x @ base.T).T
    assert np.allclose(actual_delta, expected_delta, rtol=0.05, atol=2e-4)


@pytest.mark.parametrize("bake_lora", [True, False])
def test_dora_factors_for_another_input_size_are_an_error(tmp_path, bake_lora):
    # lora_A has one input column: the (OUT, 1) product used to broadcast over all IN columns of the base
    adapter = tmp_path / "dora.safetensors"
    mx.save_safetensors(
        str(adapter),
        {
            "proj.lora_A.weight": mx.ones((RANK, 1)),
            "proj.lora_B.weight": mx.ones((OUT, RANK)),
            "proj.dora_scale": mx.ones((OUT, 1)),
        },
    )
    model = _model(np.ones((OUT, IN), dtype=np.float32))
    with pytest.raises(ValueError, match="shape mismatch"):
        LoRALoader.load_and_apply_lora(_mapping(), model, [str(adapter)], [1.0], bake_lora=bake_lora)
        model.proj(mx.ones((1, IN)))


def test_baking_a_dora_that_nearly_cancels_a_bf16_base_keeps_the_remainder(tmp_path):
    adapter = tmp_path / "dora.safetensors"
    magnitude = 2**-10 * IN**0.5
    mx.save_safetensors(
        str(adapter),
        {
            "proj.lora_A.weight": mx.zeros((RANK, IN)),
            "proj.lora_B.weight": mx.zeros((OUT, RANK)),
            "proj.dora_scale": mx.full((OUT, 1), magnitude),
        },
    )
    model = _model(np.ones((OUT, IN), dtype=np.float32))
    model.proj.weight = model.proj.weight.astype(mx.bfloat16)
    LoRALoader.load_and_apply_lora(_mapping(), model, [str(adapter)], [1.0])
    assert model.proj.weight.dtype == mx.bfloat16
    assert np.allclose(np.array(model.proj.weight.astype(mx.float32)), 2**-10, rtol=0.01)
