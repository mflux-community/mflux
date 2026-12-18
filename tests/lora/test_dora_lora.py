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
