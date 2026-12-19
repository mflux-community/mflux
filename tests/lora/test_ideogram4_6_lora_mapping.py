import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mflux.models.common.lora.mapping.lora_loader import LoRALoader
from mflux.models.ideogram4_6.model.ideogram4_6_transformer import Ideogram46Transformer
from mflux.models.ideogram4_6.weights import Ideogram46LoRAMapping

pytestmark = pytest.mark.fast

DIM, RANK = 8, 2


def _resolve(key: str) -> str | None:
    for target in Ideogram46LoRAMapping.get_mapping():
        for pattern in target.possible_up_patterns + target.possible_down_patterns:
            block = LoRALoader._match_pattern(key, pattern)
            if block is not None:
                return target.model_path.format(block=block)
    return None


def test_every_linear_layer_is_reached_from_its_diffusers_key():
    transformer = Ideogram46Transformer()
    linears = [name for name, module in transformer.named_modules() if isinstance(module, nn.Linear)]
    # 8 outside the blocks, and q, k, v, out, w1, w2, w3 and the modulation in each block
    assert len(linears) == 8 + 8 * len(transformer.layers)
    for path in linears:
        for prefix in ("diffusion_model.", "transformer."):
            assert _resolve(f"{prefix}{path}.lora_B.weight") == path


def test_fused_comfyui_attention_keys_land_on_the_split_projections():
    assert _resolve("diffusion_model.layers.7.attention.o.lora_B.weight") == "layers.7.attention.to_out.0"
    assert _resolve("diffusion_model.layers.7.attention.qkv.lora_A.weight") in {
        "layers.7.attention.to_q",
        "layers.7.attention.to_k",
        "layers.7.attention.to_v",
    }


@pytest.mark.parametrize("matrix", ["lora_A", "lora_B", "lora_down", "lora_up"])
def test_peft_default_adapter_keys_match_split_and_fused_targets(matrix):
    for name, path in (("to_q", "to_q"), ("to_out.0", "to_out.0"), ("o", "to_out.0")):
        key = f"transformer.layers.0.attention.{name}.{matrix}.default.weight"
        assert _resolve(key) == f"layers.0.attention.{path}"
    assert _resolve(f"diffusion_model.layers.0.attention.qkv.{matrix}.default.weight") == "layers.0.attention.to_q"
    assert _resolve(f"transformer.layers.0.feed_forward.w2.{matrix}.default.weight") == "layers.0.feed_forward.w2"


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q = nn.Linear(DIM, DIM, bias=False)
        self.to_k = nn.Linear(DIM, DIM, bias=False)
        self.to_v = nn.Linear(DIM, DIM, bias=False)


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = _Attention()


@pytest.mark.parametrize("bake_lora", [True, False])
def test_fused_qkv_dora_splits_rows_and_magnitudes(tmp_path, bake_lora):
    # The one Ideogram 4.6 LoRA published so far (ai-toolkit, DoRA) stores attention as qkv with a
    # magnitude per fused output row; each third goes to its own projection.
    rng = np.random.default_rng(1)
    model = nn.Module()
    model.layers = [_Block()]
    weights = {p: rng.standard_normal((DIM, DIM)).astype(np.float32) for p in ("to_q", "to_k", "to_v")}
    for part, weight in weights.items():
        getattr(model.layers[0].attention, part).weight = mx.array(weight)
    down = rng.standard_normal((RANK, DIM)).astype(np.float32) * 0.3
    up = rng.standard_normal((3 * DIM, RANK)).astype(np.float32) * 0.3
    magnitude = rng.uniform(0.5, 2.0, (3 * DIM, 1)).astype(np.float32)
    adapter = tmp_path / "qkv.safetensors"
    prefix = "diffusion_model.layers.0.attention.qkv"
    mx.save_safetensors(
        str(adapter),
        {
            f"{prefix}.lora_A.weight": mx.array(down),
            f"{prefix}.lora_B.weight": mx.array(up),
            f"{prefix}.alpha": mx.array(float(RANK)),
            f"{prefix}.dora_scale": mx.array(magnitude),
        },
    )
    LoRALoader.load_and_apply_lora(
        Ideogram46LoRAMapping.get_mapping(), model, [str(adapter)], [1.0], bake_lora=bake_lora
    )

    x = mx.array(rng.standard_normal((2, DIM)).astype(np.float32))
    for index, part in enumerate(("to_q", "to_k", "to_v")):
        rows = slice(index * DIM, (index + 1) * DIM)
        merged = weights[part] + up[rows] @ down
        expected = magnitude[rows] * merged / np.linalg.norm(merged, axis=1, keepdims=True)
        actual = getattr(model.layers[0].attention, part)(x)
        assert np.allclose(np.array(actual), np.array(x) @ expected.T, atol=1e-5), part
