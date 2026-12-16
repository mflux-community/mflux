import json
import random
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from mlx.utils import tree_flatten

from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.training.dataset.batch import Batch, DataItem
from mflux.models.common.training.lora.path_util import get_at_path
from mflux.models.common.training.lora.target_injector import inject_lora_targets
from mflux.models.common.training.state.training_spec import LoraTargetSpec
from mflux.models.common.training.trainer import TrainingTrainer
from mflux.models.flux3.model.flux3_transformer.flux3_timestep_embedder import Flux3TimestepEmbedder
from mflux.models.flux3.model.flux3_transformer.flux3_transformer import Flux3Transformer
from mflux.models.flux3.training_adapter.flux3_training_adapter import Flux3TrainingAdapter

pytestmark = pytest.mark.fast
FIXTURE = Path(__file__).parents[1] / "resources" / "flux3_training_parity.npz"


class TrainingParity:
    @staticmethod
    def model(data: dict, metadata: dict) -> Flux3TrainingAdapter:
        transformer = Flux3Transformer(**metadata["config"])
        weights = []
        for key, array in data.items():
            if not key.startswith("weight/"):
                continue
            name = key.removeprefix("weight/")
            if name == "final_layer.image.adaLN_modulation.1.weight":
                array = np.concatenate(np.split(array, 2, axis=0)[::-1], axis=0)
            weights.append((TrainingParity.mlx_name(name), mx.array(array)))
        transformer.load_weights(weights, strict=True)
        targets = [
            LoraTargetSpec(
                module_path=TrainingParity.mlx_name(target["name"]), rank=target["rank"], alpha=target["alpha"]
            )
            for target in metadata["targets"]
        ]
        inject_lora_targets(transformer, targets)
        for target in metadata["targets"]:
            name = target["name"]
            lora = get_at_path(transformer, TrainingParity.mlx_name(name))
            lora.lora_A = mx.array(TrainingParity.factor(data[f"lora/{name}/A"], name, "A"))
            lora.lora_B = mx.array(TrainingParity.factor(data[f"lora/{name}/B"], name, "B"))
        transformer.freeze()
        TrainingTrainer._unfreeze_lora_layers(transformer)
        # Construct only the adapter shell: no initializer, tokenizers, downloads or pretrained weights.
        adapter = Flux3TrainingAdapter.__new__(Flux3TrainingAdapter)
        adapter._model_config = ModelConfig.flux3_image_klein_base()
        adapter._flux3 = nn.Module()
        adapter._flux3.transformer = transformer
        return adapter

    @staticmethod
    def mlx_name(name: str) -> str:
        # Independent BFL -> MLX conversion; neither the exporter nor this test uses the adapter's name maps.
        global_names = {
            "txt_in": "context_embedder",
            "time_in.in_layer": "timestep_embedder.linear_1",
            "time_in.out_layer": "timestep_embedder.linear_2",
            "final_layer.image.linear": "proj_out",
            "final_layer.image.adaLN_modulation.1": "norm_out.linear",
        }
        for old, new in global_names.items():
            if name == old or name.startswith(old + "."):
                return new + name[len(old) :]
        name = name.replace("emb_in.", "x_embedders.")
        name = name.replace("content_mode_blocks.", "mode_blocks.").replace(
            "single_blocks.", "single_transformer_blocks."
        )
        parts = {
            "q_proj": "attn.to_q",
            "k_proj": "attn.to_k",
            "v_proj": "attn.to_v",
            "attn_out": "attn.to_out",
            "mlp_in": "ff.linear_in",
            "mlp_out": "ff.linear_out",
            "norm.query_norm.scale": "attn.norm_q.weight",
            "norm.key_norm.scale": "attn.norm_k.weight",
        }
        if name.startswith(("mode_blocks.", "txt_mode_blocks.", "single_transformer_blocks.")):
            for old, new in parts.items():
                if name.endswith("." + old) or "." + old + "." in name:
                    return name.replace("." + old, "." + new)
        if name.startswith(("early_stream_modulations.", "single_stream_modulations.")):
            name = name.replace(".lin.", ".linear.")
        return name

    @staticmethod
    def factor(array: np.ndarray, name: str, factor: str) -> np.ndarray:
        if name == "final_layer.image.adaLN_modulation.1" and factor == "B":
            array = np.concatenate(np.split(array, 2, axis=0)[::-1], axis=0)
        return array.T.copy()

    @staticmethod
    def relative_l2(actual: np.ndarray, expected: np.ndarray) -> float:
        return float(np.linalg.norm(actual.astype(np.float64) - expected) / np.linalg.norm(expected.astype(np.float64)))


@pytest.fixture(scope="module")
def training_reference():
    with np.load(FIXTURE, allow_pickle=False) as archive:
        data = dict(archive)
    return data, json.loads(str(data["metadata"]))


def test_training_reference_provenance(training_reference):
    data, metadata = training_reference
    assert metadata["reference_revision"] == "bfc8889a4497f846416f253a3972a1941ac698b9"
    assert metadata["reference_sha256"] == "d4c0d2aea5282ae63ac32a1f3029a738ddab951bb1033d6f3a2e9bd192c89934"
    assert metadata["device"] == "mps"
    assert metadata["config"]["flow_map"] is False
    assert len(metadata["targets"]) == 29
    assert FIXTURE.stat().st_size < 2_000_000
    assert {target["alpha"] / target["rank"] for target in metadata["targets"]} == {1.3 / 3, 0.3 / 5, 1.5}
    for target in metadata["targets"]:
        for factor in ("A", "B"):
            assert np.any(data[f"lora/{target['name']}/{factor}"] != 0)


@pytest.mark.parametrize("case", ["low", "mid", "high"])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_flux3_training_matches_bfl_loss_and_every_lora_gradient(
    training_reference, monkeypatch, record_property, case, checkpointing
):
    data, metadata = training_reference
    monkeypatch.setattr(ModelConfig, "precision", mx.float32)
    monkeypatch.setattr(Flux3TimestepEmbedder, "EMBEDDING_DTYPE", mx.float32)
    adapter = TrainingParity.model(data, metadata)
    adapter.set_gradient_checkpointing(checkpointing)
    sigma = float(data[f"case/{case}/sigma"])
    monkeypatch.setattr(adapter, "sample_sigma", lambda **kwargs: sigma)
    noise = mx.array(data["input/noise"])[None]
    monkeypatch.setattr(mx.random, "normal", lambda shape, dtype, key: noise.astype(dtype))
    spec = SimpleNamespace(steps=4, guidance=4.0, training_loop=SimpleNamespace(timestep_type="sigmoid"))
    config = adapter.create_config(spec, width=48, height=32)
    clean = mx.array(data["input/clean"])[None]
    cond = {
        "prompt_embeds": mx.array(data["input/text"])[None],
        "text_ids": mx.array(data["input/text_ids"]),
        "img_ids": mx.array(data["input/image_ids"]),
    }
    item = DataItem(
        data_id=0, prompt="reference", image_path="unused.png", clean_latents=clean, cond=cond, width=48, height=32
    )
    batch = Batch(data=[item], rng=random.Random(123))
    fn = nn.value_and_grad(adapter.model(), lambda: TrainingTrainer.compute_loss(adapter, spec, config, batch))
    loss, grads = fn()
    if checkpointing:
        TrainingTrainer._evaluate_backward_in_block_order(loss, grads)
    else:
        mx.eval(loss, grads)
    expected_loss = float(data[f"case/{case}/loss"])
    assert float(loss) == pytest.approx(expected_loss, rel=1e-5)
    prediction = adapter.predict_noise(
        t=0, latents_t=(1.0 - sigma) * clean + sigma * noise, sigmas=mx.array([sigma]), cond=cond, config=config
    )
    prediction_error = TrainingParity.relative_l2(np.array(prediction[0]), data[f"case/{case}/prediction"])
    assert prediction_error < 1e-5
    actual = dict(tree_flatten(grads))
    expected_keys = set()
    gradient_errors = {}
    for target in metadata["targets"]:
        name = target["name"]
        for factor in ("A", "B"):
            key = f"transformer.{TrainingParity.mlx_name(name)}.lora_{factor}"
            expected_keys.add(key)
            expected = TrainingParity.factor(data[f"case/{case}/gradient/{name}/{factor}"], name, factor)
            value = np.array(actual[key])
            assert np.isfinite(value).all() and np.any(value != 0), (case, key)
            error = TrainingParity.relative_l2(value, expected)
            gradient_errors[key] = error
            assert error < 1e-4, (case, checkpointing, key, error)
    assert actual.keys() == expected_keys
    record_property(
        "parity_metrics",
        json.dumps(
            {
                "case": case,
                "checkpointing": checkpointing,
                "loss": float(loss),
                "reference_loss": expected_loss,
                "loss_relative_error": abs(float(loss) - expected_loss) / abs(expected_loss),
                "prediction_relative_l2": prediction_error,
                "gradient_relative_l2": gradient_errors,
                "prediction_first_eight": np.array(prediction[0]).reshape(-1)[:8].tolist(),
                "reference_prediction_first_eight": data[f"case/{case}/prediction"].reshape(-1)[:8].tolist(),
            }
        ),
    )
