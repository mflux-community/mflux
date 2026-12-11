import json

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
import pytest
from mlx.utils import tree_flatten

from mflux.models.common.training.runner import TrainingRunner
from mflux.models.common.training.state.zip_util import ZipUtil
from mflux.models.common.training.trainer import TrainingTrainer
from mflux.models.flux3.training_adapter import flux3_training_adapter as adapter_module
from tests.training.helpers.flux3_tiny import Flux3Tiny, Flux3TinyEncoders, Flux3TinyKlein, Flux3TinyRun


class _Recorder:
    # Records, per training step, the noise level, the noised latents (so the noise draw), the loss and the
    # gradients the optimizer receives.
    def __init__(self, monkeypatch):
        self.sigmas, self.latents, self.losses, self.gradients = [], [], [], []
        adapter_class = adapter_module.Flux3TrainingAdapter
        sample_sigma, predict_noise = adapter_class.sample_sigma, adapter_class.predict_noise
        step_is_finite, update = TrainingTrainer._step_is_finite, optim.Optimizer.update
        recorder = self

        def recording_sample_sigma(adapter, *, rng, image_seq_len):
            sigma = sample_sigma(adapter, rng=rng, image_seq_len=image_seq_len)
            recorder.sigmas.append(sigma)
            return sigma

        def recording_predict_noise(adapter, **kwargs):
            # latents_t depends on the data and the noise only, so it can be read inside value_and_grad.
            recorder.latents.append(np.array(kwargs["latents_t"]))
            return predict_noise(adapter, **kwargs)

        def recording_step_is_finite(loss):
            recorder.losses.append(float(loss))
            return step_is_finite(loss)

        def recording_update(optimizer, model, gradients):
            recorder.gradients.append({key: np.array(value) for key, value in tree_flatten(gradients)})
            return update(optimizer, model, gradients)

        monkeypatch.setattr(adapter_class, "sample_sigma", recording_sample_sigma)
        monkeypatch.setattr(adapter_class, "predict_noise", recording_predict_noise)
        monkeypatch.setattr(TrainingTrainer, "_step_is_finite", staticmethod(recording_step_is_finite))
        monkeypatch.setattr(optim.Optimizer, "update", recording_update)

    def take(self) -> dict:
        taken = {"sigmas": self.sigmas, "latents": self.latents, "losses": self.losses, "gradients": self.gradients}
        self.sigmas, self.latents, self.losses, self.gradients = [], [], [], []
        return taken


class _Checkpoint:
    @staticmethod
    def read(zip_path) -> dict:
        files = ZipUtil.unzip(zip_path, "checkpoint.json", _Checkpoint._json)["files"]
        return {
            "adapter": ZipUtil.unzip(zip_path, files["lora_adapter"], _Checkpoint._arrays),
            "optimizer": ZipUtil.unzip(zip_path, files["optimizer"], _Checkpoint._arrays),
        }

    @staticmethod
    def _json(path: str) -> dict:
        with open(path) as file:
            return json.load(file)

    @staticmethod
    def _arrays(path: str) -> dict:
        # Materialized before ZipUtil deletes the temporary file.
        arrays = dict(mx.load(path))
        mx.eval(arrays)
        return arrays


@pytest.mark.fast
@pytest.mark.parametrize(
    "float32,mode_lora,single_lora",
    [
        # Production precision, binary-exact alpha / rank ratios (2.0 and 0.5).
        (False, (4, 8.0), (4, 2.0)),
        # Decimal alphas on non-power-of-two ranks, in float32 streams where any change in the scale shows.
        (True, (3, 1.3), (5, 0.3)),
    ],
)
def test_resumed_flux3_run_matches_an_uninterrupted_run(tmp_path, monkeypatch, float32, mode_lora, single_lora):
    if float32:
        Flux3Tiny.use_float32(monkeypatch)
    monkeypatch.setattr(adapter_module, "Flux3Klein", Flux3TinyKlein)
    Flux3TinyEncoders.install(monkeypatch)
    recorder = _Recorder(monkeypatch)
    # 3 images x 2 epochs = 6 steps, a checkpoint every 2, different alpha / rank on different blocks.
    config = Flux3TinyRun.write_config(tmp_path, mode_lora=mode_lora, single_lora=single_lora)
    checkpoints = tmp_path / "out" / "checkpoints"

    TrainingRunner.train(config_path=config, resume_path=None)
    uninterrupted = recorder.take()
    final = _Checkpoint.read(checkpoints / "0000006_checkpoint.zip")
    assert len(uninterrupted["sigmas"]) == len(uninterrupted["losses"]) == len(uninterrupted["gradients"]) == 6
    # By step 3 every B is non-zero, so the resumed steps exercise both LoRA matrices and both scales.
    after_two = _Checkpoint.read(checkpoints / "0000002_checkpoint.zip")["adapter"]
    assert all(mx.any(value != 0).item() for key, value in after_two.items() if key.endswith(".lora_B.weight"))

    for step in ("0000004", "0000006"):
        (checkpoints / f"{step}_checkpoint.zip").unlink()
    TrainingRunner.train(config_path=None, resume_path=str(checkpoints / "0000002_checkpoint.zip"))
    resumed = recorder.take()
    resumed_final = _Checkpoint.read(checkpoints / "0000006_checkpoint.zip")

    assert resumed["sigmas"] == uninterrupted["sigmas"][2:]
    assert all(np.array_equal(a, b) for a, b in zip(resumed["latents"], uninterrupted["latents"][2:], strict=True))
    assert resumed["losses"] == uninterrupted["losses"][2:]
    for got, expected in zip(resumed["gradients"], uninterrupted["gradients"][2:], strict=True):
        assert got.keys() == expected.keys()
        assert all(np.array_equal(got[key], expected[key]) for key in expected)
    for part in ("adapter", "optimizer"):
        assert resumed_final[part].keys() == final[part].keys()
        for key, value in final[part].items():
            assert mx.array_equal(resumed_final[part][key], value).item(), (part, key)
