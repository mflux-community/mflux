from contextlib import nullcontext
from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx import nn
from mlx.utils import tree_flatten

from mflux.models.common.config.model_config import ModelConfig
from mflux.models.z_image.training_adapter import z_image_training_adapter as z_adapter_module


class _FakeZImage(nn.Module):
    def __init__(self, *, quantize, model_config, model_path):  # noqa: ARG002
        super().__init__()
        self.transformer = nn.Linear(2, 2)
        self.prompt_cache = {}
        self.last_generate_kwargs = None
        self.raise_on_generate = False

    def generate_image(self, **kwargs):
        self.last_generate_kwargs = kwargs
        self.prompt_cache[kwargs["prompt"]] = mx.zeros((1, 2))
        if self.raise_on_generate:
            raise RuntimeError("preview boom")
        return "preview-image"


@pytest.mark.fast
def test_preview_image_uses_training_guidance(monkeypatch):
    monkeypatch.setattr(z_adapter_module, "ZImage", _FakeZImage)

    adapter = z_adapter_module.ZImageTrainingAdapter(model_config=ModelConfig.z_image(), quantize=None)
    monkeypatch.setattr(adapter, "_assistant_disabled", lambda: nullcontext())

    training_spec = SimpleNamespace(steps=12, guidance=5.0)
    adapter.create_config(training_spec=training_spec, width=1024, height=1024)
    adapter.generate_preview_image(seed=7, prompt="test.prompt", width=1024, height=1024, steps=6)

    assert adapter._z.last_generate_kwargs is not None
    assert adapter._z.last_generate_kwargs["guidance"] == 5.0
    assert adapter._z.prompt_cache == {}


@pytest.mark.fast
def test_preview_image_clears_prompt_cache_out_of_trainable_parameters_even_on_error(monkeypatch):
    monkeypatch.setattr(z_adapter_module, "ZImage", _FakeZImage)

    adapter = z_adapter_module.ZImageTrainingAdapter(model_config=ModelConfig.z_image(), quantize=None)
    adapter._z.transformer.freeze()
    monkeypatch.setattr(adapter, "_assistant_disabled", lambda: nullcontext())

    adapter.generate_preview_image(seed=1, prompt="a red fox.", width=512, height=512, steps=2)
    assert adapter._z.prompt_cache == {}
    assert tree_flatten(adapter.model().trainable_parameters()) == []

    adapter._z.raise_on_generate = True
    with pytest.raises(RuntimeError, match="preview boom"):
        adapter.generate_preview_image(seed=1, prompt="a red fox.", width=512, height=512, steps=2)
    assert adapter._z.prompt_cache == {}
    assert tree_flatten(adapter.model().trainable_parameters()) == []
