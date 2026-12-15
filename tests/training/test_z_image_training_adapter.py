from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from mlx import nn

from mflux.models.common.config.model_config import ModelConfig
from mflux.models.z_image.model.z_image_transformer.attention import ZImageAttention
from mflux.models.z_image.training_adapter import z_image_training_adapter as z_adapter_module


class _FakeZImage:
    def __init__(self, *, quantize, model_config, model_path):  # noqa: ARG002
        self.vae = nn.Module()
        self.text_encoder = nn.Module()
        self.transformer = nn.Sequential(ZImageAttention(dim=256, n_heads=2), ZImageAttention(dim=256, n_heads=2))
        self.last_generate_kwargs = None

    def generate_image(self, **kwargs):
        self.last_generate_kwargs = kwargs
        return "preview-image"


@pytest.mark.fast
def test_preview_image_uses_training_guidance(monkeypatch):
    monkeypatch.setattr(z_adapter_module, "ZImage", _FakeZImage)

    adapter = z_adapter_module.ZImageTrainingAdapter(model_config=ModelConfig.z_image(), quantize=None)
    monkeypatch.setattr(adapter, "_assistant_disabled", lambda: nullcontext())

    training_spec = SimpleNamespace(steps=12, guidance=5.0)
    adapter.create_config(training_spec=training_spec, width=1024, height=1024)
    adapter.generate_preview_image(seed=7, prompt="test", width=1024, height=1024, steps=6)

    assert adapter._z.last_generate_kwargs is not None
    assert adapter._z.last_generate_kwargs["guidance"] == 5.0


class TestZImageFusedTraining:
    @staticmethod
    def _attention_modules(adapter):
        return [m for m in adapter.transformer().modules() if isinstance(m, ZImageAttention)]

    @staticmethod
    def _preview_with_failing_generate(adapter, monkeypatch):
        seen = []

        def generate_image(**kwargs):  # noqa: ARG001
            seen.extend(m.use_fused for m in TestZImageFusedTraining._attention_modules(adapter))
            raise RuntimeError("preview failed")

        monkeypatch.setattr(adapter, "_assistant_disabled", lambda: nullcontext())
        monkeypatch.setattr(adapter._z, "generate_image", generate_image)
        with pytest.raises(RuntimeError):
            adapter.generate_preview_image(seed=7, prompt="test", width=1024, height=1024, steps=6)
        return seen

    @pytest.mark.fast
    def test_freeze_base_turns_the_fused_kernel_off(self, monkeypatch):
        # the fused QK-norm RoPE kernel has no gradient, so training must not use it
        monkeypatch.setattr(z_adapter_module, "ZImage", _FakeZImage)
        adapter = z_adapter_module.ZImageTrainingAdapter(model_config=ModelConfig.z_image(), quantize=None)
        assert all(m.use_fused for m in self._attention_modules(adapter))

        adapter.freeze_base()

        assert not any(m.use_fused for m in self._attention_modules(adapter))

    @pytest.mark.fast
    def test_preview_image_turns_the_fused_kernel_on_and_restores_it(self, monkeypatch):
        monkeypatch.setattr(z_adapter_module, "ZImage", _FakeZImage)
        adapter = z_adapter_module.ZImageTrainingAdapter(model_config=ModelConfig.z_image(), quantize=None)
        adapter.freeze_base()

        seen = self._preview_with_failing_generate(adapter, monkeypatch)

        assert seen and all(seen)
        assert not any(m.use_fused for m in self._attention_modules(adapter))

    @pytest.mark.fast
    def test_preview_image_restores_the_prior_fused_state(self, monkeypatch):
        monkeypatch.setattr(z_adapter_module, "ZImage", _FakeZImage)
        adapter = z_adapter_module.ZImageTrainingAdapter(model_config=ModelConfig.z_image(), quantize=None)
        assert all(m.use_fused for m in self._attention_modules(adapter))

        self._preview_with_failing_generate(adapter, monkeypatch)

        assert all(m.use_fused for m in self._attention_modules(adapter))
