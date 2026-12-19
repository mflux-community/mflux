from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import pytest
from mlx import nn
from mlx.utils import tree_flatten

from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.prompt_cache import PromptCache
from mflux.models.common.tokenizer.tokenizer_output import TokenizerOutput
from mflux.models.z_image.model.z_image_transformer.attention import ZImageAttention
from mflux.models.z_image.training_adapter import z_image_training_adapter as z_adapter_module


class _FakeTokenizer:
    max_length = 8

    def tokenize(self, prompt: str) -> TokenizerOutput:  # noqa: ARG002
        return TokenizerOutput(
            input_ids=mx.array([[1, 2, 0, 0]], dtype=mx.int32),
            attention_mask=mx.array([[1, 1, 0, 0]], dtype=mx.int32),
        )


class _FakeTextEncoder(nn.Module):
    def __call__(self, input_ids: mx.array, attention_mask: mx.array | None = None) -> mx.array:  # noqa: ARG002
        return mx.ones((1, input_ids.shape[1], 8), dtype=mx.float32)


class _FakeZImage(nn.Module):
    def __init__(self, *, quantize, model_config, model_path):  # noqa: ARG002
        super().__init__()
        self.vae = nn.Module()
        self.text_encoder = _FakeTextEncoder()
        self.tokenizers = {"z_image": _FakeTokenizer()}
        self.transformer = nn.Sequential(ZImageAttention(dim=256, n_heads=2), ZImageAttention(dim=256, n_heads=2))
        self.prompt_cache = PromptCache()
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
    assert isinstance(adapter._z.prompt_cache, PromptCache)
    assert adapter._z.prompt_cache == {}


@pytest.mark.fast
def test_preview_image_clears_prompt_cache_out_of_trainable_parameters_even_on_error(monkeypatch):
    monkeypatch.setattr(z_adapter_module, "ZImage", _FakeZImage)

    adapter = z_adapter_module.ZImageTrainingAdapter(model_config=ModelConfig.z_image(), quantize=None)
    adapter.freeze_base()
    monkeypatch.setattr(adapter, "_assistant_disabled", lambda: nullcontext())

    adapter.generate_preview_image(seed=1, prompt="a red fox.", width=512, height=512, steps=2)
    assert isinstance(adapter._z.prompt_cache, PromptCache)
    assert adapter._z.prompt_cache == {}
    assert tree_flatten(adapter.model().trainable_parameters()) == []

    adapter._z.raise_on_generate = True
    with pytest.raises(RuntimeError, match="preview boom"):
        adapter.generate_preview_image(seed=1, prompt="a red fox.", width=512, height=512, steps=2)
    assert isinstance(adapter._z.prompt_cache, PromptCache)
    assert adapter._z.prompt_cache == {}
    assert tree_flatten(adapter.model().trainable_parameters()) == []


@pytest.mark.fast
def test_encode_data_uses_uncached_prompt_encoding_and_single_batched_eval(monkeypatch):
    monkeypatch.setattr(z_adapter_module, "ZImage", _FakeZImage)
    adapter = z_adapter_module.ZImageTrainingAdapter(model_config=ModelConfig.z_image(), quantize=None)
    packed = mx.ones((1, 4, 8), dtype=mx.float32)

    with (
        patch.object(z_adapter_module.LatentCreator, "encode_image", return_value=mx.zeros((1, 16, 8, 8))),
        patch.object(z_adapter_module.ZImageLatentCreator, "pack_latents", return_value=packed),
        patch.object(
            z_adapter_module.PromptEncoder, "encode_uncached", wraps=z_adapter_module.PromptEncoder.encode_uncached
        ) as spy_uncached,
        patch.object(z_adapter_module.PromptEncoder, "encode_prompt") as spy_cached,
        patch("mlx.core.eval", wraps=mx.eval) as spy_eval,
    ):
        clean_latents, cap_feats = adapter.encode_data(
            data_id=0, image_path=Path("sample.png"), prompt="a red fox", width=64, height=64
        )

    assert clean_latents is packed
    assert cap_feats.shape == (2, 8)
    spy_uncached.assert_called_once()
    spy_cached.assert_not_called()
    spy_eval.assert_called_once_with(clean_latents, cap_feats)
    assert len(adapter._z.prompt_cache) == 0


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
