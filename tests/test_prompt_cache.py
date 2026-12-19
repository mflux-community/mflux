import gc
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import pytest
from mlx import nn
from mlx.utils import tree_flatten

from mflux.models.anima.variants.txt2img.anima import Anima
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.prompt_cache import PromptCache
from mflux.models.common.tokenizer.tokenizer_output import TokenizerOutput
from mflux.models.z_image.model.z_image_text_encoder.prompt_encoder import PromptEncoder as ZImagePromptEncoder
from mflux.models.z_image.variants.controlnet.z_image_turbo_controlnet import ZImageTurboControlnet
from mflux.models.z_image.variants.z_image import ZImage


class _ModuleWithPromptCache(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(64, 64)
        self.prompt_cache = PromptCache()


class _TrackableEntry:
    def __init__(self, label: str) -> None:
        self.label = label


class _FakeZImageTokenizer:
    max_length = 8

    def tokenize(self, prompt: str) -> TokenizerOutput:
        ids = mx.array([[4, 5, 0, 0]], dtype=mx.int32)
        mask = mx.array([[1, 1, 0, 0]], dtype=mx.int32)
        return TokenizerOutput(input_ids=ids, attention_mask=mask)


@pytest.mark.fast
def test_prompt_cache_enforces_lru_and_non_mutating_mapping_operations() -> None:
    cache: PromptCache[str, int] = PromptCache({"a": 1, "b": 2, "c": 3}, max_size=3)

    # Membership, views, equality, and copy construction must neither raise RuntimeError nor reorder LRU.
    assert "a" in cache
    assert "z" not in cache
    assert list(cache.keys()) == ["a", "b", "c"]
    assert list(cache.items()) == [("a", 1), ("b", 2), ("c", 3)]
    assert list(cache.values()) == [1, 2, 3]
    assert cache == {"a": 1, "b": 2, "c": 3}
    copied = PromptCache(cache)
    assert list(copied.items()) == [("a", 1), ("b", 2), ("c", 3)]
    assert list(cache.keys()) == ["a", "b", "c"]

    # Explicit read promotes "a", so inserting "d" evicts "b".
    assert cache["a"] == 1
    cache["d"] = 4
    assert list(cache.keys()) == ["c", "a", "d"]
    assert dict(cache) == {"c": 3, "a": 1, "d": 4}

    # Reading cache[key] while iterating keys(), items(), or values() must not raise RuntimeError.
    assert [cache[key] for key in cache.keys()] == [3, 1, 4]
    assert [(key, cache[key]) for key, _ in cache.items()] == [("c", 3), ("a", 1), ("d", 4)]
    assert [val for val in cache.values() if cache["c"] == 3] == [3, 1, 4]

    # Evicted key misses cleanly.
    assert "b" not in cache
    with pytest.raises(KeyError):
        _ = cache["b"]

    cache.clear()
    assert cache == {}


@pytest.mark.fast
def test_prompt_cache_views_are_live_and_release_references_on_clear() -> None:
    cache: PromptCache[str, _TrackableEntry] = PromptCache()
    entry = _TrackableEntry("cached")
    entry_ref = weakref.ref(entry)
    cache["k"] = entry
    del entry

    keys_view = cache.keys()
    items_view = cache.items()
    values_view = cache.values()
    assert list(keys_view) == ["k"]
    assert len(items_view) == 1
    assert len(values_view) == 1

    cache.clear()
    gc.collect()

    assert list(keys_view) == []
    assert list(items_view) == []
    assert list(values_view) == []
    assert entry_ref() is None


@pytest.mark.fast
@pytest.mark.parametrize("bad_size", [0, -1])
def test_prompt_cache_validates_and_protects_max_size(bad_size: int) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        PromptCache(max_size=bad_size)

    cache: PromptCache[str, int] = PromptCache(max_size=2)
    with pytest.raises(AttributeError):
        cache.max_size = bad_size  # type: ignore[misc]
    assert cache.max_size == 2


@pytest.mark.fast
def test_prompt_cache_stays_out_of_mlx_parameters_and_quantization() -> None:
    module = _ModuleWithPromptCache()
    module.prompt_cache["single"] = mx.ones((64, 64))
    module.prompt_cache["tuple"] = (mx.ones((64, 64)), mx.zeros((2,)))
    module.prompt_cache["list"] = [mx.ones((64, 64))]
    module.prompt_cache["dict"] = {"tokens": mx.ones((64, 64))}

    nn.quantize(module, group_size=64, bits=4)
    assert isinstance(module.linear, nn.QuantizedLinear)
    assert module.prompt_cache["single"].shape == (64, 64)

    param_keys = [key for key, _ in tree_flatten(module.parameters())]
    trainable_keys = [key for key, _ in tree_flatten(module.trainable_parameters())]
    assert not any(key.startswith("prompt_cache") for key in param_keys)
    assert not any(key.startswith("prompt_cache") for key in trainable_keys)


@pytest.mark.fast
def test_prompt_cache_evaluates_nested_arrays_on_store_and_evicts_before_eval() -> None:
    a = mx.arange(4, dtype=mx.float32) + 1.0
    b = mx.arange(2, dtype=mx.float32) * 2.0
    cache: PromptCache[str, tuple[mx.array, dict[str, mx.array]]] = PromptCache(max_size=1)

    with patch("mflux.models.common.prompt_cache.prompt_cache.mx.eval", wraps=mx.eval) as spy_eval:
        cache["k1"] = (a, {"nested": b})

    spy_eval.assert_called_once()
    evaluated_ids = {id(arg) for arg in spy_eval.call_args.args}
    assert evaluated_ids == {id(a), id(b)}

    c = mx.arange(3, dtype=mx.float32) + 5.0
    keys_during_eval: list[list[str]] = []
    real_eval = mx.eval

    def observe_eval(*arrays: mx.array) -> None:
        keys_during_eval.append(list(cache.keys()))
        real_eval(*arrays)

    with patch("mflux.models.common.prompt_cache.prompt_cache.mx.eval", side_effect=observe_eval):
        cache["k2"] = (c, {})

    assert keys_during_eval == [[]]
    assert list(cache.keys()) == ["k2"]

    # If mx.eval fails after pre-eviction, the failed entry is not inserted and subsequent writes still work.
    with (
        patch("mflux.models.common.prompt_cache.prompt_cache.mx.eval", side_effect=RuntimeError("eval failed")),
        pytest.raises(RuntimeError, match="eval failed"),
    ):
        cache["k3"] = (mx.arange(2, dtype=mx.float32), {})

    assert list(cache.keys()) == []
    cache["k4"] = (a, {})
    assert list(cache.keys()) == ["k4"]


@pytest.mark.fast
def test_z_image_honors_instance_max_size_and_encode_uncached_skips_eval() -> None:
    tok = _FakeZImageTokenizer()

    def fake_encoder(input_ids: mx.array, attention_mask: mx.array | None) -> mx.array:  # noqa: ARG001
        return mx.ones((1, input_ids.shape[1], 8), dtype=mx.float32)

    cache: PromptCache[str, mx.array] = PromptCache(max_size=2)
    for key in ("p1", "p2", "p3"):
        ZImagePromptEncoder.encode_prompt(key, tok, fake_encoder, prompt_cache=cache)
    assert list(cache.keys()) == ["p2", "p3"]

    with pytest.raises(RuntimeError, match="memory saver"):
        ZImagePromptEncoder.encode_prompt("p1", tok, None, prompt_cache=cache)
    with pytest.raises(RuntimeError, match="memory saver"):
        ZImagePromptEncoder.encode_uncached("p1", tok, None)

    with patch("mflux.models.common.prompt_cache.prompt_cache.mx.eval", wraps=mx.eval) as spy_eval:
        uncached = ZImagePromptEncoder.encode_uncached("p4", tok, fake_encoder)
    assert uncached.shape == (2, 8)
    spy_eval.assert_not_called()


@pytest.mark.fast
def test_z_image_bare_construction_falls_back_to_shared_prompt_cache() -> None:
    tok = _FakeZImageTokenizer()
    calls = 0

    def counting_encoder(input_ids: mx.array, attention_mask: mx.array | None) -> mx.array:  # noqa: ARG001
        nonlocal calls
        calls += 1
        return mx.ones((1, input_ids.shape[1], 8), dtype=mx.float32) + float(calls)

    bare = ZImage.__new__(ZImage)
    bare.__dict__.update(tokenizers={"z_image": tok}, text_encoder=counting_encoder)
    assert not hasattr(bare, "prompt_cache")

    pos, neg = bare._encode_prompts(prompt="same", negative_prompt="same", guidance=4.0)
    assert calls == 1
    assert neg is not None
    assert mx.array_equal(pos, neg)

    # An empty PromptCache is falsy; _encode_prompts must test `is None` so it populates the attached cache.
    empty_cache: PromptCache[str, mx.array] = PromptCache()
    assert not empty_cache
    initialized = ZImage.__new__(ZImage)
    initialized.__dict__.update(tokenizers={"z_image": tok}, text_encoder=counting_encoder, prompt_cache=empty_cache)
    initialized._encode_prompts(prompt="first", negative_prompt="second", guidance=4.0)
    assert initialized.prompt_cache is empty_cache
    assert list(empty_cache.keys()) == ["first", "second"]
    assert calls == 3

    bare_cn = ZImageTurboControlnet.__new__(ZImageTurboControlnet)
    bare_cn.__dict__.update(
        model_config=ModelConfig.z_image_turbo_controlnet_union_2_1(),
        tokenizers={"z_image": tok},
        text_encoder=counting_encoder,
        vae=object(),
        controlnet=SimpleNamespace(config=SimpleNamespace(control_in_dim=16)),
    )
    assert not hasattr(bare_cn, "prompt_cache")
    with (
        patch(
            "mflux.models.z_image.variants.controlnet.z_image_turbo_controlnet.ZImageLatentCreator.create_noise",
            return_value=mx.zeros((1, 4, 4)),
        ),
        patch(
            "mflux.models.z_image.variants.controlnet.z_image_turbo_controlnet.ZImageControlnetUtil.encode_controls",
            side_effect=RuntimeError("reached-controls"),
        ),
        pytest.raises(RuntimeError, match="reached-controls"),
    ):
        bare_cn.generate_image(seed=1, prompt="cn", controls=[], num_inference_steps=1, height=64, width=64)
    assert calls == 4


@pytest.mark.fast
def test_anima_encode_prompt_uses_bounded_prompt_cache_and_guards_released_encoder() -> None:
    calls = 0

    def fake_anima_encode(**kwargs: object) -> mx.array:  # noqa: ARG001
        nonlocal calls
        calls += 1
        return mx.ones((1, 3, 8), dtype=mx.float32) + float(calls)

    model = SimpleNamespace(
        prompt_cache=PromptCache(max_size=2),
        text_encoder=object(),
        tokenizers={"qwen3": object(), "t5": object()},
        transformer=object(),
    )

    with patch("mflux.models.anima.variants.txt2img.anima.AnimaPromptEncoder.encode", side_effect=fake_anima_encode):
        for key in ("p1", "p2", "p3"):
            Anima._encode_prompt(model, key)
        assert calls == 3
        assert list(model.prompt_cache.keys()) == ["p2", "p3"]

        model.text_encoder = None
        reused = Anima._encode_prompt(model, "p2")
        assert reused.shape == (1, 3, 8)
        assert calls == 3

        with pytest.raises(RuntimeError, match="memory saver"):
            Anima._encode_prompt(model, "p1")
