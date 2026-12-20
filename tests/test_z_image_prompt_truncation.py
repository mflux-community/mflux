import logging
from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx import nn
from mlx.core.fast import scaled_dot_product_attention

from mflux.callbacks.instances.memory_saver import MemorySaver
from mflux.models.common.config.config import Config
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.prompt_cache import PromptCache
from mflux.models.common.tokenizer.tokenizer_output import TokenizerOutput
from mflux.models.z_image.model.z_image_text_encoder.attention import Attention
from mflux.models.z_image.model.z_image_text_encoder.prompt_encoder import PromptEncoder
from mflux.models.z_image.model.z_image_text_encoder.small_text_encoder import ZImageSmallTextEncoder
from mflux.models.z_image.model.z_image_text_encoder.student_adapter import ZImageStudentAdapter
from mflux.models.z_image.model.z_image_text_encoder.text_encoder import TextEncoder
from mflux.models.z_image.variants.z_image import ZImage
from mflux.models.z_image.weights.z_image_weight_definition import ZImageWeightDefinition


class _FakeTokenizer:
    def __init__(self, num_valid: int, max_length: int):
        self.max_length = max_length
        self._num_valid = num_valid

    def tokenize(self, prompt, images=None, max_length=None, **kwargs) -> TokenizerOutput:
        mask = [1] * self._num_valid + [0] * (self.max_length - self._num_valid)
        return TokenizerOutput(
            input_ids=mx.zeros((1, self.max_length), dtype=mx.int32), attention_mask=mx.array([mask])
        )


def _fake_text_encoder(input_ids: mx.array, attention_mask: mx.array) -> mx.array:
    return mx.zeros((1, input_ids.shape[1], 4))


@pytest.mark.fast
def test_z_image_tokenizer_max_length_matches_diffusers_default() -> None:
    tokenizer_defs = ZImageWeightDefinition.get_tokenizers()
    assert len(tokenizer_defs) == 1
    assert tokenizer_defs[0].max_length == 512


@pytest.mark.fast
def test_z_image_prompt_encoder_warns_when_prompt_fills_the_limit(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        embeds = PromptEncoder.encode_uncached("long", _FakeTokenizer(num_valid=8, max_length=8), _fake_text_encoder)
    assert embeds.shape == (8, 4)
    assert "8-token limit" in caplog.text


@pytest.mark.fast
def test_z_image_prompt_encoder_is_quiet_for_short_prompts(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        embeds = PromptEncoder.encode_uncached("short", _FakeTokenizer(num_valid=3, max_length=8), _fake_text_encoder)
    assert embeds.shape == (3, 4)
    assert caplog.text == ""


@pytest.mark.fast
def test_z_image_prompt_encoder_trims_right_padding_and_matches_padded_output() -> None:
    mx.random.seed(0)
    encoder = TextEncoder(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=32,
        head_dim=8,
    )
    seen_shapes = []

    def spy_encoder(input_ids: mx.array, attention_mask: mx.array | None) -> mx.array:
        seen_shapes.append((input_ids.shape, attention_mask))
        return encoder(input_ids, attention_mask)

    tokenizer = _FakeTokenizer(num_valid=5, max_length=16)
    raw = tokenizer.tokenize("fox")
    padded_ref = encoder(raw.input_ids, raw.attention_mask)[0, :5, :]
    trimmed = PromptEncoder.encode_uncached("fox", tokenizer, spy_encoder)

    assert seen_shapes == [((1, 5), None)]
    assert mx.allclose(trimmed.astype(mx.float32), padded_ref.astype(mx.float32), atol=1e-5)


@pytest.mark.fast
def test_z_image_text_encoder_skips_unused_final_layer() -> None:
    mx.random.seed(1)
    encoder = TextEncoder(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=32,
        head_dim=8,
    )

    def fail_if_called(*args, **kwargs):
        raise AssertionError("final layer output is unused and should not run")

    encoder.layers[-1] = fail_if_called
    out = encoder(mx.array([[1, 4, 7]], dtype=mx.int32))
    assert out.shape == (1, 3, 16)


@pytest.mark.fast
def test_z_image_prompt_cache_reuses_embeddings_after_text_encoder_eviction() -> None:
    calls = 0

    def counting_encoder(input_ids: mx.array, attention_mask: mx.array | None) -> mx.array:
        nonlocal calls
        calls += 1
        return mx.ones((1, input_ids.shape[1], 4))

    cache: PromptCache[str, mx.array] = PromptCache()
    tokenizer = _FakeTokenizer(num_valid=3, max_length=8)
    first = PromptEncoder.encode_prompt("a red fox", tokenizer, counting_encoder, prompt_cache=cache)
    second = PromptEncoder.encode_prompt("a red fox", tokenizer, None, prompt_cache=cache)

    assert calls == 1
    assert mx.array_equal(first, second)
    with pytest.raises(RuntimeError, match="memory saver"):
        PromptEncoder.encode_prompt("another prompt", tokenizer, None, prompt_cache=cache)


@pytest.mark.fast
@pytest.mark.parametrize("mask", [[0, 0, 1, 1, 1], [1, 0, 1, 1, 0]])
def test_z_image_prompt_encoder_falls_back_on_non_right_padding(mask: list[int]) -> None:
    ids = mx.arange(5, dtype=mx.int32)[None]
    attn_mask = mx.array([mask], dtype=mx.int32)
    trimmed_ids, trimmed_mask = PromptEncoder._trim_right_padding(ids, attn_mask, sum(mask))
    assert mx.array_equal(trimmed_ids, ids)
    assert trimmed_mask is attn_mask


@pytest.mark.fast
@pytest.mark.parametrize("seq_len", [1, 6])
def test_z_image_text_encoder_unpadded_matches_explicit_all_ones_mask(seq_len: int) -> None:
    mx.random.seed(2)
    encoder = TextEncoder(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=32,
        head_dim=8,
    )
    ids = mx.arange(1, seq_len + 1, dtype=mx.int32)[None]
    ones_mask = mx.ones((1, seq_len), dtype=mx.int32)
    assert mx.allclose(encoder(ids, None).astype(mx.float32), encoder(ids, ones_mask).astype(mx.float32), atol=1e-5)


@pytest.mark.fast
@pytest.mark.parametrize("bits", [None, 8, 4])
def test_z_image_text_attention_native_gqa_matches_repeated_kv(bits: int | None) -> None:
    mx.random.seed(3)
    attn = Attention(hidden_size=64, num_attention_heads=4, num_key_value_heads=1, head_dim=16)
    if bits is not None:
        nn.quantize(attn, group_size=64, bits=bits)
    x = mx.random.normal((1, 5, 64))
    cos = mx.ones((1, 5, 16))
    sin = mx.zeros((1, 5, 16))

    actual = attn(x, attention_mask="causal", position_embeddings=(cos, sin))

    q = attn.q_norm(attn.q_proj(x).reshape(1, 5, 4, 16)).transpose(0, 2, 1, 3)
    k = mx.repeat(attn.k_norm(attn.k_proj(x).reshape(1, 5, 1, 16)), 4, axis=2).transpose(0, 2, 1, 3)
    v = mx.repeat(attn.v_proj(x).reshape(1, 5, 1, 16), 4, axis=2).transpose(0, 2, 1, 3)
    ref_out = scaled_dot_product_attention(q, k, v, scale=attn.scale, mask="causal")
    expected = attn.o_proj(ref_out.transpose(0, 2, 1, 3).reshape(1, 5, 64))

    assert mx.allclose(actual, expected, atol=1e-5)


@pytest.mark.fast
def test_z_image_prompt_encoder_with_small_text_encoder_matches_padded_output() -> None:
    mx.random.seed(4)
    student = TextEncoder(
        vocab_size=32,
        hidden_size=32,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=64,
        head_dim=16,
        rope_theta=10000.0,
    )
    adapter = ZImageStudentAdapter(student_dim=32, teacher_dim=24, dim=32, heads=2, blocks=1, ff_mult=2)
    small_encoder = ZImageSmallTextEncoder(student=student, adapter=adapter)

    class _IndexedTokenizer:
        max_length = 10

        def tokenize(self, prompt, **kwargs) -> TokenizerOutput:
            return TokenizerOutput(
                input_ids=mx.array([[2, 5, 7, 9, 0, 0, 0, 0, 0, 0]], dtype=mx.int32),
                attention_mask=mx.array([[1, 1, 1, 1, 0, 0, 0, 0, 0, 0]], dtype=mx.int32),
            )

    tok = _IndexedTokenizer()
    raw = tok.tokenize("fox")
    padded_ref = small_encoder(raw.input_ids, raw.attention_mask)[0, :4, :]
    trimmed = PromptEncoder.encode_uncached("fox", tok, small_encoder)
    assert mx.allclose(trimmed.astype(mx.float32), padded_ref.astype(mx.float32), atol=1e-5)


@pytest.mark.fast
def test_z_image_prompt_cache_enforces_lru_bound() -> None:
    cache: PromptCache[str, mx.array] = PromptCache(max_size=3)
    tok = _FakeTokenizer(num_valid=2, max_length=4)

    for key in ("a", "b", "c"):
        PromptEncoder.encode_prompt(key, tok, _fake_text_encoder, prompt_cache=cache)
    PromptEncoder.encode_prompt("a", tok, None, prompt_cache=cache)
    PromptEncoder.encode_prompt("d", tok, _fake_text_encoder, prompt_cache=cache)

    assert list(cache.keys()) == ["c", "a", "d"]


@pytest.mark.fast
def test_z_image_encode_prompts_with_memory_saver_eviction_and_negative_prompt() -> None:
    model = SimpleNamespace(
        tokenizers={"z_image": _FakeTokenizer(num_valid=3, max_length=8)},
        text_encoder=_fake_text_encoder,
        transformer=object(),
        tiling_config=None,
        prompt_cache=PromptCache(),
    )
    pos1, neg1 = ZImage._encode_prompts(model, prompt="cat", negative_prompt="blur", guidance=4.0)
    cfg = Config(width=256, height=256, guidance=4.0, scheduler="linear", model_config=ModelConfig.z_image(), num_inference_steps=1)  # fmt: skip
    MemorySaver(model=model, cache_limit_bytes=None, num_seeds=2).call_before_loop(
        seed=1, prompt="cat", latents=None, config=cfg
    )
    assert model.text_encoder is None

    pos2, neg2 = ZImage._encode_prompts(model, prompt="cat", negative_prompt="blur", guidance=4.0)
    assert mx.array_equal(pos1, pos2) and mx.array_equal(neg1, neg2)

    with pytest.raises(RuntimeError, match="memory saver"):
        ZImage._encode_prompts(model, prompt="cat", negative_prompt="different negative", guidance=4.0)
