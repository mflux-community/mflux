from unittest.mock import patch

import mlx.core as mx
import pytest

from mflux.models.qwen.model.qwen_text_encoder.qwen_prompt_encoder import QwenPromptEncoder


class _Tokenizer:
    def tokenize(self, prompt: str):
        length = max(len(prompt), 1)
        return type("Output", (), {"input_ids": mx.arange(length)[None, :], "attention_mask": mx.ones((1, length))})()


class _TextEncoder:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, input_ids: mx.array, attention_mask: mx.array) -> tuple[mx.array, mx.array]:
        self.calls += 1
        return mx.ones((1, input_ids.shape[1], 4)) * 2, attention_mask + 0


@pytest.mark.fast
def test_the_embeddings_are_evaluated_before_they_go_into_the_cache():
    # A lazy embedding keeps the text encoder weights in memory after MemorySaver releases the encoder.
    cache = {}
    evaluated = []

    def record(*args):
        assert cache == {}
        evaluated.extend(args)

    with patch("mflux.models.qwen.model.qwen_text_encoder.qwen_prompt_encoder.mx.eval", side_effect=record):
        result = QwenPromptEncoder.encode_prompt("a cat", "blurry", cache, _Tokenizer(), _TextEncoder())

    assert evaluated == [result]
    assert cache == {"a cat|NEG|blurry": result}


@pytest.mark.fast
def test_a_cached_prompt_is_not_encoded_again():
    cache = {}
    encoder = _TextEncoder()

    first = QwenPromptEncoder.encode_prompt("a cat", "blurry", cache, _Tokenizer(), encoder)
    second = QwenPromptEncoder.encode_prompt("a cat", "blurry", cache, _Tokenizer(), encoder)

    assert second is first
    assert encoder.calls == 2
