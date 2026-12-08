import logging

import mlx.core as mx

from mflux.models.common.tokenizer import Tokenizer
from mflux.models.z_image.model.z_image_text_encoder.text_encoder import TextEncoder

log = logging.getLogger(__name__)


class PromptEncoder:
    MAX_CACHE_SIZE = 32

    @staticmethod
    def encode_prompt(
        prompt: str,
        tokenizer: Tokenizer,
        text_encoder: TextEncoder | None,
        prompt_cache: dict[str, mx.array] | None = None,
    ) -> mx.array:
        if prompt_cache is not None and prompt in prompt_cache:
            cached = prompt_cache.pop(prompt)
            prompt_cache[prompt] = cached
            return cached
        if text_encoder is None:
            raise RuntimeError("The text encoder was released by the memory saver; reload the model for a new prompt.")
        output = tokenizer.tokenize(prompt)
        num_valid = int(mx.sum(output.attention_mask[0]).item())
        PromptEncoder._warn_if_truncated(num_valid, getattr(tokenizer, "max_length", None))
        input_ids, attention_mask = PromptEncoder._trim_right_padding(
            output.input_ids, output.attention_mask, num_valid
        )
        cap_feats = text_encoder(input_ids, attention_mask)[0, :num_valid, :]
        if prompt_cache is not None:
            mx.eval(cap_feats)
            if PromptEncoder.MAX_CACHE_SIZE > 0:
                while len(prompt_cache) >= PromptEncoder.MAX_CACHE_SIZE:
                    prompt_cache.pop(next(iter(prompt_cache)))
                prompt_cache[prompt] = cap_feats
        return cap_feats

    @staticmethod
    def _trim_right_padding(
        input_ids: mx.array,
        attention_mask: mx.array,
        num_valid: int,
    ) -> tuple[mx.array, mx.array | None]:
        # Under causal masking, trailing pad tokens cannot affect the leading valid tokens.
        if input_ids.shape[0] == 1 and 0 < num_valid <= input_ids.shape[1]:
            if num_valid == input_ids.shape[1] or int(mx.sum(attention_mask[0, :num_valid]).item()) == num_valid:
                return input_ids[:, :num_valid], None
        return input_ids, attention_mask

    @staticmethod
    def _warn_if_truncated(num_valid: int, max_length: int | None) -> None:
        # The tokenizer truncates silently, so a full mask is the only sign that the tokenizer dropped text.
        if max_length is not None and num_valid >= max_length:
            log.warning(
                "The prompt fills the %s-token limit of Z-Image. The model may ignore the text after the limit.",
                max_length,
            )
