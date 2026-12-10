from typing import Any

import mlx.core as mx
import numpy as np

from mflux.models.common.tokenizer.tokenizer import BaseTokenizer
from mflux.models.ideogram4_6.latent_creator.ideogram4_6_latent_creator import Ideogram46LatentCreator
from mflux.models.ideogram4_6.model.ideogram4_6_text_encoder.text_encoder import Ideogram46TextEncoder
from mflux.models.ideogram4_6.model.ideogram4_6_transformer.config import Ideogram46TokenType


class Ideogram46PromptEncoder:
    MAX_TEXT_TOKENS = 2048
    IMAGE_POSITION_OFFSET = 65536

    @staticmethod
    def tokenize(tokenizer: BaseTokenizer, prompt: str, add_generation_prompt: bool) -> np.ndarray:
        # An edit prompt ends at the user turn; a text-to-image prompt opens the assistant turn.
        text = f"<|im_start|>user\n{prompt}<|im_end|>\n"
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
        ids = tokenizer.tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) > Ideogram46PromptEncoder.MAX_TEXT_TOKENS:
            raise ValueError(f"prompt has {len(ids)} tokens, exceeds {Ideogram46PromptEncoder.MAX_TEXT_TOKENS}")
        return np.asarray(ids, dtype=np.int64)

    @staticmethod
    def build_inputs(
        tokens: np.ndarray,
        height: int,
        width: int,
        ref_in_channels: int,
        ref_latents: mx.array | None = None,
        ref_positions: np.ndarray | None = None,
    ) -> dict[str, Any]:
        # The joint sequence is [text, reference latents, output image]; every row has a 3-axis position and a type.
        num_text = len(tokens)
        num_ref = 0 if ref_latents is None else ref_latents.shape[0]
        grid_h, grid_w = Ideogram46LatentCreator.grid_shape(height=height, width=width)
        cond_len = num_text + num_ref
        total = cond_len + grid_h * grid_w

        text_pos = np.repeat(np.arange(num_text, dtype=np.int64)[:, None], 3, axis=1)
        h_idx, w_idx = np.divmod(np.arange(grid_h * grid_w, dtype=np.int64), grid_w)
        image_pos = (
            np.stack([np.zeros_like(h_idx), h_idx, w_idx], axis=1) + Ideogram46PromptEncoder.IMAGE_POSITION_OFFSET
        )
        position_ids = np.concatenate([text_pos, *([ref_positions] if num_ref else []), image_pos])[None]

        indicator = np.full((1, total), Ideogram46TokenType.OUTPUT_IMAGE, dtype=np.int64)
        indicator[0, :num_text] = Ideogram46TokenType.LLM_TOKEN
        indicator[0, num_text:cond_len] = Ideogram46TokenType.REFERENCE_LATENT

        padded_ref_latents = mx.zeros((1, total, ref_in_channels), dtype=mx.float32)
        if num_ref:
            padded_ref_latents = mx.concatenate(
                [padded_ref_latents[:, :num_text], ref_latents[None], padded_ref_latents[:, cond_len:]], axis=1
            )
        return {
            "token_ids": mx.array(tokens[None], dtype=mx.int32),
            "text_position_ids": mx.array(text_pos[None, :, 0], dtype=mx.int32),
            "position_ids": mx.array(position_ids, dtype=mx.int32),
            "segment_ids": mx.ones((1, total), dtype=mx.int32),
            "indicator": mx.array(indicator, dtype=mx.int32),
            "ref_latents": padded_ref_latents,
            "num_text_tokens": num_text,
            "cond_len": cond_len,
        }

    @staticmethod
    def encode_prompt(text_encoder: Ideogram46TextEncoder, inputs: dict[str, Any]) -> mx.array:
        # Text tokens come first and attend causally, so encoding the text alone gives the same features.
        token_ids = inputs["token_ids"]
        embeds = text_encoder.get_prompt_embeds(
            input_ids=token_ids,
            attention_mask=mx.ones(token_ids.shape, dtype=mx.int32),
            position_ids=inputs["text_position_ids"],
        ).astype(mx.float32)
        mx.eval(embeds)
        return embeds
