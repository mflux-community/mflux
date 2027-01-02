from typing import List

import mlx.core as mx

from mflux.models.common.tokenizer import LanguageTokenizer
from mflux.models.common.weights.loading.weight_definition import ComponentDefinition, TokenizerDefinition
from mflux.models.common.weights.mapping.weight_transforms import WeightTransforms


class DreamLite2WeightDefinition:
    TEXT_ENCODER_PREFIX = "model.language_model."

    @staticmethod
    def get_components() -> List[ComponentDefinition]:
        return [
            ComponentDefinition(
                name="vae",
                hf_subdir="vae",
                precision=mx.float32,
                weight_transform=DreamLite2WeightDefinition._conv_weight,
            ),
            ComponentDefinition(
                name="transformer",
                hf_subdir="transformer",
                precision=mx.bfloat16,
                weight_transform=DreamLite2WeightDefinition._conv_weight,
            ),
            ComponentDefinition(
                name="text_encoder",
                hf_subdir="text_encoder",
                precision=mx.bfloat16,
                key_transform=DreamLite2WeightDefinition._text_encoder_key,
            ),
        ]

    @staticmethod
    def get_tokenizers() -> List[TokenizerDefinition]:
        return [
            TokenizerDefinition(
                name="qwen3_5",
                hf_subdir="tokenizer",
                tokenizer_class="AutoTokenizer",
                encoder_class=LanguageTokenizer,
                download_patterns=[
                    "tokenizer/tokenizer*",
                    "tokenizer/vocab.json",
                    "tokenizer/merges.txt",
                    "tokenizer/chat_template.jinja",
                ],
            ),
        ]

    @staticmethod
    def get_download_patterns() -> List[str]:
        return [
            "vae/*.safetensors",
            "vae/*.json",
            "transformer/*.safetensors",
            "transformer/*.json",
            "text_encoder/*.safetensors",
            "text_encoder/*.json",
            "tokenizer/*",
        ]

    @staticmethod
    def quantization_predicate(path: str, module) -> bool:
        # Keep tiny conditioning MLP, norms, and VAE dense; quantize linear transformer & LLM blocks
        if path.startswith(("time_embed", "dl2_time_mlp", "caption_projection", "dl2_patch_embed", "dl2_unpatch")):
            return False
        if path.startswith(("encoder", "decoder")):
            return False
        return hasattr(module, "to_quantized")

    @staticmethod
    def _conv_weight(key: str, weight: mx.array) -> mx.array:
        return WeightTransforms.transpose_conv2d_weight(weight)

    @staticmethod
    def _text_encoder_key(key: str) -> str | None:
        prefix = DreamLite2WeightDefinition.TEXT_ENCODER_PREFIX
        if not key.startswith(prefix):
            return None
        return key.removeprefix(prefix)
