from typing import List

import mlx.core as mx
from mlx import nn

from mflux.models.common.config import ModelConfig
from mflux.models.common.weights.loading.weight_definition import ComponentDefinition, TokenizerDefinition
from mflux.models.flux2.weights.flux2_weight_mapping import Flux2WeightMapping
from mflux.models.ideogram4.model.ideogram4_text_encoder import Ideogram4Tokenizer
from mflux.models.ideogram4.weights.ideogram4_weight_mapping import Ideogram4WeightMapping


class Ideogram46WeightDefinition:
    @staticmethod
    def get_components() -> List[ComponentDefinition]:
        return [
            ComponentDefinition(
                name="vae",
                hf_subdir="vae",
                num_blocks=4,
                # bf16 decode measured 4.5x torch's bf16 error (max 0.45 on [-1, 1]); fp32 matches torch fp32.
                precision=mx.float32,
                skip_quantization=True,
                mapping_getter=Flux2WeightMapping.get_vae_mapping,
            ),
            ComponentDefinition(
                name="transformer",
                hf_subdir="transformer",
                precision=ModelConfig.precision,
            ),
            ComponentDefinition(
                name="text_encoder",
                hf_subdir="text_encoder",
                precision=ModelConfig.precision,
                weight_prefix_filters=["language_model."],
                key_transform=Ideogram4WeightMapping.transform_text_encoder_key,
            ),
        ]

    @staticmethod
    def get_tokenizers() -> List[TokenizerDefinition]:
        return [
            TokenizerDefinition(
                name="ideogram4_6",
                hf_subdir="tokenizer",
                tokenizer_class="AutoTokenizer",
                encoder_class=Ideogram4Tokenizer,
                max_length=2048,
                add_special_tokens=False,
                download_patterns=["tokenizer/**"],
            ),
        ]

    @staticmethod
    def get_download_patterns() -> List[str]:
        return [
            "model_index.json",
            "vae/*.safetensors",
            "vae/*.json",
            "transformer/*.safetensors",
            "transformer/*.json",
            "text_encoder/*.safetensors",
            "text_encoder/*.json",
            "tokenizer/**",
        ]

    @staticmethod
    def quantization_predicate(path: str, module) -> bool:
        return isinstance(module, nn.Linear)
