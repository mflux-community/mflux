from typing import List

from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.weights.loading.weight_definition import ComponentDefinition, TokenizerDefinition
from mflux.models.kandinsky_imagesr.weights.kandinsky_imagesr_weight_mapping import KandinskyImageSRWeightMapping


class KandinskyImageSRWeightDefinition:
    # Keep patch input/output heads and FP32 output modulation dense when quantizing.
    _UNQUANTIZED_PREFIXES = ("visual_embeddings.", "out_layer.")

    @staticmethod
    def resolve(
        model_config: ModelConfig,
    ) -> type["KandinskyImageSRWeightDefinition | KandinskyImageSRFlashWeightDefinition"]:
        overrides = model_config.transformer_overrides or {}
        if overrides.get("flash") or overrides.get("flash_layout") is not None:
            return KandinskyImageSRFlashWeightDefinition
        return KandinskyImageSRWeightDefinition

    @staticmethod
    def get_components() -> List[ComponentDefinition]:
        return [
            ComponentDefinition(
                name="vae",
                hf_subdir="vae",
                num_blocks=4,
                precision=ModelConfig.precision,
                mapping_getter=KandinskyImageSRWeightMapping.get_vae_mapping,
            ),
            ComponentDefinition(
                name="transformer",
                hf_subdir="transformer",
                num_blocks=50,
                # Preserve native mixed precision: FP32 modulation/bias/time tables, BF16 weights.
                precision=None,
                mapping_getter=KandinskyImageSRWeightMapping.get_transformer_mapping,
            ),
        ]

    @staticmethod
    def get_tokenizers() -> List[TokenizerDefinition]:
        return []

    @staticmethod
    def get_download_patterns() -> List[str]:
        return [
            "vae/*.safetensors",
            "vae/*.json",
            "transformer/*.safetensors",
            "transformer/*.json",
        ]

    @staticmethod
    def quantization_predicate(path: str, module) -> bool:
        if not hasattr(module, "to_quantized"):
            return False
        if path.startswith(KandinskyImageSRWeightDefinition._UNQUANTIZED_PREFIXES):
            return False
        return True


class KandinskyImageSRFlashWeightDefinition(KandinskyImageSRWeightDefinition):
    @staticmethod
    def get_components() -> List[ComponentDefinition]:
        return [
            ComponentDefinition(
                name="vae",
                hf_subdir="vae",
                num_blocks=4,
                precision=ModelConfig.precision,
                mapping_getter=KandinskyImageSRWeightMapping.get_vae_mapping,
            ),
            ComponentDefinition(
                name="transformer",
                hf_subdir="transformer",
                num_blocks=47,
                precision=None,
                mapping_getter=KandinskyImageSRWeightMapping.get_flash_transformer_mapping,
            ),
        ]
