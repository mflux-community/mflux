from mflux.callbacks.callback_registry import CallbackRegistry
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.resolution.prequantized_resolution import PrequantizedResolution
from mflux.models.common.weights.loading.loaded_weights import LoadedWeights
from mflux.models.common.weights.loading.weight_applier import WeightApplier
from mflux.models.common.weights.loading.weight_loader import WeightLoader
from mflux.models.flux.model.flux_vae.vae import VAE
from mflux.models.kandinsky_imagesr.model.kandinsky_imagesr_transformer.transformer import (
    KandinskyImageSRTransformer,
)
from mflux.models.kandinsky_imagesr.weights.kandinsky_imagesr_weight_definition import (
    KandinskyImageSRWeightDefinition,
)


class KandinskyImageSRInitializer:
    @staticmethod
    def init(
        model,
        model_config: ModelConfig,
        quantize: int | None = None,
        model_path: str | None = None,
    ) -> None:
        weight_definition = KandinskyImageSRWeightDefinition.resolve(model_config)
        path = PrequantizedResolution.weights_root(
            model_config, model_path, quantize, **PrequantizedResolution.layout(weight_definition)
        )
        KandinskyImageSRInitializer._init_config(model, model_config)
        weights = KandinskyImageSRInitializer._load_weights(path, weight_definition)
        KandinskyImageSRInitializer._init_models(model, model_config)
        KandinskyImageSRInitializer._apply_weights(model, weights, quantize, weight_definition)

    @staticmethod
    def _init_config(model, model_config: ModelConfig) -> None:
        model.model_config = model_config
        model.callbacks = CallbackRegistry()
        model.tiling_config = None
        model.lora_paths = []
        model.lora_scales = []

    @staticmethod
    def _load_weights(model_path: str, weight_definition) -> LoadedWeights:
        return WeightLoader.load(
            weight_definition=weight_definition,
            model_path=model_path,
        )

    @staticmethod
    def _init_models(model, model_config: ModelConfig) -> None:
        model.vae = VAE()
        # Kandinsky ImageSR scales FLUX latents by scaling_factor (0.3611) without shift_factor.
        model.vae.shift_factor = 0.0
        model.transformer = KandinskyImageSRTransformer(**(model_config.transformer_overrides or {}))

    @staticmethod
    def _apply_weights(model, weights: LoadedWeights, quantize: int | None, weight_definition) -> None:
        model.bits = WeightApplier.apply_and_quantize(
            weights=weights,
            quantize_arg=quantize,
            weight_definition=weight_definition,
            models={
                "vae": model.vae,
                "transformer": model.transformer,
            },
        )
