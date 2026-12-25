import mlx.core as mx

from mflux.callbacks.callback_registry import CallbackRegistry
from mflux.models.common.compute_precision import ComputePrecision
from mflux.models.common.config import ModelConfig
from mflux.models.common.lora.mapping.lora_loader import LoRALoader
from mflux.models.common.ssd_stream.ssd_stream import SSDStream
from mflux.models.common.tokenizer import TokenizerLoader
from mflux.models.common.vae.block_decoder import VAEBlockDecoder
from mflux.models.common.weights.loading.loaded_weights import LoadedWeights
from mflux.models.common.weights.loading.weight_applier import WeightApplier
from mflux.models.common.weights.loading.weight_loader import WeightLoader
from mflux.models.flux2.model.flux2_text_encoder.pruned_text_encoder import (
    SUPPORTED_JOINT_ATTENTION_DIM as PRUNED_JOINT_ATTENTION_DIM,
    Flux2PrunedTextEncoder,
)
from mflux.models.flux2.model.flux2_text_encoder.qwen3_text_encoder import Qwen3TextEncoder
from mflux.models.flux2.model.flux2_text_encoder.small_text_encoder import (
    SUPPORTED_JOINT_ATTENTION_DIM,
    Flux2SmallTextEncoder,
)
from mflux.models.flux2.model.flux2_transformer.transformer import Flux2Transformer
from mflux.models.flux2.model.flux2_vae.small_decoder import Flux2SmallDecoderLoader
from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
from mflux.models.flux2.weights.flux2_lora_mapping import Flux2LoRAMapping
from mflux.models.flux2.weights.flux2_weight_definition import (
    Flux2KleinNoTextEncoderWeightDefinition,
    Flux2KleinWeightDefinition,
)

SMALL_TEXT_ENCODER_UNSUPPORTED = (
    "--small-text-encoder only works with FLUX.2-klein-4B / klein-base-4B and "
    "FLUX.2-klein-9B / klein-9b-kv / klein-base-9B."
)


class Flux2Initializer:
    @staticmethod
    def init(
        model,
        model_config: ModelConfig,
        quantize: int | None,
        model_path: str | None = None,
        lora_paths: list[str] | None = None,
        lora_scales: list[float] | None = None,
        bake_lora: bool = True,
        compute_precision: mx.Dtype | None = None,
        small_text_encoder: bool = False,
        small_decoder: bool = False,
        ssd_stream: bool = False,
    ) -> None:
        if small_text_encoder:
            Flux2Initializer.validate_small_text_encoder(model_config)
        if ssd_stream:
            SSDStream.validate(
                quantize,
                lora_paths,
                bake_lora,
                allow_upstream=False,
                model_path=model_path,
                model_config=model_config,
            )
        precision = ComputePrecision(compute_precision)
        definition = Flux2KleinNoTextEncoderWeightDefinition if small_text_encoder else Flux2KleinWeightDefinition
        path = SSDStream.weights_root(
            model_config,
            model_path,
            quantize,
            has_loras=bool(lora_paths),
            bake_lora=bake_lora,
            definition=definition,
            ssd_stream=ssd_stream,
        )
        Flux2Initializer._init_config(model, model_config)
        model.small_text_encoder = small_text_encoder
        model.ssd_stream = ssd_stream
        if small_text_encoder:
            weights = Flux2Initializer._load_weights_without_text_encoder(path)
        else:
            weights = Flux2Initializer._load_weights(path)
        Flux2Initializer._init_tokenizers(model, path)
        Flux2Initializer._init_models(model)
        Flux2Initializer._apply_weights(model, weights, quantize)
        if small_text_encoder:
            model.text_encoder = Flux2Initializer.load_small_text_encoder(model_config, bits=model.bits)
        model.small_decoder = small_decoder
        if small_decoder:
            model.vae = Flux2SmallDecoderLoader.with_small_decoder(model.vae, bits=model.bits)
        Flux2Initializer._apply_lora(model, lora_paths, lora_scales, bake_lora, weights)
        model.compute_precision = precision
        if compute_precision is not None:
            # Last, so it casts the final parameters, whatever quantization and LoRA produced.
            model.transformer.apply_compute_precision(precision)
        if ssd_stream:
            Flux2Initializer._apply_ssd_stream(model, path, definition)

    @staticmethod
    def supports_small_text_encoder(model_config: ModelConfig) -> bool:
        return model_config.transformer_overrides.get("joint_attention_dim") in (
            SUPPORTED_JOINT_ATTENTION_DIM,
            PRUNED_JOINT_ATTENTION_DIM,
        )

    @staticmethod
    def load_small_text_encoder(
        model_config: ModelConfig, bits: int | None
    ) -> Flux2SmallTextEncoder | Flux2PrunedTextEncoder:
        # The one place that picks the encoder behind --small-text-encoder.
        if model_config.transformer_overrides.get("joint_attention_dim") == PRUNED_JOINT_ATTENTION_DIM:
            return Flux2PrunedTextEncoder.load(bits=bits)
        return Flux2SmallTextEncoder.load(bits=bits)

    @staticmethod
    def validate_small_text_encoder(model_config: ModelConfig) -> None:
        if not Flux2Initializer.supports_small_text_encoder(model_config):
            raise ValueError(SMALL_TEXT_ENCODER_UNSUPPORTED)

    @staticmethod
    def _init_config(model, model_config: ModelConfig) -> None:
        model.prompt_cache = {}
        model.model_config = model_config
        model.callbacks = CallbackRegistry()
        model.tiling_config = None

    @staticmethod
    def _load_weights(model_path: str) -> LoadedWeights:
        return WeightLoader.load(
            weight_definition=Flux2KleinWeightDefinition,
            model_path=model_path,
        )

    @staticmethod
    def _load_weights_without_text_encoder(model_path: str) -> LoadedWeights:
        return WeightLoader.load(
            weight_definition=Flux2KleinNoTextEncoderWeightDefinition,
            model_path=model_path,
        )

    @staticmethod
    def _init_tokenizers(model, model_path: str) -> None:
        model.tokenizers = TokenizerLoader.load_all(
            definitions=Flux2KleinWeightDefinition.get_tokenizers(),
            model_path=model_path,
        )

    @staticmethod
    def _init_models(model) -> None:
        model.vae = Flux2VAE()
        model.vae.decode_mode = VAEBlockDecoder.LOW_MEMORY
        model.transformer = Flux2Transformer(**model.model_config.transformer_overrides)
        model.text_encoder = None
        if not model.small_text_encoder:
            model.text_encoder = Qwen3TextEncoder(**model.model_config.text_encoder_overrides)

    @staticmethod
    def _apply_weights(model, weights: LoadedWeights, quantize: int | None) -> None:
        model.bits = WeightApplier.apply_and_quantize(
            weights=weights,
            quantize_arg=quantize,
            weight_definition=Flux2KleinNoTextEncoderWeightDefinition
            if model.small_text_encoder
            else Flux2KleinWeightDefinition,
            models=Flux2Initializer._weighted_models(model),
        )

    @staticmethod
    def _weighted_models(model) -> dict:
        models = {"vae": model.vae, "transformer": model.transformer}
        if not model.small_text_encoder:
            models["text_encoder"] = model.text_encoder
        return models

    @staticmethod
    def _apply_lora(
        model,
        lora_paths: list[str] | None,
        lora_scales: list[float] | None,
        bake_lora: bool,
        weights: LoadedWeights,
    ) -> None:
        model.lora_paths, model.lora_scales = LoRALoader.load_and_apply_lora(
            lora_mapping=Flux2LoRAMapping.get_mapping(),
            transformer=model.transformer,
            lora_paths=lora_paths,
            lora_scales=lora_scales,
            bake_lora=bake_lora,
            dense_weights=weights.dense_component("transformer"),
        )

    @staticmethod
    def _apply_ssd_stream(model, path: str, definition) -> None:
        root = SSDStream.resolve_root(path, definition)
        if not model.small_text_encoder:
            SSDStream.wrap_component(
                root,
                "text_encoder",
                [(model.text_encoder.layers, "layers.")],
                cycle=False,
            )
        SSDStream.wrap_component(
            root,
            "transformer",
            [
                (model.transformer.transformer_blocks, "transformer_blocks."),
                (model.transformer.single_transformer_blocks, "single_transformer_blocks."),
            ],
            cycle=True,
        )
