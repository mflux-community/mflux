from pathlib import Path

import mlx.core as mx

from mflux.callbacks.callback_registry import CallbackRegistry
from mflux.models.common.compute_precision import ComputePrecision
from mflux.models.common.config import ModelConfig
from mflux.models.common.lora.mapping.lora_loader import LoRALoader
from mflux.models.common.prompt_cache import PromptCache
from mflux.models.common.resolution.path_resolution import PathResolution
from mflux.models.common.resolution.prequantized_resolution import PrequantizedResolution
from mflux.models.common.ssd_stream.streamer import Streamer
from mflux.models.common.tokenizer import TokenizerLoader
from mflux.models.common.vae.block_decoder import VAEBlockDecoder
from mflux.models.common.weights.loading.loaded_weights import LoadedWeights
from mflux.models.common.weights.loading.weight_applier import WeightApplier
from mflux.models.common.weights.loading.weight_loader import WeightLoader
from mflux.models.z_image.model.z_image_text_encoder.small_text_encoder import ZImageSmallTextEncoder
from mflux.models.z_image.model.z_image_text_encoder.text_encoder import TextEncoder
from mflux.models.z_image.model.z_image_transformer.transformer import ZImageTransformer
from mflux.models.z_image.model.z_image_vae.vae import VAE
from mflux.models.z_image.variants.controlnet.transformer_controlnet import ZImageControlNet, ZImageControlNetConfig
from mflux.models.z_image.weights.z_image_controlnet_weight_definition import ZImageControlnetWeightDefinition
from mflux.models.z_image.weights.z_image_lora_mapping import ZImageLoRAMapping
from mflux.models.z_image.weights.z_image_weight_definition import (
    ZImageNoTextEncoderWeightDefinition,
    ZImageWeightDefinition,
)


class ZImageInitializer:
    @staticmethod
    def init(
        model,
        model_config: ModelConfig,
        quantize: int | None,
        model_path: str | None = None,
        lora_paths: list[str] | None = None,
        lora_scales: list[float] | None = None,
        bake_lora: bool = True,
        float32: bool = False,
        compute_precision: mx.Dtype | None = None,
        small_text_encoder: bool = False,
        ssd_stream: bool = False,
    ) -> None:
        if small_text_encoder:
            ZImageInitializer.validate_small_text_encoder(model_config)
        if ssd_stream:
            ZImageInitializer._check_ssd_stream(quantize, lora_paths, bake_lora, compute_precision)
        precision = ComputePrecision(compute_precision)
        definition = ZImageNoTextEncoderWeightDefinition if small_text_encoder else ZImageWeightDefinition
        path = PrequantizedResolution.weights_root(
            model_config,
            model_path,
            quantize,
            has_loras=bool(lora_paths),
            bake_lora=bake_lora,
            **PrequantizedResolution.layout(definition),
        )
        ZImageInitializer._init_config(model, model_config)
        model.small_text_encoder = small_text_encoder
        model.ssd_stream = ssd_stream
        if small_text_encoder:
            weights = ZImageInitializer._load_weights_without_text_encoder(path)
        else:
            weights = ZImageInitializer._load_weights(path)
        ZImageInitializer._init_tokenizers(model, path)
        ZImageInitializer._init_models(model)
        ZImageInitializer._apply_weights(model, weights, quantize)
        if small_text_encoder:
            model.text_encoder = ZImageSmallTextEncoder.load(bits=model.bits)
        ZImageInitializer._apply_lora(model, lora_paths, lora_scales, bake_lora, weights)
        model.float32 = float32
        model.transformer.set_float32(float32)
        if ssd_stream:
            # After set_float32, which finds the attention modules by walking the module tree.
            ZImageInitializer._apply_ssd_stream(model, path, definition)
        model.compute_precision = precision
        if compute_precision is not None:
            # Last, so it casts the final parameters, whatever quantization and LoRA produced.
            model.transformer.apply_compute_precision(precision)

    @staticmethod
    def _check_ssd_stream(
        quantize: int | None, lora_paths: list[str] | None, bake_lora: bool, compute_precision: mx.Dtype | None
    ) -> None:
        # Each would load, and then give a wrong image without a message. Stop before the weights are read.
        if quantize is not None:
            raise ValueError(
                "--ssd-stream cannot be combined with -q/--quantize: the streamer installs the saved weights over the "
                "layers, and layers that -q has quantized need packed weights. Stream a model that is already "
                "quantized (a pre-quantized repo, or a copy saved with `mflux-save -q N`) and do not pass -q."
            )
        if lora_paths and bake_lora:
            raise ValueError(
                "--ssd-stream cannot be combined with --bake-lora, which is the default for Z-Image: the streamer "
                "installs the saved weights over the layers, which would drop the baked LoRA. Pass --no-bake-lora."
            )
        if compute_precision is not None:
            raise ValueError(
                "--ssd-stream cannot be combined with --compute-precision: the cast is applied to the layers at load, "
                "and the streamer then installs the saved weights uncast."
            )

    @staticmethod
    def _apply_ssd_stream(model, path: str, definition) -> None:
        layout = PrequantizedResolution.layout(definition)
        root = PathResolution.resolve(
            path=path, patterns=layout["upstream_patterns"], saved_subdirs=layout["saved_subdirs"]
        )
        if not model.small_text_encoder:
            layers = model.text_encoder.layers
            Streamer(cycle=False, active_blocks=max(len(layers) - 1, 0)).wrap(layers, root / "text_encoder", "layers.")
        # The order the transformer runs the groups in.
        transformer_streamer = Streamer(cycle=True)
        for group in ("noise_refiner", "context_refiner", "layers"):
            transformer_streamer.wrap(getattr(model.transformer, group), root / "transformer", f"{group}.")

    @staticmethod
    def supports_small_text_encoder(model_config: ModelConfig) -> bool:
        # Compared by identity: the ControlNet entry shares the Turbo repo id.
        return model_config is ModelConfig.z_image_turbo()

    @staticmethod
    def validate_small_text_encoder(model_config: ModelConfig) -> None:
        if not ZImageInitializer.supports_small_text_encoder(model_config):
            raise ValueError("--small-text-encoder only works with Z-Image-Turbo.")

    @staticmethod
    def _init_config(model, model_config: ModelConfig) -> None:
        model.prompt_cache = PromptCache()
        model.model_config = model_config
        model.callbacks = CallbackRegistry()
        model.tiling_config = None

    @staticmethod
    def _load_weights(model_path: str) -> LoadedWeights:
        return WeightLoader.load(
            weight_definition=ZImageWeightDefinition,
            model_path=model_path,
        )

    @staticmethod
    def _load_weights_without_text_encoder(model_path: str) -> LoadedWeights:
        return WeightLoader.load(
            weight_definition=ZImageNoTextEncoderWeightDefinition,
            model_path=model_path,
        )

    @staticmethod
    def _init_tokenizers(model, model_path: str) -> None:
        model.tokenizers = TokenizerLoader.load_all(
            definitions=ZImageWeightDefinition.get_tokenizers(),
            model_path=model_path,
        )

    @staticmethod
    def _init_models(model) -> None:
        model.vae = VAE()
        model.vae.decode_mode = VAEBlockDecoder.LOW_MEMORY
        model.transformer = ZImageTransformer()
        model.text_encoder = None
        if not model.small_text_encoder:
            model.text_encoder = TextEncoder()

    @staticmethod
    def _apply_weights(model, weights: LoadedWeights, quantize: int | None) -> None:
        model.bits = WeightApplier.apply_and_quantize(
            weights=weights,
            quantize_arg=quantize,
            weight_definition=ZImageNoTextEncoderWeightDefinition
            if model.small_text_encoder
            else ZImageWeightDefinition,
            models=ZImageInitializer._weighted_models(model),
        )

    @staticmethod
    def _weighted_models(model) -> dict:
        models = {"vae": model.vae, "transformer": model.transformer}
        if not model.small_text_encoder:
            models["text_encoder"] = model.text_encoder
        return models

    @staticmethod
    def init_controlnet(
        model,
        model_config: ModelConfig,
        quantize: int | None,
        model_path: str | None = None,
        lora_paths: list[str] | None = None,
        lora_scales: list[float] | None = None,
        float32: bool = False,
    ) -> None:
        """
        Initialize Z-Image Turbo and attach a ControlNet module loaded from `model_config.controlnet_model`.
        """
        if model_config.controlnet_model is None:
            raise ValueError("ModelConfig.controlnet_model must be set for ControlNet variants.")

        # Base init (vae/transformer/text encoder/tokenizer/loras)
        ZImageInitializer.init(
            model=model,
            model_config=model_config,
            quantize=quantize,
            model_path=model_path,
            lora_paths=lora_paths,
            lora_scales=lora_scales,
            float32=float32,
        )

        # Load ControlNet config (best-effort) + weights. A model saved with mflux-save carries
        # its controlnet under controlnet/; honor it so offline reloads work and saved weights are
        # not silently swapped for the remote checkpoint.
        local_root = Path(model_path) if model_path is not None else None
        if local_root is not None and any((local_root / "controlnet").glob("*.safetensors")):
            controlnet_cfg = ZImageControlNetConfig.from_pretrained(str(local_root / "controlnet"))
            controlnet_component = next(
                c for c in ZImageControlnetWeightDefinition.get_components() if c.name == "controlnet"
            )
            controlnet_weights = WeightLoader.load_single_local(
                component=controlnet_component,
                root_path=local_root,
            )
        else:
            controlnet_cfg = ZImageControlNetConfig.from_pretrained(model_config.controlnet_model)
            controlnet_component = ZImageControlnetWeightDefinition.get_controlnet_component()
            controlnet_weights = WeightLoader.load_single(
                component=controlnet_component,
                repo_id=model_config.controlnet_model,
                file_pattern=ZImageInitializer._controlnet_file_pattern(model_config.controlnet_model),
            )

        model.controlnet = ZImageControlNet(config=controlnet_cfg)
        model.controlnet = ZImageControlNet.from_transformer(model.controlnet, model.transformer)
        model.controlnet.set_float32(float32)

        WeightApplier.apply_and_quantize_single(
            weights=controlnet_weights,
            model=model.controlnet,
            component=controlnet_component,
            quantize_arg=quantize,
            quantization_predicate=ZImageControlnetWeightDefinition.quantization_predicate,
        )

    @staticmethod
    def _controlnet_file_pattern(repo_id: str) -> str:
        # Avoid accidentally loading multiple safetensors from repos that ship several variants (e.g. Union + 8steps + Tile).
        if repo_id == "alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1":
            return "Z-Image-Turbo-Fun-Controlnet-Union-2.1.safetensors"
        # Fallback: load any single safetensors. (If the repo contains multiple, this may not be deterministic.)
        return "*.safetensors"

    @staticmethod
    def _apply_lora(
        model,
        lora_paths: list[str] | None,
        lora_scales: list[float] | None,
        bake_lora: bool,
        weights: LoadedWeights,
    ) -> None:
        model.lora_paths, model.lora_scales = LoRALoader.load_and_apply_lora(
            lora_mapping=ZImageLoRAMapping.get_mapping(),
            transformer=model.transformer,
            lora_paths=lora_paths,
            lora_scales=lora_scales,
            bake_lora=bake_lora,
            dense_weights=weights.dense_component("transformer"),
        )
