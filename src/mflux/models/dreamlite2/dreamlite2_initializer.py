import mlx.core as mx

from mflux.callbacks.callback_registry import CallbackRegistry
from mflux.models.common.compute_precision import ComputePrecision
from mflux.models.common.config import ModelConfig
from mflux.models.common.resolution.prequantized_resolution import PrequantizedResolution
from mflux.models.common.tokenizer import TokenizerLoader
from mflux.models.common.weights.loading.weight_applier import WeightApplier
from mflux.models.common.weights.loading.weight_loader import WeightLoader
from mflux.models.common_models.qwen3_5 import Qwen35TextModel
from mflux.models.dreamlite2.model.dreamlite2_text_encoder.prompt_encoder import QWEN3_5_0_8B_TEXT_CONFIG
from mflux.models.dreamlite2.model.dreamlite2_transformer.transformer import DreamLite2Transformer2DModel
from mflux.models.dreamlite2.model.dreamlite2_vae.vae import DreamLite2TAEF2
from mflux.models.dreamlite2.weights.dreamlite2_weight_definition import DreamLite2WeightDefinition


class DreamLite2Initializer:
    @staticmethod
    def init(
        model,
        model_config: ModelConfig,
        quantize: int | None,
        model_path: str | None = None,
        compute_precision: mx.Dtype | None = None,
    ) -> None:
        definition = DreamLite2WeightDefinition
        precision = ComputePrecision(compute_precision)
        path = PrequantizedResolution.weights_root(
            model_config,
            model_path,
            quantize,
            **PrequantizedResolution.layout(definition),
        )
        model.prompt_cache = {}
        model.model_config = model_config
        model.callbacks = CallbackRegistry()
        model.tiling_config = None
        model.lora_paths = None
        model.lora_scales = None
        weights = WeightLoader.load(weight_definition=definition, model_path=path)
        tokenizers = TokenizerLoader.load_all(definitions=definition.get_tokenizers(), model_path=path)
        model.tokenizers = tokenizers
        model.tokenizer = tokenizers["qwen3_5"].tokenizer
        model.vae = DreamLite2TAEF2()
        model.transformer = DreamLite2Transformer2DModel()
        model.text_encoder = Qwen35TextModel(
            layer_types=Qwen35TextModel.layer_types_for(
                QWEN3_5_0_8B_TEXT_CONFIG["num_hidden_layers"],
                QWEN3_5_0_8B_TEXT_CONFIG["full_attention_interval"],
            ),
            fused_norm=False,
            beta_in_float32=True,
            **QWEN3_5_0_8B_TEXT_CONFIG,
        )
        model.bits = WeightApplier.apply_and_quantize(
            weights=weights,
            quantize_arg=quantize,
            weight_definition=definition,
            models={
                "vae": model.vae,
                "transformer": model.transformer,
                "text_encoder": model.text_encoder,
            },
        )
        model.compute_precision = precision
        precision.apply(model.transformer, (DreamLite2Transformer2DModel,))
