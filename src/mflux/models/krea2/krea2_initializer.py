import json
import struct
from pathlib import Path

import mlx.core as mx
from mlx import nn

import mflux.models.krea2.model.krea2_scheduler  # noqa: F401 — register er_sde/euler schedulers
from mflux.callbacks.callback_registry import CallbackRegistry
from mflux.models.common.config import ModelConfig
from mflux.models.common.lora.mapping.lora_loader import LoRALoader
from mflux.models.common.resolution.path_resolution import PathResolution
from mflux.models.common.resolution.prequantized_resolution import PrequantizedResolution
from mflux.models.common.ssd_stream.ssd_stream import SSDStream
from mflux.models.common.tokenizer import TokenizerLoader
from mflux.models.common.weights.loading.loaded_weights import LoadedWeights
from mflux.models.common.weights.loading.weight_applier import WeightApplier
from mflux.models.common.weights.loading.weight_loader import WeightLoader
from mflux.models.krea2.model.krea2_text_encoder.text_encoder import Krea2TextEncoder
from mflux.models.krea2.model.krea2_transformer.transformer import Krea2Transformer
from mflux.models.krea2.weights.krea2_lora_mapping import Krea2LoRAMapping
from mflux.models.krea2.weights.krea2_weight_definition import Krea2WeightDefinition
from mflux.models.qwen.model.qwen_vae.qwen_vae import QwenVAE


class Krea2Initializer:
    @staticmethod
    def init(
        model,
        model_config: ModelConfig,
        quantize: int | None,
        model_path: str | None = None,
        lora_paths: list[str] | None = None,
        lora_scales: list[float] | None = None,
        bake_lora: bool = True,
        ssd_stream: bool = False,
    ) -> None:
        if ssd_stream:
            Krea2Initializer.validate_ssd_stream(
                quantize,
                lora_paths,
                bake_lora,
                model_path=model_path,
                model_config=model_config,
            )
        download_patterns = Krea2WeightDefinition.get_download_patterns(model_config.model_name)
        path = SSDStream.weights_root(
            model_config,
            model_path,
            quantize,
            has_loras=bool(lora_paths),
            bake_lora=bake_lora,
            definition=Krea2WeightDefinition,
            ssd_stream=ssd_stream,
            download_patterns=download_patterns,
        )
        Krea2Initializer._init_config(model, model_config)
        model.ssd_stream = ssd_stream
        weights = Krea2Initializer._load_weights(path, model_config)
        Krea2Initializer._init_tokenizers(model, path)
        Krea2Initializer._init_models(model, model_config)
        Krea2Initializer._apply_weights(model, weights, quantize)
        Krea2Initializer._apply_lora(model, lora_paths, lora_scales, bake_lora, weights)
        del weights
        if ssd_stream:
            # Wrap before mx.eval(model) so the 28 transformer blocks and 36 text-encoder layers
            # are swapped for placeholders while still lazy instead of materializing in RAM.
            Krea2Initializer._apply_ssd_stream(model, path, download_patterns)
        mx.eval(model)
        mx.clear_cache()

    @staticmethod
    def validate_ssd_stream(
        quantize: int | None,
        lora_paths: list[str] | None,
        bake_lora: bool,
        *,
        model_path: str | None = None,
        model_config: ModelConfig | None = None,
    ) -> None:
        SSDStream.validate(
            quantize,
            lora_paths,
            bake_lora,
            allow_upstream=False,
            model_path=model_path,
            model_config=model_config,
        )
        upstream_repos = {ModelConfig.krea2().model_name, ModelConfig.krea2_raw().model_name}
        if model_path in upstream_repos:
            raise ValueError(SSDStream._upstream_error(model_path))
        if (
            model_path is None
            and model_config is not None
            and model_config.base_model is not None
            and model_config.model_name in upstream_repos
        ):
            raise ValueError(SSDStream._upstream_error(model_config.model_name))

    @staticmethod
    def _has_mflux_checkpoint(folder: Path) -> bool:
        shard_files = sorted(f for f in folder.glob("*.safetensors") if f.is_file() and not f.name.startswith("._"))
        if not shard_files:
            return False
        indexed = WeightLoader._indexed_shard_names(folder)
        present = [folder / name for name in indexed if (folder / name).is_file()] if indexed else []
        shard = present[0] if present else shard_files[0]
        try:
            with shard.open("rb") as file:
                raw_length = file.read(8)
                if len(raw_length) != 8:
                    return False
                header_length = struct.unpack("<Q", raw_length)[0]
                if header_length > shard.stat().st_size - 8:
                    return False
                header = json.loads(file.read(header_length))
        except (OSError, ValueError):
            return False
        metadata = header.get("__metadata__") if isinstance(header, dict) else None
        return isinstance(metadata, dict) and (
            metadata.get("quantization_level") is not None or metadata.get("mflux_version") is not None
        )

    @staticmethod
    def _transformer_stream_subdir(root: Path) -> str:
        # Mirror WeightLoader._load_component for Krea 2's transformer: root-level mflux-saved
        # shards (save_subdir="") take precedence; otherwise follow the variant selector so a
        # legacy transformer/ checkpoint is still chosen when an unrelated .safetensors (e.g. a
        # LoRA) sits at the root (#784).
        if Krea2Initializer._has_mflux_checkpoint(root):
            return ""
        try:
            return Krea2WeightDefinition._select_transformer_variant(root).hf_subdir
        except FileNotFoundError:
            return ""

    @staticmethod
    def _apply_ssd_stream(model, path: str, download_patterns: list[str] | None = None) -> None:
        root = SSDStream.resolve_root(path, Krea2WeightDefinition, download_patterns=download_patterns)
        SSDStream.wrap_component(
            root,
            "text_encoder",
            [(model.text_encoder.layers, "layers.")],
            cycle=False,
        )
        SSDStream.wrap_component(
            root,
            Krea2Initializer._transformer_stream_subdir(root),
            [(model.transformer.blocks, "blocks.")],
            cycle=True,
        )

    # The depth checkpoint's deltas, per block: five attention and three MLP projections.
    _CONTROL_TARGETS = ("attn.wq", "attn.wk", "attn.wv", "attn.wo", "attn.gate", "mlp.gate", "mlp.up", "mlp.down")

    @staticmethod
    def init_controlnet(
        model,
        model_config: ModelConfig,
        quantize: int | None,
        controlnet_path: str | None = None,
        controlnet_strength: float = 1.0,
        model_path: str | None = None,
        lora_paths: list[str] | None = None,
        lora_scales: list[float] | None = None,
        bake_lora: bool = True,
    ) -> None:
        # The depth checkpoint holds an input projection twice as wide plus attention/MLP deltas as
        # raw A/B matrices. On the original checkpoint they are merged into the dense weights and -q quantizes
        # after the merge; on a quantized save they stay live adapters, as a LoRA does with --no-bake-lora.
        control_source = controlnet_path or model_config.controlnet_model
        if control_source is None:
            # Checked before the base loads, which takes a while.
            raise ValueError("No depth ControlNet checkpoint: pass controlnet_path or a model config that names one.")
        path = PrequantizedResolution.weights_root(
            model_config,
            model_path,
            quantize,
            has_loras=bool(lora_paths),
            bake_lora=bake_lora,
            **PrequantizedResolution.layout(
                Krea2WeightDefinition, Krea2WeightDefinition.get_download_patterns(model_config.model_name)
            ),
        )
        Krea2Initializer._init_config(model, model_config)
        weights = Krea2Initializer._load_weights(path, model_config)
        Krea2Initializer._init_tokenizers(model, path)
        Krea2Initializer._init_models(model, model_config)
        model.controlnet_strength = controlnet_strength
        if weights.meta_data.quantization_level is not None:
            # A quantized save has no dense weights to merge into. first is replaced before the LoRAs, so a LoRA
            # on it applies to the control projection; the deltas go on after them, so a baked LoRA does not fold
            # them into the quantized weights as well.
            Krea2Initializer._apply_weights(model, weights, quantize)
            del weights
            first_w, first_b, pairs = Krea2Initializer._load_control_checkpoint(model.transformer, control_source)
            Krea2Initializer._set_control_first(model.transformer, first_w, first_b)
            Krea2Initializer._apply_controlnet_lora(model, lora_paths, lora_scales, bake_lora)
            Krea2Initializer._attach_control_adapters(model.transformer, pairs, controlnet_strength)
            mx.eval(model)
            mx.clear_cache()
            return
        Krea2Initializer._apply_weights(model, weights, quantize=None)
        del weights
        Krea2Initializer._apply_control_checkpoint(model, control_source, controlnet_strength)
        # A baked LoRA is folded into the merged dense weights before -q quantizes them, as mflux-generate-krea2
        # folds it before quantizing. dense_weights stays None: the checkpoint's own tree predates the control
        # merge, so folding from it would drop the control deltas. A LoRA that is not baked stays a live adapter
        # on the quantized layers.
        if bake_lora:
            Krea2Initializer._apply_controlnet_lora(model, lora_paths, lora_scales, bake_lora=True)
            Krea2Initializer._quantize_after_control(model, quantize)
        else:
            Krea2Initializer._quantize_after_control(model, quantize)
            Krea2Initializer._apply_controlnet_lora(model, lora_paths, lora_scales, bake_lora=False)
        mx.eval(model)
        mx.clear_cache()

    @staticmethod
    def _apply_controlnet_lora(
        model, lora_paths: list[str] | None, lora_scales: list[float] | None, bake_lora: bool
    ) -> None:
        model.lora_paths, model.lora_scales = LoRALoader.load_and_apply_lora(
            lora_mapping=Krea2LoRAMapping.get_mapping(),
            transformer=model.transformer,
            lora_paths=lora_paths,
            lora_scales=lora_scales,
            bake_lora=bake_lora,
            dense_weights=None,
        )

    @staticmethod
    def _quantize_after_control(model, quantize: int | None) -> None:
        if quantize is None:
            return
        # The same layers the base load quantizes: the definition's predicate, and no text encoder.
        components = {c.name: c for c in Krea2WeightDefinition.get_components()}
        for name, module in (
            ("vae", model.vae),
            ("transformer", model.transformer),
            ("text_encoder", model.text_encoder),
        ):
            if not components[name].skip_quantization:
                nn.quantize(module, bits=quantize, class_predicate=Krea2WeightDefinition.quantization_predicate)
        model.bits = quantize

    @staticmethod
    def _apply_control_checkpoint(model, source: str, strength: float) -> None:
        first_w, first_b, pairs = Krea2Initializer._load_control_checkpoint(model.transformer, source)
        Krea2Initializer._set_control_first(model.transformer, first_w, first_b)
        for (i, target), (a, b) in pairs.items():
            sub, attr = target.split(".")
            layer = getattr(getattr(model.transformer.blocks[i], sub), attr)
            layer.weight = layer.weight + (strength * (b @ a)).astype(layer.weight.dtype)

    @staticmethod
    def _load_control_checkpoint(
        transformer: Krea2Transformer, source: str
    ) -> tuple[mx.array, mx.array, dict[tuple[int, str], tuple[mx.array, mx.array]]]:
        root = PathResolution.resolve(source, ["*.safetensors"])
        files = [root] if root.is_file() else sorted(root.glob("*.safetensors"))
        if len(files) != 1:
            raise ValueError(f"Expected one ControlNet .safetensors file in {root}, found {len(files)}.")
        control = mx.load(str(files[0]))

        # Every shape is checked before anything changes, so a wrong file fails here and not mid-denoise.
        first_w = control.get("first.weight")
        first_b = control.get("first.bias")
        if first_w is None or first_b is None:
            raise ValueError(f"{files[0]} is not a Krea 2 depth ControlNet: 'first.weight'/'first.bias' are missing.")
        out_features = Krea2Initializer._weight_shape(transformer.first)[0]
        in_features = 2 * transformer.channels * transformer.patch**2
        if tuple(first_w.shape) != (out_features, in_features) or tuple(first_b.shape) != (out_features,):
            raise ValueError(
                f"Control 'first' is {tuple(first_w.shape)} + {tuple(first_b.shape)}, "
                f"expected {(out_features, in_features)} + {(out_features,)}."
            )
        # The file must hold exactly one A/B pair per block and target: a partial or foreign file would otherwise
        # load without part of the control.
        expected = {"first.weight", "first.bias"} | {
            f"blocks.{i}.{target}.{half}"
            for i in range(len(transformer.blocks))
            for target in Krea2Initializer._CONTROL_TARGETS
            for half in ("A", "B")
        }
        missing, unknown = sorted(expected - control.keys()), sorted(control.keys() - expected)
        if missing or unknown:
            raise ValueError(
                f"{files[0]} does not match the Krea 2 depth ControlNet: "
                f"{len(missing)} missing keys {missing[:3]}, {len(unknown)} unknown keys {unknown[:3]}."
            )
        # Only the A/B pairs are kept here: each B @ A is a full weight-sized matrix, so a merge forms them one
        # at a time (all 224 at once would hold about 48 GB in float32).
        pairs: dict[tuple[int, str], tuple[mx.array, mx.array]] = {}
        for i, block in enumerate(transformer.blocks):
            for target in Krea2Initializer._CONTROL_TARGETS:
                a = control[f"blocks.{i}.{target}.A"]
                b = control[f"blocks.{i}.{target}.B"]
                sub, attr = target.split(".")
                shape = Krea2Initializer._weight_shape(getattr(getattr(block, sub), attr))
                if a.shape[0] != b.shape[1] or (b.shape[0], a.shape[1]) != shape:
                    raise ValueError(f"Control delta blocks.{i}.{target} (B{tuple(b.shape)} @ A{tuple(a.shape)}) does not match weight {shape}.")  # fmt: off
                pairs[(i, target)] = (a, b)

        return first_w, first_b, pairs

    @staticmethod
    def _set_control_first(transformer: Krea2Transformer, first_w: mx.array, first_b: mx.array) -> None:
        # The reference projection is first(cat([img, ctrl])). Its image columns replace first's weight, so first
        # keeps its shape and a LoRA on it still fits; the depth columns become control_first. On a quantized save
        # first becomes a dense layer: it is small, and the file holds it whole.
        first = transformer.first
        dtype = first.scales.dtype if isinstance(first, nn.QuantizedLinear) else first.weight.dtype
        out_features, in_features = first_w.shape
        image_in = transformer.channels * transformer.patch**2
        transformer.first = nn.Linear(image_in, out_features, bias=True)
        transformer.first.weight = first_w[:, :image_in].astype(dtype)
        transformer.first.bias = first_b.astype(dtype)
        transformer.control_first = nn.Linear(in_features - image_in, out_features, bias=False)
        transformer.control_first.weight = first_w[:, image_in:].astype(dtype)

    @staticmethod
    def _attach_control_adapters(
        transformer: Krea2Transformer, pairs: dict[tuple[int, str], tuple[mx.array, mx.array]], strength: float
    ) -> None:
        # The same adapter a LoRA gets with --no-bake-lora, stacked with any live LoRA already on the layer.
        # control_first carries the model dtype: no LoRA targets it.
        dtype = transformer.control_first.weight.dtype
        for (i, target), (a, b) in pairs.items():
            LoRALoader._apply_lora_matrices_to_target(
                transformer,
                f"blocks.{i}.{target}",
                {"lora_A": a.T.astype(dtype), "lora_B": b.T.astype(dtype)},
                scale=strength,
                role=None,
            )

    @staticmethod
    def _weight_shape(layer: nn.Module) -> tuple[int, int]:
        # (out, in) of a dense or quantized Linear; a quantized one packs bits-wide inputs into uint32 words.
        out_features, in_features = layer.weight.shape
        if isinstance(layer, nn.QuantizedLinear):
            in_features = in_features * 32 // layer.bits
        return out_features, in_features

    @staticmethod
    def _init_tokenizers(model, model_path: str) -> None:
        model.tokenizers = TokenizerLoader.load_all(
            definitions=Krea2WeightDefinition.get_tokenizers(),
            model_path=model_path,
        )

    @staticmethod
    def _init_config(model, model_config: ModelConfig) -> None:
        model.prompt_cache = {}
        model.model_config = model_config
        model.callbacks = CallbackRegistry()
        model.tiling_config = None
        model.lora_paths = None
        model.lora_scales = None

    @staticmethod
    def _load_weights(model_path: str, model_config: ModelConfig) -> LoadedWeights:
        return WeightLoader.load(
            weight_definition=Krea2WeightDefinition,
            model_path=model_path,
            download_patterns=Krea2WeightDefinition.get_download_patterns(model_config.model_name),
        )

    @staticmethod
    def _init_models(model, model_config: ModelConfig) -> None:
        model.vae = QwenVAE()
        model.transformer = Krea2Transformer(**(model_config.transformer_overrides or {}))
        model.text_encoder = Krea2TextEncoder()

    @staticmethod
    def _apply_weights(model, weights: LoadedWeights, quantize: int | None) -> None:
        model.bits = WeightApplier.apply_and_quantize(
            weights=weights,
            quantize_arg=quantize,
            weight_definition=Krea2WeightDefinition,
            models={
                "vae": model.vae,
                "transformer": model.transformer,
                "text_encoder": model.text_encoder,
            },
        )

    @staticmethod
    def _apply_lora(
        model,
        lora_paths: list[str] | None,
        lora_scales: list[float] | None,
        bake_lora: bool,
        weights: LoadedWeights,
    ) -> None:
        model.lora_paths, model.lora_scales = LoRALoader.load_and_apply_lora(
            lora_mapping=Krea2LoRAMapping.get_mapping(),
            transformer=model.transformer,
            lora_paths=lora_paths,
            lora_scales=lora_scales,
            bake_lora=bake_lora,
            dense_weights=weights.dense_component("transformer"),
        )
