import json
from argparse import Namespace
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from mflux.cli.capabilities import describe_command
from mflux.models.common.config import ModelConfig
from mflux.models.common.lora.layer.fused_linear_lora_layer import FusedLoRALinear
from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear
from mflux.models.common.resolution.prequantized_resolution import PrequantizedResolution
from mflux.models.common.ssd_stream.ssd_stream import SSDStream
from mflux.models.common.ssd_stream.streamer import StreamedBlock
from mflux.models.common.weights.loading.weight_applier import WeightApplier
from mflux.models.common.weights.loading.weight_loader import WeightLoader
from mflux.models.common.weights.saving.model_saver import ModelSaver
from mflux.models.krea2.krea2_initializer import Krea2Initializer
from mflux.models.krea2.model.krea2_text_encoder.text_encoder import Krea2TextEncoder
from mflux.models.krea2.model.krea2_transformer.transformer import Krea2Transformer
from mflux.models.krea2.variants.txt2img import krea2 as krea2_module
from mflux.models.krea2.variants.txt2img.krea2 import Krea2
from mflux.models.krea2.weights.krea2_weight_definition import Krea2WeightDefinition
from mflux.utils.generated_image import GeneratedImage
from tests.model_saving.tiny_checkpoint_helper import TinyCheckpointRoundtrip, TinyVAEStandIn

pytestmark = pytest.mark.fast


class Krea2StreamSupport:
    # head_dim = features // heads = 16 keeps Krea2RopeEmbedder's 3-axis split valid.
    TRANSFORMER = dict(
        features=32,
        tdim=16,
        txtdim=16,
        heads=2,
        kvheads=1,
        multiplier=2,
        layers=3,
        patch=2,
        channels=16,
        theta=1000,
        txtlayers=12,
        txtheads=2,
        txtkvheads=1,
    )
    QUANTIZED_TRANSFORMER = dict(
        features=64,
        tdim=64,
        txtdim=64,
        heads=4,
        kvheads=2,
        multiplier=2,
        layers=2,
        patch=2,
        channels=16,
        theta=1000,
        txtlayers=12,
        txtheads=4,
        txtkvheads=2,
    )
    TEXT_ENCODER = dict(
        vocab_size=64,
        hidden_size=16,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=32,
        head_dim=8,
    )

    @staticmethod
    def randomized(module, seed: int):
        rng = np.random.default_rng(seed)
        weights = []
        for name, value in sorted(tree_flatten(module.parameters())):
            data = rng.standard_normal(value.shape).astype(np.float32) * 0.1
            if "norm" in name or name.endswith(".scale"):
                data += 1.0
            weights.append((name, mx.array(data)))
        module.load_weights(weights)
        mx.eval(module.parameters())
        return module

    @staticmethod
    def transformer(*, quantized_dims: bool = False) -> Krea2Transformer:
        cfg = Krea2StreamSupport.QUANTIZED_TRANSFORMER if quantized_dims else Krea2StreamSupport.TRANSFORMER
        return Krea2StreamSupport.randomized(Krea2Transformer(**cfg), 401 if not quantized_dims else 411)

    @staticmethod
    def text_encoder(*, hidden_size: int = 16) -> Krea2TextEncoder:
        cfg = Krea2StreamSupport.TEXT_ENCODER | (
            {"hidden_size": hidden_size, "intermediate_size": hidden_size, "head_dim": hidden_size // 2}
            if hidden_size != 16
            else {}
        )
        return Krea2StreamSupport.randomized(Krea2TextEncoder(**cfg), 402)

    @staticmethod
    def save_sharded(module, folder, key_prefix: str = "") -> None:
        folder.mkdir(parents=True, exist_ok=True)
        weights = {f"{key_prefix}{name}": value for name, value in tree_flatten(module.parameters())}
        names = sorted(weights)
        shards = {"0.safetensors": names[::2], "1.safetensors": names[1::2]}
        weight_map = {}
        for shard, keys in shards.items():
            mx.save_safetensors(str(folder / shard), {key: weights[key] for key in keys})
            weight_map.update(dict.fromkeys(keys, shard))
        (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    @staticmethod
    def save_single_file(module, folder, filename: str = "model.safetensors", key_prefix: str = "") -> None:
        folder.mkdir(parents=True, exist_ok=True)
        weights = {f"{key_prefix}{name}": value for name, value in tree_flatten(module.parameters())}
        mx.save_safetensors(str(folder / filename), weights)

    @staticmethod
    def installed(blocks) -> bool:
        return any(value.size > 1 for block in blocks for _, value in tree_flatten(block.module.parameters()))

    @staticmethod
    def inputs(*, txtdim: int = 16, txtlayers: int = 12):
        rng = np.random.default_rng(41)
        hidden = mx.array(rng.standard_normal((1, 16, 4, 4)).astype(np.float32))
        context = mx.array(rng.standard_normal((1, 3, txtlayers * txtdim)).astype(np.float32))
        uncond = mx.array(rng.standard_normal((1, 3, txtlayers * txtdim)).astype(np.float32))
        return hidden, context, uncond


@pytest.mark.parametrize("transformer_subdir", ["", "transformer"])
def test_streamed_transformer_matches_resident_for_two_steps_and_cfg(tmp_path, transformer_subdir):
    transformer = Krea2StreamSupport.transformer()
    text_encoder = Krea2StreamSupport.text_encoder()
    hidden, context, uncond = Krea2StreamSupport.inputs()

    steps = [mx.array([1.0]), mx.array([0.5])]
    expected = [np.array(transformer(hidden, t, ctx)) for t in steps for ctx in (context, uncond)]

    Krea2StreamSupport.save_sharded(transformer, tmp_path / transformer_subdir)
    Krea2StreamSupport.save_sharded(text_encoder, tmp_path / "text_encoder")
    model = SimpleNamespace(transformer=transformer, text_encoder=text_encoder)
    Krea2Initializer._apply_ssd_stream(model, str(tmp_path))

    assert all(isinstance(block, StreamedBlock) for block in transformer.blocks)
    assert not Krea2StreamSupport.installed(transformer.blocks)

    idx = 0
    for t in steps:
        for ctx in (context, uncond):
            actual = np.array(transformer(hidden, t, ctx))
            np.testing.assert_array_equal(actual, expected[idx])
            assert not Krea2StreamSupport.installed(transformer.blocks)
            idx += 1


def test_streamed_text_encoder_matches_resident(tmp_path):
    transformer = Krea2StreamSupport.transformer()
    encoder = Krea2StreamSupport.text_encoder()
    ids = mx.array([[1, 5, 7, 2, 9]])
    expected_states = [np.array(h.astype(mx.float32)) for h in encoder(ids)]
    expected_embeds = np.array(encoder.get_prompt_embeds(ids, tap_layers=(1, 2, 3, 4)).astype(mx.float32))

    Krea2StreamSupport.save_sharded(transformer, tmp_path)
    Krea2StreamSupport.save_sharded(encoder, tmp_path / "text_encoder")

    model = SimpleNamespace(transformer=transformer, text_encoder=encoder)
    Krea2Initializer._apply_ssd_stream(model, str(tmp_path))

    assert all(isinstance(layer, StreamedBlock) for layer in encoder.layers)
    assert not Krea2StreamSupport.installed(encoder.layers)
    for _ in range(2):
        actual_states = [np.array(h.astype(mx.float32)) for h in encoder(ids)]
        for actual, expected in zip(actual_states, expected_states):
            np.testing.assert_array_equal(actual, expected)
        actual_embeds = np.array(encoder.get_prompt_embeds(ids, tap_layers=(1, 2, 3, 4)).astype(mx.float32))
        np.testing.assert_array_equal(actual_embeds, expected_embeds)
        assert not Krea2StreamSupport.installed(encoder.layers)
        assert all(layer.streamer.pending == {} for layer in encoder.layers)


def test_streamed_quantized_mflux_save_checkpoint_matches_resident(tmp_path):
    # End-to-end check against real ModelSaver -> WeightLoader -> WeightApplier quantized layout,
    # including root transformer shards, skip_quantization on text_encoder, and mx.eval(model).
    transformer = Krea2StreamSupport.transformer(quantized_dims=True)
    text_encoder = Krea2StreamSupport.text_encoder(hidden_size=64)
    components = {"vae": TinyVAEStandIn(), "transformer": transformer, "text_encoder": text_encoder}
    TinyCheckpointRoundtrip._quantize(components, Krea2WeightDefinition, 8)
    save_dir = tmp_path / "krea2-q8"
    ModelSaver.save_model(
        model=TinyCheckpointRoundtrip._as_model(components, Krea2WeightDefinition),
        bits=8,
        base_path=str(save_dir),
        weight_definition=Krea2WeightDefinition,
    )

    reloaded_transformer = Krea2Transformer(**Krea2StreamSupport.QUANTIZED_TRANSFORMER)
    reloaded_encoder = Krea2TextEncoder(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=64,
        head_dim=32,
    )
    weights = WeightLoader.load(
        weight_definition=Krea2WeightDefinition,
        model_path=str(save_dir),
        download_patterns=Krea2WeightDefinition.get_download_patterns(ModelConfig.krea2().model_name),
    )
    WeightApplier.apply_and_quantize(
        weights=weights,
        quantize_arg=None,
        weight_definition=Krea2WeightDefinition,
        models={"vae": TinyVAEStandIn(), "transformer": reloaded_transformer, "text_encoder": reloaded_encoder},
    )

    hidden, context, _ = Krea2StreamSupport.inputs(txtdim=64, txtlayers=12)
    t = mx.array([0.8])
    expected = np.array(reloaded_transformer(hidden, t, context))

    model = Krea2.__new__(Krea2)
    Krea2.__base__.__init__(model)
    model.vae = TinyVAEStandIn()
    model.transformer = reloaded_transformer
    model.text_encoder = reloaded_encoder
    model.ssd_stream = True
    Krea2Initializer._apply_ssd_stream(
        model,
        str(save_dir),
        Krea2WeightDefinition.get_download_patterns(ModelConfig.krea2().model_name),
    )
    # Matches Krea2Initializer.init: evaluating the wrapped model keeps blocks as placeholders.
    mx.eval(model)
    assert not Krea2StreamSupport.installed(reloaded_transformer.blocks)
    assert not Krea2StreamSupport.installed(reloaded_encoder.layers)

    actual = np.array(reloaded_transformer(hidden, t, context))
    np.testing.assert_array_equal(actual, expected)
    assert not Krea2StreamSupport.installed(reloaded_transformer.blocks)


def test_legacy_transformer_subdir_streams_when_root_has_unrelated_lora(tmp_path):
    transformer = Krea2StreamSupport.transformer(quantized_dims=True)
    text_encoder = Krea2StreamSupport.text_encoder(hidden_size=64)
    components = {"vae": TinyVAEStandIn(), "transformer": transformer, "text_encoder": text_encoder}
    TinyCheckpointRoundtrip._quantize(components, Krea2WeightDefinition, 8)
    save_dir = tmp_path / "krea2-legacy-q8"
    ModelSaver.save_model(
        model=TinyCheckpointRoundtrip._as_model(components, Krea2WeightDefinition),
        bits=8,
        base_path=str(save_dir),
        weight_definition=Krea2WeightDefinition,
    )
    # Move root transformer shards into the legacy transformer/ subdir (#784) and drop an
    # unrelated LoRA file at the root.
    legacy_dir = save_dir / "transformer"
    legacy_dir.mkdir()
    for root_file in list(save_dir.glob("*.safetensors")) + list(save_dir.glob("*.safetensors.index.json")):
        root_file.rename(legacy_dir / root_file.name)
    mx.save_safetensors(str(save_dir / "adapter.safetensors"), {"lora_A": mx.zeros((2, 2))})

    reloaded_transformer = Krea2Transformer(**Krea2StreamSupport.QUANTIZED_TRANSFORMER)
    reloaded_encoder = Krea2TextEncoder(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=64,
        head_dim=32,
    )
    weights = WeightLoader.load(
        weight_definition=Krea2WeightDefinition,
        model_path=str(save_dir),
        download_patterns=Krea2WeightDefinition.get_download_patterns(ModelConfig.krea2().model_name),
    )
    WeightApplier.apply_and_quantize(
        weights=weights,
        quantize_arg=None,
        weight_definition=Krea2WeightDefinition,
        models={"vae": TinyVAEStandIn(), "transformer": reloaded_transformer, "text_encoder": reloaded_encoder},
    )

    hidden, context, _ = Krea2StreamSupport.inputs(txtdim=64, txtlayers=12)
    t = mx.array([0.8])
    expected = np.array(reloaded_transformer(hidden, t, context))

    assert Krea2Initializer._transformer_stream_subdir(save_dir) == "transformer"
    model = SimpleNamespace(transformer=reloaded_transformer, text_encoder=reloaded_encoder)
    Krea2Initializer._apply_ssd_stream(
        model,
        str(save_dir),
        Krea2WeightDefinition.get_download_patterns(ModelConfig.krea2().model_name),
    )
    mx.eval(reloaded_transformer, reloaded_encoder)
    assert all(isinstance(block, StreamedBlock) for block in reloaded_transformer.blocks)
    assert not Krea2StreamSupport.installed(reloaded_transformer.blocks)

    actual = np.array(reloaded_transformer(hidden, t, context))
    np.testing.assert_array_equal(actual, expected)
    assert not Krea2StreamSupport.installed(reloaded_transformer.blocks)


def test_root_saved_checkpoint_stays_selected_over_transformer_dir_and_extra_lora(tmp_path):
    transformer = Krea2StreamSupport.transformer(quantized_dims=True)
    text_encoder = Krea2StreamSupport.text_encoder(hidden_size=64)
    components = {"vae": TinyVAEStandIn(), "transformer": transformer, "text_encoder": text_encoder}
    TinyCheckpointRoundtrip._quantize(components, Krea2WeightDefinition, 8)
    save_dir = tmp_path / "krea2-root-q8"
    ModelSaver.save_model(
        model=TinyCheckpointRoundtrip._as_model(components, Krea2WeightDefinition),
        bits=8,
        base_path=str(save_dir),
        weight_definition=Krea2WeightDefinition,
    )
    (save_dir / "transformer").mkdir()
    mx.save_safetensors(str(save_dir / "00_adapter.safetensors"), {"lora_A": mx.zeros((2, 2))})

    assert Krea2Initializer._transformer_stream_subdir(save_dir) == ""


def test_upstream_turbo_at_root_keeps_root_selection_over_transformer_dir(tmp_path):
    transformer = Krea2StreamSupport.transformer()
    Krea2StreamSupport.save_single_file(transformer, tmp_path, filename="turbo.safetensors")
    (tmp_path / "transformer").mkdir()

    assert Krea2Initializer._transformer_stream_subdir(tmp_path) == ""


def test_runtime_lora_and_fused_lora_stay_resident_while_base_weights_stream(tmp_path):
    transformer = Krea2StreamSupport.transformer()
    encoder = Krea2StreamSupport.text_encoder()
    Krea2StreamSupport.save_sharded(transformer, tmp_path)
    Krea2StreamSupport.save_sharded(encoder, tmp_path / "text_encoder")

    rng = np.random.default_rng(77)
    lora = LoRALinear.from_linear(transformer.blocks[0].attn.wq, r=2, scale=0.5)
    lora.lora_A = mx.array(rng.standard_normal(lora.lora_A.shape).astype(np.float32) * 0.1)
    lora.lora_B = mx.array(rng.standard_normal(lora.lora_B.shape).astype(np.float32) * 0.1)
    transformer.blocks[0].attn.wq = lora

    base = transformer.blocks[1].attn.wq
    loras = []
    for _ in range(2):
        layer = LoRALinear.from_linear(base, r=2, scale=0.25)
        layer.lora_A = mx.array(rng.standard_normal(layer.lora_A.shape).astype(np.float32) * 0.1)
        layer.lora_B = mx.array(rng.standard_normal(layer.lora_B.shape).astype(np.float32) * 0.1)
        loras.append(layer)
    transformer.blocks[1].attn.wq = FusedLoRALinear(base_linear=base, loras=loras)
    mx.eval(transformer.parameters())

    hidden, context, _ = Krea2StreamSupport.inputs()
    t = mx.array([1.0])
    expected = np.array(transformer(hidden, t, context))

    model = SimpleNamespace(transformer=transformer, text_encoder=encoder)
    Krea2Initializer._apply_ssd_stream(model, str(tmp_path))
    actual = np.array(transformer(hidden, t, context))
    np.testing.assert_array_equal(actual, expected)
    assert transformer.blocks[0].module.attn.wq.linear.weight.size == 1
    assert transformer.blocks[1].module.attn.wq.base_linear.weight.size == 1


def test_upstream_diffusers_transformer_is_refused_with_clear_error(tmp_path):
    transformer = Krea2StreamSupport.transformer()
    encoder = Krea2StreamSupport.text_encoder()
    Krea2StreamSupport.save_sharded(encoder, tmp_path / "text_encoder")
    folder = tmp_path / "transformer"
    folder.mkdir(parents=True)
    weights = {
        name.replace("blocks.", "transformer_blocks.").replace(".attn.wq.weight", ".attn.to_q.weight"): value
        for name, value in tree_flatten(transformer.parameters())
    }
    mx.save_safetensors(str(folder / "0.safetensors"), weights)
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, "0.safetensors")})
    )
    model = SimpleNamespace(transformer=transformer, text_encoder=encoder)
    with pytest.raises(ValueError, match="found no saved layer"):
        Krea2Initializer._apply_ssd_stream(model, str(tmp_path))


def test_upstream_hf_text_encoder_is_refused_with_clear_error(tmp_path):
    transformer = Krea2StreamSupport.transformer()
    encoder = Krea2StreamSupport.text_encoder()
    Krea2StreamSupport.save_single_file(transformer, tmp_path, filename="turbo.safetensors")
    Krea2StreamSupport.save_single_file(encoder, tmp_path / "text_encoder", key_prefix="model.language_model.")
    model = SimpleNamespace(transformer=transformer, text_encoder=encoder)
    with pytest.raises(ValueError, match="found no saved layer"):
        Krea2Initializer._apply_ssd_stream(model, str(tmp_path))


@pytest.mark.parametrize(
    ("kwargs", "flag"),
    [
        ({"quantize": 4}, "-q/--quantize"),
        ({"quantize": 8}, "-q/--quantize"),
        ({"lora_paths": ["a.safetensors"], "bake_lora": True}, "--bake-lora"),
        ({"model_config": ModelConfig.krea2(), "model_path": "krea/Krea-2-Turbo"}, "mflux layout"),
        ({"model_config": ModelConfig.krea2(), "model_path": "krea/Krea-2-Raw"}, "mflux layout"),
        ({"model_config": ModelConfig.krea2_raw(), "model_path": "krea/Krea-2-Raw"}, "mflux layout"),
        (
            {
                "model_config": ModelConfig(
                    model_name="krea/Krea-2-Raw",
                    base_model=ModelConfig.krea2().model_name,
                    controlnet_model=None,
                    custom_transformer_model=None,
                    num_train_steps=None,
                    max_sequence_length=1024,
                    supports_guidance=True,
                    requires_sigma_shift=True,
                    priority=15,
                    aliases=[],
                    mflux_repo_stem="krea-2-turbo",
                ),
                "model_path": None,
            },
            "mflux layout",
        ),
    ],
)
def test_ssd_stream_rejects_incompatible_options_before_any_weight_is_read(monkeypatch, kwargs, flag):
    monkeypatch.setattr(
        Krea2Initializer,
        "_load_weights",
        staticmethod(lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not load weights"))),
    )
    args = {
        "model_config": ModelConfig.krea2(),
        "model_path": "/nonexistent",
        "quantize": None,
        "lora_paths": None,
        "bake_lora": True,
    } | kwargs
    with pytest.raises(ValueError, match=flag):
        Krea2Initializer.init(SimpleNamespace(), ssd_stream=True, **args)


@pytest.mark.parametrize(
    ("model_config", "expected_repo"),
    [
        (ModelConfig.krea2(), "mflux-community/krea-2-turbo-mflux-bf16"),
        (ModelConfig.krea2_raw(), "mflux-community/krea-2-raw-mflux-bf16"),
    ],
)
def test_krea2_weights_root_resolves_python_bf16_repo(monkeypatch, model_config, expected_repo):
    monkeypatch.setattr(PrequantizedResolution, "_cli_request", None)
    monkeypatch.setattr(GeneratedImage, "weights_repo", None)
    patterns = Krea2WeightDefinition.get_download_patterns(model_config.model_name)
    assert (
        SSDStream.weights_root(
            model_config,
            None,
            None,
            has_loras=False,
            bake_lora=True,
            definition=Krea2WeightDefinition,
            ssd_stream=True,
            download_patterns=patterns,
        )
        == expected_repo
    )
    assert GeneratedImage.weights_repo == expected_repo


def test_krea2_weights_root_preserves_variant_download_patterns_when_not_streaming(monkeypatch):
    seen_patterns = []

    def fake_upstream_cached(repo_id, patterns):
        seen_patterns.append((repo_id, patterns))
        return False

    monkeypatch.setattr(PrequantizedResolution, "_cli_request", None)
    monkeypatch.setattr(PrequantizedResolution, "_upstream_cached", staticmethod(fake_upstream_cached))
    monkeypatch.setattr(PrequantizedResolution, "_repo_cached", staticmethod(lambda *_: False))
    raw = ModelConfig.krea2_raw()
    patterns = Krea2WeightDefinition.get_download_patterns(raw.model_name)
    assert (
        SSDStream.weights_root(
            raw,
            None,
            4,
            has_loras=False,
            bake_lora=True,
            definition=Krea2WeightDefinition,
            ssd_stream=False,
            download_patterns=patterns,
        )
        == "mflux-community/krea-2-raw-mflux-q4"
    )
    assert seen_patterns == [("krea/Krea-2-Raw", patterns)]


def test_save_model_refuses_a_streamed_model(tmp_path):
    model = Krea2.__new__(Krea2)
    model.ssd_stream = True
    model.bits = None
    model.model_config = ModelConfig.krea2()
    with pytest.raises(ValueError, match="cannot be saved"):
        model.save_model(str(tmp_path / "out"))
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("ssd_stream", [True, False])
def test_krea2_predict_is_compiled_unless_streaming(monkeypatch, ssd_stream):
    compiled = []
    monkeypatch.setattr(krea2_module.mx, "compile", lambda fn: compiled.append(fn) or fn)
    monkeypatch.setattr(krea2_module.AppleSiliconUtil, "is_m1_or_m2", staticmethod(lambda: False))
    Krea2._predict(SimpleNamespace(), mx.zeros((1,)), None, 1.0, compile_predict=not ssd_stream)
    assert bool(compiled) is (not ssd_stream)


class _Built(Exception):
    pass


@pytest.mark.parametrize(
    ("flags", "bake_lora"),
    [
        ([], False),
        (["--no-bake-lora"], False),
    ],
)
def test_krea2_cli_passes_ssd_stream_and_keeps_lora_runtime_by_default(tmp_path, monkeypatch, flags, bake_lora):
    from mflux.models.krea2.cli import krea2_generate as cli

    lora = tmp_path / "a.safetensors"
    lora.write_bytes(b"")

    def build(**kwargs):
        raise _Built(kwargs)

    monkeypatch.setattr(PrequantizedResolution, "_cli_request", None)
    monkeypatch.setattr(cli, "Krea2", build)
    monkeypatch.setattr(
        "sys.argv", ["mflux-generate-krea2", "--prompt", "p", "--ssd-stream", "--lora", str(lora), *flags]
    )
    with pytest.raises(_Built) as built:
        cli.main()
    assert built.value.args[0]["ssd_stream"] is True
    assert built.value.args[0]["bake_lora"] is bake_lora


def test_krea2_cli_refuses_ssd_stream_with_bake_lora(tmp_path, monkeypatch, capsys):
    from mflux.models.krea2.cli import krea2_generate as cli

    lora = tmp_path / "a.safetensors"
    lora.write_bytes(b"")
    monkeypatch.setattr(PrequantizedResolution, "_cli_request", None)
    monkeypatch.setattr(cli, "Krea2", lambda **_: (_ for _ in ()).throw(AssertionError("should not construct")))
    monkeypatch.setattr(
        "sys.argv",
        ["mflux-generate-krea2", "--prompt", "p", "--ssd-stream", "--lora", str(lora), "--bake-lora"],
    )
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 2
    assert "--bake-lora" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("extra_args", "expected_err"),
    [
        (["-q", "4"], "-q/--quantize"),
        (["-q", "none"], "-q none"),
        (["--model", "krea/Krea-2-Turbo"], "mflux layout"),
        (["--model", "krea/Krea-2-Raw"], "mflux layout"),
    ],
)
def test_krea2_cli_refuses_invalid_ssd_stream_options_with_exit_2(monkeypatch, capsys, extra_args, expected_err):
    from mflux.models.krea2.cli import krea2_generate as cli

    monkeypatch.setattr(PrequantizedResolution, "_cli_request", None)
    monkeypatch.setattr(cli, "Krea2", lambda **_: (_ for _ in ()).throw(AssertionError("should not construct")))
    monkeypatch.setattr("sys.argv", ["mflux-generate-krea2", "--prompt", "p", "--ssd-stream", *extra_args])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 2
    assert expected_err in capsys.readouterr().err


def test_krea2_command_validate_honors_args_bake_lora_without_reading_sys_argv(monkeypatch):
    from mflux.models.krea2.cli import krea2_generate as cli

    monkeypatch.setattr(PrequantizedResolution, "_cli_request", None)
    monkeypatch.setattr("sys.argv", ["unrelated-program"])
    args = Namespace(
        model="krea-2",
        model_path=None,
        quantize=None,
        ssd_stream=True,
        lora_paths=["a.safetensors"],
        lora_scales=None,
        bake_lora=True,
    )
    with pytest.raises(ValueError, match="--bake-lora"):
        cli.Krea2Command.validate(args)


def test_krea2_capabilities_report_ssd_stream_as_conditional():
    command = describe_command("mflux-generate-krea2", "mflux.models.krea2.cli.krea2_generate")
    options = {option["flag"]: option for option in command["options"]}
    assert options["--ssd-stream"]["status"] == "conditional"
    assert options["--ssd-stream"]["condition"]
    assert options["--ssd-stream"]["reason"]


def test_krea2_ssd_stream_metadata_replay_skips_prequantized_quantize(tmp_path, monkeypatch):
    from mflux.models.krea2.cli import krea2_generate as cli

    prior = tmp_path / "prior.metadata.json"
    prior.write_text(
        json.dumps(
            {
                "model": "krea/Krea-2-Turbo",
                "weights_repo": "mflux-community/krea-2-turbo-mflux-q4",
                "prompt": "a red fox",
                "seed": 42,
                "steps": 8,
                "quantize": 4,
            }
        )
    )
    monkeypatch.setattr(PrequantizedResolution, "_cli_request", None)
    monkeypatch.setattr(
        "sys.argv",
        ["mflux-generate-krea2", "--config-from-metadata", str(prior), "--ssd-stream"],
    )
    args = cli.build_parser().parse_args()
    assert args.model == args.model_path == "mflux-community/krea-2-turbo-mflux-q4"
    assert args.quantize is None
    assert args.ssd_stream is True
