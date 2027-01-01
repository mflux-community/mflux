import json
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from mflux.cli.capabilities import describe_command
from mflux.models.common.compute_precision import ComputePrecision
from mflux.models.common.config import ModelConfig
from mflux.models.common.lora.layer.fused_linear_lora_layer import FusedLoRALinear
from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear
from mflux.models.common.resolution.prequantized_resolution import PrequantizedResolution
from mflux.models.common.ssd_stream.ssd_stream import SSDStream
from mflux.models.common.ssd_stream.streamer import StreamedBlock
from mflux.models.common.weights.loading.weight_applier import WeightApplier
from mflux.models.common.weights.loading.weight_loader import WeightLoader
from mflux.models.common.weights.saving.model_saver import ModelSaver
from mflux.models.flux2.model.flux2_text_encoder.qwen3_text_encoder import Qwen3TextEncoder
from mflux.models.flux3.flux3_initializer import Flux3Initializer
from mflux.models.flux3.model.flux3_transformer.flux3_transformer import Flux3Transformer
from mflux.models.flux3.variants import Flux3Klein, Flux3KleinEdit
from mflux.models.flux3.weights.flux3_weight_definition import (
    Flux3KleinBaseWeightDefinition,
    Flux3KleinWeightDefinition,
)
from mflux.utils.generated_image import GeneratedImage
from tests.model_saving.tiny_checkpoint_helper import TinyCheckpointRoundtrip, TinyVAEStandIn

pytestmark = pytest.mark.fast


class Flux3StreamSupport:
    TRANSFORMER = dict(
        in_channels=4,
        cond_in_channels=4,
        num_layers=2,
        num_single_layers=3,
        attention_head_dim=8,
        num_attention_heads=2,
        joint_attention_dim=16,
        timestep_channels=8,
        mlp_ratio=1.0,
        axes_dims_rope=(2, 2, 2, 2),
        flow_map=True,
    )
    TEXT_ENCODER = dict(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=3,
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
            if "norm" in name:
                data += 1.0
            weights.append((name, mx.array(data)))
        module.load_weights(weights)
        mx.eval(module.parameters())
        return module

    @staticmethod
    def transformer(*, flow_map: bool = True) -> Flux3Transformer:
        return Flux3StreamSupport.randomized(
            Flux3Transformer(**(Flux3StreamSupport.TRANSFORMER | {"flow_map": flow_map})),
            301 if flow_map else 303,
        )

    @staticmethod
    def text_encoder() -> Qwen3TextEncoder:
        return Flux3StreamSupport.randomized(Qwen3TextEncoder(**Flux3StreamSupport.TEXT_ENCODER), 302)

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
    def save_single_file(module, folder, key_prefix: str = "") -> None:
        folder.mkdir(parents=True, exist_ok=True)
        weights = {f"{key_prefix}{name}": value for name, value in tree_flatten(module.parameters())}
        mx.save_safetensors(str(folder / "model.safetensors"), weights)

    @staticmethod
    def all_blocks(transformer: Flux3Transformer) -> list:
        return [
            *transformer.mode_blocks["image"],
            *transformer.mode_blocks["image_cond"],
            *transformer.txt_mode_blocks,
            *transformer.single_transformer_blocks,
        ]

    @staticmethod
    def installed(blocks) -> bool:
        return any(value.size > 1 for block in blocks for _, value in tree_flatten(block.module.parameters()))

    @staticmethod
    def inputs(with_cond: bool = False):
        rng = np.random.default_rng(31)
        hidden = mx.array(rng.standard_normal((1, 4, 4)).astype(np.float32))
        enc = mx.array(rng.standard_normal((1, 3, 16)).astype(np.float32))
        img_ids = mx.zeros((4, 4), dtype=mx.int32)
        txt_ids = mx.zeros((3, 4), dtype=mx.int32)
        cond = mx.array(rng.standard_normal((1, 2, 4)).astype(np.float32)) if with_cond else None
        cond_ids = mx.zeros((2, 4), dtype=mx.int32) if with_cond else None
        return hidden, img_ids, enc, txt_ids, cond, cond_ids


@pytest.mark.parametrize("with_cond", [False, True])
def test_streamed_transformer_matches_resident_for_two_steps(tmp_path, with_cond):
    transformer = Flux3StreamSupport.transformer(flow_map=True)
    text_encoder = Flux3StreamSupport.text_encoder()
    hidden, img_ids, enc, txt_ids, cond, cond_ids = Flux3StreamSupport.inputs(with_cond=with_cond)

    steps = [(mx.array([1.0]), mx.array([0.5])), (mx.array([0.5]), mx.array([0.0]))]
    expected = [
        np.array(
            transformer(
                hidden, img_ids, enc, txt_ids, t, target_timestep=t_next, cond_hidden_states=cond, cond_ids=cond_ids
            )
        )
        for t, t_next in steps
    ]

    Flux3StreamSupport.save_sharded(transformer, tmp_path / "transformer")
    Flux3StreamSupport.save_sharded(text_encoder, tmp_path / "text_encoder")
    model = SimpleNamespace(transformer=transformer, text_encoder=text_encoder)
    Flux3Initializer._apply_ssd_stream(model, str(tmp_path), Flux3KleinWeightDefinition)

    blocks = Flux3StreamSupport.all_blocks(transformer)
    assert all(isinstance(block, StreamedBlock) for block in blocks)
    assert not Flux3StreamSupport.installed(blocks)

    for step, (t, t_next) in enumerate(steps):
        actual = np.array(
            transformer(
                hidden, img_ids, enc, txt_ids, t, target_timestep=t_next, cond_hidden_states=cond, cond_ids=cond_ids
            )
        )
        np.testing.assert_array_equal(actual, expected[step])
        assert not Flux3StreamSupport.installed(blocks)
        # Every stage finishes with no stale prefetched blocks sitting in memory.
        assert all(block.streamer.pending == {} for block in blocks)


@pytest.mark.parametrize("with_cond", [False, True])
def test_streamed_base_transformer_matches_resident_across_cfg_passes(tmp_path, with_cond):
    transformer = Flux3StreamSupport.transformer(flow_map=False)
    text_encoder = Flux3StreamSupport.text_encoder()
    hidden, img_ids, enc, txt_ids, cond, cond_ids = Flux3StreamSupport.inputs(with_cond=with_cond)
    uncond = enc * 0.5

    expected = [
        np.array(transformer(hidden, img_ids, tokens, txt_ids, t, cond_hidden_states=cond, cond_ids=cond_ids))
        for t in (mx.array([1.0]), mx.array([0.5]))
        for tokens in (enc, uncond)
    ]

    Flux3StreamSupport.save_sharded(transformer, tmp_path / "transformer")
    Flux3StreamSupport.save_sharded(text_encoder, tmp_path / "text_encoder")
    model = SimpleNamespace(transformer=transformer, text_encoder=text_encoder)
    Flux3Initializer._apply_ssd_stream(model, str(tmp_path), Flux3KleinBaseWeightDefinition)

    blocks = Flux3StreamSupport.all_blocks(transformer)
    assert all(isinstance(block, StreamedBlock) for block in blocks)
    assert not Flux3StreamSupport.installed(blocks)

    idx = 0
    for t in (mx.array([1.0]), mx.array([0.5])):
        for tokens in (enc, uncond):
            actual = np.array(
                transformer(hidden, img_ids, tokens, txt_ids, t, cond_hidden_states=cond, cond_ids=cond_ids)
            )
            np.testing.assert_array_equal(actual, expected[idx])
            assert not Flux3StreamSupport.installed(blocks)
            assert all(block.streamer.pending == {} for block in blocks)
            idx += 1


def test_streamed_text_encoder_matches_resident(tmp_path):
    transformer = Flux3StreamSupport.transformer()
    encoder = Flux3StreamSupport.text_encoder()
    ids = mx.array([[1, 5, 7, 2, 9]])
    expected_h, _ = encoder(ids, output_hidden_states=True)
    expected = np.array(expected_h.astype(mx.float32))

    Flux3StreamSupport.save_sharded(transformer, tmp_path / "transformer")
    Flux3StreamSupport.save_sharded(encoder, tmp_path / "text_encoder")

    model = SimpleNamespace(transformer=transformer, text_encoder=encoder)
    Flux3Initializer._apply_ssd_stream(model, str(tmp_path), Flux3KleinWeightDefinition)

    assert all(isinstance(layer, StreamedBlock) for layer in encoder.layers)
    assert not Flux3StreamSupport.installed(encoder.layers)
    for _ in range(2):
        actual_h, _ = encoder(ids, output_hidden_states=True)
        np.testing.assert_array_equal(np.array(actual_h.astype(mx.float32)), expected)
        assert not Flux3StreamSupport.installed(encoder.layers)
        assert all(layer.streamer.pending == {} for layer in encoder.layers)


def test_streamed_quantized_mflux_save_checkpoint_matches_resident(tmp_path):
    # End-to-end check against real ModelSaver -> WeightLoader -> WeightApplier quantized layout.
    transformer = Flux3StreamSupport.randomized(
        Flux3Transformer(
            in_channels=64,
            cond_in_channels=64,
            num_layers=2,
            num_single_layers=2,
            attention_head_dim=32,
            num_attention_heads=2,
            joint_attention_dim=64,
            axes_dims_rope=(8, 8, 8, 8),
            flow_map=True,
        ),
        310,
    )
    text_encoder = Flux3StreamSupport.randomized(
        Qwen3TextEncoder(
            vocab_size=64,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=32,
            intermediate_size=64,
        ),
        311,
    )
    components = {"vae": TinyVAEStandIn(), "transformer": transformer, "text_encoder": text_encoder}
    TinyCheckpointRoundtrip._quantize(components, Flux3KleinWeightDefinition, 8)
    save_dir = tmp_path / "flux3-q8"
    ModelSaver.save_model(
        model=TinyCheckpointRoundtrip._as_model(components, Flux3KleinWeightDefinition),
        bits=8,
        base_path=str(save_dir),
        weight_definition=Flux3KleinWeightDefinition,
    )

    reloaded_transformer = Flux3Transformer(
        in_channels=64,
        cond_in_channels=64,
        num_layers=2,
        num_single_layers=2,
        attention_head_dim=32,
        num_attention_heads=2,
        joint_attention_dim=64,
        axes_dims_rope=(8, 8, 8, 8),
        flow_map=True,
    )
    reloaded_encoder = Qwen3TextEncoder(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        intermediate_size=64,
    )
    weights = WeightLoader.load(weight_definition=Flux3KleinWeightDefinition, model_path=str(save_dir))
    WeightApplier.apply_and_quantize(
        weights=weights,
        quantize_arg=None,
        weight_definition=Flux3KleinWeightDefinition,
        models={"vae": TinyVAEStandIn(), "transformer": reloaded_transformer, "text_encoder": reloaded_encoder},
    )

    rng = np.random.default_rng(42)
    hidden = mx.array(rng.standard_normal((1, 4, 64)).astype(np.float32))
    enc = mx.array(rng.standard_normal((1, 3, 64)).astype(np.float32))
    img_ids = mx.zeros((4, 4), dtype=mx.int32)
    txt_ids = mx.zeros((3, 4), dtype=mx.int32)
    t, t_next = mx.array([1.0]), mx.array([0.5])
    expected = np.array(reloaded_transformer(hidden, img_ids, enc, txt_ids, t, target_timestep=t_next))

    model = SimpleNamespace(transformer=reloaded_transformer, text_encoder=reloaded_encoder)
    Flux3Initializer._apply_ssd_stream(model, str(save_dir), Flux3KleinWeightDefinition)
    actual = np.array(reloaded_transformer(hidden, img_ids, enc, txt_ids, t, target_timestep=t_next))
    np.testing.assert_array_equal(actual, expected)
    assert not Flux3StreamSupport.installed(Flux3StreamSupport.all_blocks(reloaded_transformer))


def test_runtime_lora_and_fused_lora_stay_resident_while_base_weights_stream(tmp_path):
    transformer = Flux3StreamSupport.transformer()
    encoder = Flux3StreamSupport.text_encoder()
    Flux3StreamSupport.save_sharded(transformer, tmp_path / "transformer")
    Flux3StreamSupport.save_sharded(encoder, tmp_path / "text_encoder")

    rng = np.random.default_rng(77)
    for block in transformer.mode_blocks["image"]:
        lora = LoRALinear.from_linear(block.attn.to_q, r=2, scale=0.5)
        lora.lora_A = mx.array(rng.standard_normal(lora.lora_A.shape).astype(np.float32) * 0.1)
        lora.lora_B = mx.array(rng.standard_normal(lora.lora_B.shape).astype(np.float32) * 0.1)
        block.attn.to_q = lora
    for block in transformer.single_transformer_blocks:
        base = block.attn.to_q
        loras = []
        for _ in range(2):
            layer = LoRALinear.from_linear(base, r=2, scale=0.25)
            layer.lora_A = mx.array(rng.standard_normal(layer.lora_A.shape).astype(np.float32) * 0.1)
            layer.lora_B = mx.array(rng.standard_normal(layer.lora_B.shape).astype(np.float32) * 0.1)
            loras.append(layer)
        block.attn.to_q = FusedLoRALinear(base_linear=base, loras=loras)
    mx.eval(transformer.parameters())

    hidden, img_ids, enc, txt_ids, _, _ = Flux3StreamSupport.inputs(with_cond=False)
    expected = np.array(transformer(hidden, img_ids, enc, txt_ids, mx.array([1.0]), target_timestep=mx.array([0.5])))

    model = SimpleNamespace(transformer=transformer, text_encoder=encoder)
    Flux3Initializer._apply_ssd_stream(model, str(tmp_path), Flux3KleinWeightDefinition)
    actual = np.array(transformer(hidden, img_ids, enc, txt_ids, mx.array([1.0]), target_timestep=mx.array([0.5])))
    np.testing.assert_array_equal(actual, expected)
    for block in transformer.mode_blocks["image"]:
        assert block.module.attn.to_q.linear.weight.size == 1
    for block in transformer.single_transformer_blocks:
        assert block.module.attn.to_q.base_linear.weight.size == 1


def test_upstream_diffusers_transformer_is_refused_with_clear_error(tmp_path):
    transformer = Flux3StreamSupport.transformer()
    encoder = Flux3StreamSupport.text_encoder()
    Flux3StreamSupport.save_sharded(encoder, tmp_path / "text_encoder")
    folder = tmp_path / "transformer"
    folder.mkdir(parents=True)
    weights = {
        name.replace(".attn.to_out.weight", ".attn.to_out.0.weight"): value
        for name, value in tree_flatten(transformer.parameters())
    }
    mx.save_safetensors(str(folder / "0.safetensors"), weights)
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, "0.safetensors")})
    )
    model = SimpleNamespace(transformer=transformer, text_encoder=encoder)
    with pytest.raises(ValueError, match="mflux layout"):
        Flux3Initializer._apply_ssd_stream(model, str(tmp_path), Flux3KleinWeightDefinition)


def test_upstream_hf_text_encoder_is_refused_with_clear_error(tmp_path):
    transformer = Flux3StreamSupport.transformer()
    encoder = Flux3StreamSupport.text_encoder()
    Flux3StreamSupport.save_sharded(transformer, tmp_path / "transformer")
    Flux3StreamSupport.save_single_file(encoder, tmp_path / "text_encoder", key_prefix="model.language_model.")
    model = SimpleNamespace(transformer=transformer, text_encoder=encoder)
    with pytest.raises(ValueError, match="found no saved layer"):
        Flux3Initializer._apply_ssd_stream(model, str(tmp_path), Flux3KleinWeightDefinition)


def test_streamed_weights_take_compute_precision_of_layer(tmp_path):
    transformer = Flux3StreamSupport.transformer()
    encoder = Flux3StreamSupport.text_encoder()
    Flux3StreamSupport.save_sharded(transformer, tmp_path / "transformer")
    Flux3StreamSupport.save_sharded(encoder, tmp_path / "text_encoder")

    transformer.apply_compute_precision(ComputePrecision(mx.float16))
    mx.eval(transformer.parameters())
    hidden, img_ids, enc, txt_ids, _, _ = Flux3StreamSupport.inputs(with_cond=False)
    expected = np.array(transformer(hidden, img_ids, enc, txt_ids, mx.array([1.0]), target_timestep=mx.array([0.5])))

    model = SimpleNamespace(transformer=transformer, text_encoder=encoder)
    Flux3Initializer._apply_ssd_stream(model, str(tmp_path), Flux3KleinWeightDefinition)
    actual = np.array(transformer(hidden, img_ids, enc, txt_ids, mx.array([1.0]), target_timestep=mx.array([0.5])))
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    ("kwargs", "flag"),
    [
        ({"quantize": 4}, "-q/--quantize"),
        ({"quantize": 8}, "-q/--quantize"),
        ({"lora_paths": ["a.safetensors"], "bake_lora": True}, "--bake-lora"),
        (
            {"model_config": ModelConfig.flux3_image_klein(), "model_path": "black-forest-labs/flux-3-image-klein"},
            "mflux layout",
        ),
        (
            {
                "model_config": ModelConfig.flux3_image_klein_base(),
                "model_path": "black-forest-labs/flux-3-image-klein-base",
            },
            "mflux layout",
        ),
    ],
)
def test_ssd_stream_rejects_incompatible_options_before_any_weight_is_read(kwargs, flag):
    args = {
        "model_config": ModelConfig.flux3_image_klein(),
        "model_path": "/nonexistent",
        "quantize": None,
        "lora_paths": None,
        "bake_lora": True,
    } | kwargs
    with pytest.raises(ValueError, match=flag):
        Flux3Initializer.init(SimpleNamespace(), ssd_stream=True, **args)


@pytest.mark.parametrize(
    ("model_config", "expected_repo"),
    [
        (ModelConfig.flux3_image_klein(), "mflux-community/flux-3-image-klein-mflux-bf16"),
        (ModelConfig.flux3_image_klein_base(), "mflux-community/flux-3-image-klein-base-mflux-bf16"),
    ],
)
def test_flux3_weights_root_resolves_python_bf16_repo(monkeypatch, model_config, expected_repo):
    monkeypatch.setattr(PrequantizedResolution, "_cli_request", None)
    monkeypatch.setattr(GeneratedImage, "weights_repo", None)
    definition = Flux3Initializer.weight_definition(model_config)
    assert (
        SSDStream.weights_root(
            model_config,
            None,
            None,
            has_loras=False,
            bake_lora=True,
            definition=definition,
            ssd_stream=True,
        )
        == expected_repo
    )
    assert GeneratedImage.weights_repo == expected_repo


@pytest.mark.parametrize("cls", [Flux3Klein, Flux3KleinEdit])
def test_save_model_refuses_a_streamed_model(tmp_path, cls):
    model = cls.__new__(cls)
    model.ssd_stream = True
    model.bits = None
    model.model_config = ModelConfig.flux3_image_klein()
    with pytest.raises(ValueError, match="cannot be saved"):
        model.save_model(str(tmp_path / "out"))
    assert not (tmp_path / "out").exists()


class _Built(Exception):
    pass


@pytest.mark.parametrize(
    ("flags", "bake_lora"),
    [
        ([], False),
        (["--no-bake-lora"], False),
    ],
)
def test_flux3_cli_passes_ssd_stream_and_keeps_lora_runtime_by_default(tmp_path, monkeypatch, flags, bake_lora):
    from mflux.models.flux3.cli import flux3_generate as cli

    lora = tmp_path / "a.safetensors"
    lora.write_bytes(b"")

    def build(**kwargs):
        raise _Built(kwargs)

    monkeypatch.setattr(PrequantizedResolution, "_cli_request", None)
    monkeypatch.setattr(cli, "Flux3Klein", build)
    monkeypatch.setattr(
        "sys.argv", ["mflux-generate-flux3", "--prompt", "p", "--ssd-stream", "--lora", str(lora), *flags]
    )
    with pytest.raises(_Built) as built:
        cli.main()
    assert built.value.args[0]["ssd_stream"] is True
    assert built.value.args[0]["bake_lora"] is bake_lora


def test_flux3_cli_refuses_ssd_stream_with_bake_lora(tmp_path, monkeypatch, capsys):
    from mflux.models.flux3.cli import flux3_generate as cli

    lora = tmp_path / "a.safetensors"
    lora.write_bytes(b"")
    monkeypatch.setattr(PrequantizedResolution, "_cli_request", None)
    monkeypatch.setattr(
        "sys.argv",
        ["mflux-generate-flux3", "--prompt", "p", "--ssd-stream", "--lora", str(lora), "--bake-lora"],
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
        (["--model", "black-forest-labs/flux-3-image-klein"], "mflux layout"),
        (["--model", "black-forest-labs/flux-3-image-klein-base"], "mflux layout"),
    ],
)
def test_flux3_cli_refuses_invalid_ssd_stream_options_with_exit_2(monkeypatch, capsys, extra_args, expected_err):
    from mflux.models.flux3.cli import flux3_generate as cli

    monkeypatch.setattr(PrequantizedResolution, "_cli_request", None)
    monkeypatch.setattr(cli, "Flux3Klein", lambda **_: (_ for _ in ()).throw(AssertionError("should not construct")))
    monkeypatch.setattr("sys.argv", ["mflux-generate-flux3", "--prompt", "p", "--ssd-stream", *extra_args])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 2
    assert expected_err in capsys.readouterr().err


def test_flux3_edit_cli_passes_ssd_stream(tmp_path, monkeypatch):
    import PIL.Image

    from mflux.models.flux3.cli import flux3_edit_generate as cli

    ref = tmp_path / "ref.png"
    PIL.Image.new("RGB", (64, 64)).save(ref)

    def build(**kwargs):
        raise _Built(kwargs)

    monkeypatch.setattr(PrequantizedResolution, "_cli_request", None)
    monkeypatch.setattr(cli, "Flux3KleinEdit", build)
    monkeypatch.setattr(
        "sys.argv", ["mflux-generate-flux3-edit", "--prompt", "p", "--image-paths", str(ref), "--ssd-stream"]
    )
    with pytest.raises(_Built) as built:
        cli.main()
    assert built.value.args[0]["ssd_stream"] is True


@pytest.mark.parametrize(
    ("extra_args", "expected_err"),
    [
        (["-q", "8"], "-q/--quantize"),
        (["-q", "none"], "-q none"),
        (["--model", "black-forest-labs/flux-3-image-klein"], "mflux layout"),
        (["--model", "black-forest-labs/flux-3-image-klein-base"], "mflux layout"),
    ],
)
def test_flux3_edit_cli_refuses_invalid_ssd_stream_options_with_exit_2(
    tmp_path, monkeypatch, capsys, extra_args, expected_err
):
    import PIL.Image

    from mflux.models.flux3.cli import flux3_edit_generate as cli

    ref = tmp_path / "ref.png"
    PIL.Image.new("RGB", (64, 64)).save(ref)
    monkeypatch.setattr(PrequantizedResolution, "_cli_request", None)
    monkeypatch.setattr(
        cli, "Flux3KleinEdit", lambda **_: (_ for _ in ()).throw(AssertionError("should not construct"))
    )
    monkeypatch.setattr(
        "sys.argv",
        ["mflux-generate-flux3-edit", "--prompt", "p", "--image-paths", str(ref), "--ssd-stream", *extra_args],
    )
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 2
    assert expected_err in capsys.readouterr().err


@pytest.mark.parametrize(
    ("name", "module_name"),
    [
        ("mflux-generate-flux3", "mflux.models.flux3.cli.flux3_generate"),
        ("mflux-generate-flux3-edit", "mflux.models.flux3.cli.flux3_edit_generate"),
    ],
)
def test_flux3_capabilities_report_ssd_stream_as_conditional(name, module_name):
    command = describe_command(name, module_name)
    options = {option["flag"]: option for option in command["options"]}
    assert options["--ssd-stream"]["status"] == "conditional"
    assert options["--ssd-stream"]["condition"]
    assert options["--ssd-stream"]["reason"]


def test_flux3_ssd_stream_metadata_replay_skips_prequantized_quantize(tmp_path, monkeypatch):
    from mflux.models.flux3.cli import flux3_generate as cli

    prior = tmp_path / "prior.metadata.json"
    prior.write_text(
        json.dumps(
            {
                "model": "black-forest-labs/flux-3-image-klein",
                "weights_repo": "mflux-community/flux-3-image-klein-mflux-q4",
                "prompt": "a red fox",
                "seed": 7,
                "steps": 16,
                "quantize": 4,
            }
        )
    )
    monkeypatch.setattr(PrequantizedResolution, "_cli_request", None)
    monkeypatch.setattr(
        "sys.argv",
        ["mflux-generate-flux3", "--config-from-metadata", str(prior), "--ssd-stream"],
    )
    args = cli.build_parser().parse_args()
    assert args.model == args.model_path == "mflux-community/flux-3-image-klein-mflux-q4"
    assert args.quantize is None
    assert args.ssd_stream is True
