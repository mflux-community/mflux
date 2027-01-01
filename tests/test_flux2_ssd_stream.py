import json
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from mflux.models.common.compute_precision import ComputePrecision
from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear
from mflux.models.common.ssd_stream.streamer import StreamedBlock
from mflux.models.flux2.flux2_initializer import Flux2Initializer
from mflux.models.flux2.model.flux2_text_encoder.qwen3_text_encoder import Qwen3TextEncoder
from mflux.models.flux2.model.flux2_transformer.flux2_kv_cache import Flux2KVCache
from mflux.models.flux2.model.flux2_transformer.transformer import Flux2Transformer
from mflux.models.flux2.variants.edit import flux2_klein_edit as flux2_edit_module
from mflux.models.flux2.variants.edit.flux2_klein_edit import Flux2KleinEdit
from mflux.models.flux2.variants.txt2img import flux2_klein as flux2_module
from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein
from mflux.models.flux2.weights.flux2_weight_definition import (
    Flux2KleinNoTextEncoderWeightDefinition,
    Flux2KleinWeightDefinition,
)

pytestmark = pytest.mark.fast


class Flux2StreamSupport:
    TRANSFORMER = dict(
        in_channels=4,
        out_channels=4,
        num_layers=2,
        num_single_layers=3,
        attention_head_dim=8,
        num_attention_heads=2,
        joint_attention_dim=16,
        timestep_guidance_channels=8,
        mlp_ratio=1.0,
        axes_dims_rope=(2, 2, 2, 2),
        guidance_embeds=False,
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
    def transformer() -> Flux2Transformer:
        return Flux2StreamSupport.randomized(Flux2Transformer(**Flux2StreamSupport.TRANSFORMER), 201)

    @staticmethod
    def text_encoder() -> Qwen3TextEncoder:
        return Flux2StreamSupport.randomized(Qwen3TextEncoder(**Flux2StreamSupport.TEXT_ENCODER), 202)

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
    def installed(blocks) -> bool:
        return any(value.size > 1 for block in blocks for _, value in tree_flatten(block.module.parameters()))

    @staticmethod
    def inputs(seed: int = 11, num_img: int = 4, num_txt: int = 3):
        rng = np.random.default_rng(seed)
        hidden = mx.array(rng.standard_normal((1, num_img, 4)).astype(np.float32))
        enc = mx.array(rng.standard_normal((1, num_txt, 16)).astype(np.float32))
        img_ids = mx.zeros((num_img, 4), dtype=mx.int32)
        txt_ids = mx.zeros((num_txt, 4), dtype=mx.int32)
        return hidden, enc, img_ids, txt_ids


def test_streamed_transformer_matches_resident_for_two_steps(tmp_path):
    transformer = Flux2StreamSupport.transformer()
    hidden, enc, img_ids, txt_ids = Flux2StreamSupport.inputs()
    expected = [np.array(transformer(hidden, enc, t, img_ids, txt_ids)) for t in (0.8, 0.4)]

    Flux2StreamSupport.save_sharded(transformer, tmp_path / "transformer")
    model = SimpleNamespace(small_text_encoder=True, transformer=transformer)
    Flux2Initializer._apply_ssd_stream(model, str(tmp_path), Flux2KleinNoTextEncoderWeightDefinition)

    all_blocks = [*transformer.transformer_blocks, *transformer.single_transformer_blocks]
    assert all(isinstance(block, StreamedBlock) for block in all_blocks)
    assert not Flux2StreamSupport.installed(all_blocks)

    for step, t in enumerate((0.8, 0.4)):
        actual = np.array(transformer(hidden, enc, t, img_ids, txt_ids))
        np.testing.assert_array_equal(actual, expected[step])
        assert not Flux2StreamSupport.installed(all_blocks)


def test_streamed_transformer_matches_resident_with_kv_cache(tmp_path):
    transformer = Flux2StreamSupport.transformer()
    hidden, enc, img_ids, txt_ids = Flux2StreamSupport.inputs(num_img=6, num_txt=3)
    target = hidden[:, :4, :]
    target_ids = img_ids[:4, :]

    def run_two_steps():
        cache = Flux2KVCache(num_double_layers=2, num_single_layers=3)
        cache.configure(mode="extract", num_ref_tokens=2)
        out0 = transformer(hidden, enc, 0.8, img_ids, txt_ids, kv_cache=cache)
        mx.eval(out0, *cache.arrays())
        cache.configure(mode="cached", num_ref_tokens=2)
        out1 = transformer(target, enc, 0.4, target_ids, txt_ids, kv_cache=cache)
        mx.eval(out1)
        return [np.array(out0), np.array(out1)]

    expected = run_two_steps()

    Flux2StreamSupport.save_sharded(transformer, tmp_path / "transformer")
    model = SimpleNamespace(small_text_encoder=True, transformer=transformer)
    Flux2Initializer._apply_ssd_stream(model, str(tmp_path), Flux2KleinNoTextEncoderWeightDefinition)

    actual = run_two_steps()
    for step in (0, 1):
        np.testing.assert_array_equal(actual[step], expected[step])
    all_blocks = [*transformer.transformer_blocks, *transformer.single_transformer_blocks]
    assert not Flux2StreamSupport.installed(all_blocks)


def test_streamed_text_encoder_matches_resident(tmp_path):
    encoder = Flux2StreamSupport.text_encoder()
    ids = mx.array([[1, 5, 7, 2, 9]])
    expected_h, expected_list = encoder(ids, output_hidden_states=True)
    expected = np.array(expected_h.astype(mx.float32))
    expected_mid = np.array(expected_list[2].astype(mx.float32))

    Flux2StreamSupport.save_sharded(encoder, tmp_path / "text_encoder")

    transformer = Flux2StreamSupport.transformer()
    Flux2StreamSupport.save_sharded(transformer, tmp_path / "transformer")
    model = SimpleNamespace(small_text_encoder=False, text_encoder=encoder, transformer=transformer)
    Flux2Initializer._apply_ssd_stream(model, str(tmp_path), Flux2KleinWeightDefinition)

    assert all(isinstance(layer, StreamedBlock) for layer in encoder.layers)
    assert not Flux2StreamSupport.installed(encoder.layers)
    for _ in range(2):
        actual_h, actual_list = encoder(ids, output_hidden_states=True)
        np.testing.assert_array_equal(np.array(actual_h.astype(mx.float32)), expected)
        np.testing.assert_array_equal(np.array(actual_list[2].astype(mx.float32)), expected_mid)
        assert not Flux2StreamSupport.installed(encoder.layers)


def test_upstream_diffusers_transformer_is_refused_with_clear_error(tmp_path):
    transformer = Flux2StreamSupport.transformer()
    folder = tmp_path / "transformer"
    folder.mkdir(parents=True)
    # Upstream diffusers names the output projection attn.to_out.0.weight instead of attn.to_out.weight.
    weights = {
        name.replace(".attn.to_out.weight", ".attn.to_out.0.weight"): value
        for name, value in tree_flatten(transformer.parameters())
    }
    mx.save_safetensors(str(folder / "0.safetensors"), weights)
    (folder / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, "0.safetensors")})
    )
    model = SimpleNamespace(small_text_encoder=True, transformer=transformer)
    with pytest.raises(ValueError, match="mflux layout"):
        Flux2Initializer._apply_ssd_stream(model, str(tmp_path), Flux2KleinNoTextEncoderWeightDefinition)


def test_upstream_hf_text_encoder_is_refused_with_clear_error(tmp_path):
    encoder = Flux2StreamSupport.text_encoder()
    transformer = Flux2StreamSupport.transformer()
    Flux2StreamSupport.save_single_file(encoder, tmp_path / "text_encoder", key_prefix="model.")
    Flux2StreamSupport.save_sharded(transformer, tmp_path / "transformer")
    model = SimpleNamespace(small_text_encoder=False, text_encoder=encoder, transformer=transformer)
    with pytest.raises(ValueError, match="found no saved layer"):
        Flux2Initializer._apply_ssd_stream(model, str(tmp_path), Flux2KleinWeightDefinition)


@pytest.mark.parametrize(
    ("block", "weight"),
    [
        ("transformer_blocks.0.", "attn.to_q.weight"),
        ("transformer_blocks.1.", "attn.to_q.weight"),
        ("single_transformer_blocks.2.", "attn.to_out.weight"),
    ],
)
def test_weight_missing_from_any_block_is_refused(tmp_path, block, weight):
    transformer = Flux2StreamSupport.transformer()
    Flux2StreamSupport.save_sharded(transformer, tmp_path / "transformer")
    index = tmp_path / "transformer" / "model.safetensors.index.json"
    weight_map = json.loads(index.read_text())["weight_map"]
    del weight_map[f"{block}{weight}"]
    index.write_text(json.dumps({"weight_map": weight_map}))

    model = SimpleNamespace(small_text_encoder=True, transformer=transformer)
    with pytest.raises(ValueError, match="missing model keys") as error:
        Flux2Initializer._apply_ssd_stream(model, str(tmp_path), Flux2KleinNoTextEncoderWeightDefinition)
    assert repr(block) in str(error.value)
    assert repr(weight) in str(error.value)


def test_small_text_encoder_is_not_streamed(tmp_path):
    transformer = Flux2StreamSupport.transformer()
    Flux2StreamSupport.save_sharded(transformer, tmp_path / "transformer")
    small = SimpleNamespace(layers=["untouched"])
    model = SimpleNamespace(small_text_encoder=True, text_encoder=small, transformer=transformer)
    Flux2Initializer._apply_ssd_stream(model, str(tmp_path), Flux2KleinNoTextEncoderWeightDefinition)
    assert small.layers == ["untouched"]


def test_streamed_weights_take_compute_precision_of_layer(tmp_path):
    transformer = Flux2StreamSupport.transformer()
    Flux2StreamSupport.save_sharded(transformer, tmp_path / "transformer")
    transformer.apply_compute_precision(ComputePrecision(mx.float16))
    mx.eval(transformer.parameters())

    hidden, enc, img_ids, txt_ids = Flux2StreamSupport.inputs()
    expected = np.array(transformer(hidden, enc, 0.5, img_ids, txt_ids))

    model = SimpleNamespace(small_text_encoder=True, transformer=transformer)
    Flux2Initializer._apply_ssd_stream(model, str(tmp_path), Flux2KleinNoTextEncoderWeightDefinition)
    actual = np.array(transformer(hidden, enc, 0.5, img_ids, txt_ids))
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("lora_blocks", [(0, 1), (0,), (1,)])
def test_runtime_lora_stays_resident_while_base_weights_stream(tmp_path, lora_blocks):
    transformer = Flux2StreamSupport.transformer()
    Flux2StreamSupport.save_sharded(transformer, tmp_path / "transformer")

    rng = np.random.default_rng(77)
    for index in lora_blocks:
        block = transformer.transformer_blocks[index]
        lora = LoRALinear.from_linear(block.attn.to_q, r=2, scale=0.5)
        lora.lora_A = mx.array(rng.standard_normal(lora.lora_A.shape).astype(np.float32) * 0.1)
        lora.lora_B = mx.array(rng.standard_normal(lora.lora_B.shape).astype(np.float32) * 0.1)
        block.attn.to_q = lora
    mx.eval(transformer.parameters())

    hidden, enc, img_ids, txt_ids = Flux2StreamSupport.inputs()
    expected = np.array(transformer(hidden, enc, 0.5, img_ids, txt_ids))

    model = SimpleNamespace(small_text_encoder=True, transformer=transformer)
    Flux2Initializer._apply_ssd_stream(model, str(tmp_path), Flux2KleinNoTextEncoderWeightDefinition)
    actual = np.array(transformer(hidden, enc, 0.5, img_ids, txt_ids))
    np.testing.assert_array_equal(actual, expected)
    for index in lora_blocks:
        assert transformer.transformer_blocks[index].module.attn.to_q.linear.weight.size == 1


@pytest.mark.parametrize(
    ("kwargs", "flag"),
    [
        ({"quantize": 4}, "-q/--quantize"),
        ({"quantize": 8}, "-q/--quantize"),
        ({"lora_paths": ["a.safetensors"], "bake_lora": True}, "--bake-lora"),
    ],
)
def test_ssd_stream_rejects_incompatible_options_before_any_weight_is_read(kwargs, flag):
    args = {"quantize": None, "lora_paths": None, "bake_lora": True} | kwargs
    with pytest.raises(ValueError, match=flag):
        Flux2Initializer.init(SimpleNamespace(), model_config=None, model_path="/nonexistent", ssd_stream=True, **args)


def test_save_model_refuses_a_streamed_model(tmp_path):
    model = Flux2Klein.__new__(Flux2Klein)
    model.small_text_encoder = False
    model.small_decoder = False
    model.ssd_stream = True
    model.bits = None
    with pytest.raises(ValueError, match="cannot be saved"):
        model.save_model(str(tmp_path / "out"))
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("ssd_stream", [True, False])
def test_flux2_predict_is_compiled_unless_streaming(monkeypatch, ssd_stream):
    compiled = []
    monkeypatch.setattr(flux2_module.mx, "compile", lambda fn: compiled.append(fn) or fn)
    monkeypatch.setattr(flux2_module.AppleSiliconUtil, "is_m1_or_m2", staticmethod(lambda: False))
    Flux2Klein._predict(SimpleNamespace(), compile_predict=not ssd_stream)
    assert bool(compiled) is (not ssd_stream)


@pytest.mark.parametrize("ssd_stream", [True, False])
def test_flux2_edit_predict_is_compiled_unless_streaming(monkeypatch, ssd_stream):
    compiled = []
    monkeypatch.setattr(flux2_edit_module.mx, "compile", lambda fn: compiled.append(fn) or fn)
    monkeypatch.setattr(flux2_edit_module.AppleSiliconUtil, "is_m1_or_m2", staticmethod(lambda: False))
    model = SimpleNamespace(model_config=SimpleNamespace(supports_kv_cache=False))
    Flux2KleinEdit._predict(model, SimpleNamespace(), compile_predict=not ssd_stream)
    assert bool(compiled) is (not ssd_stream)


@pytest.mark.parametrize(
    ("flags", "bake_lora"),
    [
        ([], False),
        (["--bake-lora"], True),
        (["--no-bake-lora"], False),
    ],
)
def test_flux2_cli_keeps_lora_as_runtime_layer_with_ssd_stream(tmp_path, monkeypatch, flags, bake_lora):
    from mflux.models.flux2.cli import flux2_generate as cli

    lora = tmp_path / "a.safetensors"
    lora.write_bytes(b"")
    argv = ["mflux-generate-flux2", "--prompt", "p", "--ssd-stream", "--lora", str(lora), *flags]
    monkeypatch.setattr("sys.argv", argv)
    args = cli.build_parser().parse_args()
    assert args.ssd_stream is True
    from mflux.cli.parser.parsers import lora_init_kwargs_from_args

    assert lora_init_kwargs_from_args(args)["bake_lora"] is bake_lora


def test_flux2_cli_refuses_ssd_stream_with_quantize(monkeypatch, capsys):
    from mflux.models.flux2.cli import flux2_generate as cli

    monkeypatch.setattr("sys.argv", ["mflux-generate-flux2", "--prompt", "p", "--ssd-stream", "-q", "4"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 2
    assert "-q/--quantize" in capsys.readouterr().err


def test_flux2_cli_refuses_ssd_stream_with_quantize_none(monkeypatch, capsys):
    from mflux.models.common.resolution.prequantized_resolution import PrequantizedResolution
    from mflux.models.flux2.cli import flux2_generate as cli

    monkeypatch.setattr(PrequantizedResolution, "_cli_request", None)
    monkeypatch.setattr("sys.argv", ["mflux-generate-flux2", "--prompt", "p", "--ssd-stream", "-q", "none"])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 2
    assert "-q none" in capsys.readouterr().err


def test_flux2_command_validate_honors_args_bake_lora_without_reading_sys_argv(monkeypatch):
    from argparse import Namespace

    from mflux.models.common.resolution.prequantized_resolution import PrequantizedResolution
    from mflux.models.flux2.cli import flux2_generate as cli

    monkeypatch.setattr(PrequantizedResolution, "_cli_request", None)
    monkeypatch.setattr("sys.argv", ["unrelated-program"])
    args = Namespace(
        model="flux2-klein-4b",
        model_path=None,
        base_model=None,
        quantize=None,
        guidance=1.0,
        small_text_encoder=False,
        small_decoder=False,
        pid_decode=False,
        ssd_stream=True,
        lora_paths=["a.safetensors"],
        lora_scales=None,
        bake_lora=True,
    )
    with pytest.raises(ValueError, match="--bake-lora"):
        cli.Flux2Command.validate(args)


def test_flux2_edit_cli_refuses_ssd_stream_with_quantize(tmp_path, monkeypatch, capsys):
    import PIL.Image

    from mflux.models.flux2.cli import flux2_edit_generate as cli

    ref = tmp_path / "ref.png"
    PIL.Image.new("RGB", (64, 64)).save(ref)
    argv = ["mflux-generate-flux2-edit", "--prompt", "p", "--image-paths", str(ref), "--ssd-stream", "-q", "8"]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 2
    assert "-q/--quantize" in capsys.readouterr().err


def test_flux2_cli_refuses_explicit_upstream_repo_in_validate(monkeypatch, capsys):
    from mflux.models.common.resolution.prequantized_resolution import PrequantizedResolution
    from mflux.models.flux2.cli import flux2_generate as cli

    monkeypatch.setattr(PrequantizedResolution, "_cli_request", None)
    monkeypatch.setattr(
        "sys.argv",
        ["mflux-generate-flux2", "--prompt", "p", "--model", "black-forest-labs/FLUX.2-klein-4B", "--ssd-stream"],
    )
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 2
    assert "mflux layout" in capsys.readouterr().err


def test_flux2_edit_cli_refuses_explicit_upstream_repo_in_validate(tmp_path, monkeypatch, capsys):
    import PIL.Image

    from mflux.models.common.resolution.prequantized_resolution import PrequantizedResolution
    from mflux.models.flux2.cli import flux2_edit_generate as cli

    ref = tmp_path / "ref.png"
    PIL.Image.new("RGB", (64, 64)).save(ref)
    monkeypatch.setattr(PrequantizedResolution, "_cli_request", None)
    monkeypatch.setattr(
        "sys.argv",
        [
            "mflux-generate-flux2-edit",
            "--prompt",
            "p",
            "--image-paths",
            str(ref),
            "--model",
            "black-forest-labs/FLUX.2-klein-4B",
            "--ssd-stream",
        ],
    )
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 2
    assert "mflux layout" in capsys.readouterr().err
