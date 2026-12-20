import gc
import json
import pathlib
import sys
import weakref
from contextlib import nullcontext
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import PIL.Image
import pytest
from mlx import nn
from mlx.utils import tree_flatten

from mflux.callbacks.callback_registry import CallbackRegistry
from mflux.cli.defaults import defaults as ui_defaults
from mflux.models.common.config import ModelConfig
from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear
from mflux.models.common.resolution.config_resolution import ConfigResolution
from mflux.models.common.vae.block_decoder import VAEBlockDecoder
from mflux.models.common.weights.saving.model_saver import ModelSaver
from mflux.models.ideogram4.weights.ideogram4_weight_mapping import Ideogram4WeightMapping
from mflux.models.ideogram4_6 import Ideogram46, Ideogram46Edit
from mflux.models.ideogram4_6.cli import ideogram4_6_edit_generate, ideogram4_6_generate
from mflux.models.ideogram4_6.latent_creator import Ideogram46LatentCreator, Ideogram46ReferenceImages
from mflux.models.ideogram4_6.model.ideogram4_6_scheduler import Ideogram46Scheduler
from mflux.models.ideogram4_6.model.ideogram4_6_text_encoder import Ideogram46PromptEncoder, Ideogram46TextEncoder
from mflux.models.ideogram4_6.model.ideogram4_6_transformer import (
    Ideogram46Config,
    Ideogram46TokenType,
    Ideogram46Transformer,
)
from mflux.models.ideogram4_6.weights import Ideogram46WeightDefinition

CHECKPOINT_KEYS = pathlib.Path(__file__).parent / "resources" / "checkpoint_keys"

# in_channels and ref_in_channels keep their real sizes: the latent statistics are 128 values per token.
TINY_CONFIG = Ideogram46Config(
    emb_dim=128,
    num_layers=2,
    num_heads=2,
    intermediate_size=128,
    adanln_dim=64,
    llm_features_dim=128,
    mrope_section=(4, 8, 8),
)


class _FakeTokenizer:
    def __init__(self) -> None:
        self.texts: list[str] = []
        self.tokenizer = self

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict:
        self.texts.append(text)
        return {"input_ids": list(range(1, 6))}


class _FakeTextEncoder:
    def __init__(self) -> None:
        self.calls = 0

    def get_prompt_embeds(self, input_ids, attention_mask, position_ids):
        self.calls += 1
        return mx.ones((1, input_ids.shape[1], TINY_CONFIG.llm_features_dim))


class _FakeVAE:
    decode_mode = VAEBlockDecoder.FULL_PRECISION

    def __init__(self) -> None:
        self.encoded: list[tuple[int, ...]] = []

    def encode(self, image: mx.array) -> mx.array:
        self.encoded.append(image.shape)
        return mx.ones((1, 32, image.shape[2] // 8, image.shape[3] // 8))

    def decode(self, latents: mx.array) -> mx.array:
        return mx.zeros((latents.shape[0], 3, latents.shape[2] * 8, latents.shape[3] * 8))


class _DropTransformerAfterLoop:
    # Does what MemorySaver._delete_transformer does, then records if the transformer is still alive.
    def __init__(self, model) -> None:
        self.model = model
        self.transformer_ref = weakref.ref(model.transformer)
        self.alive_after_loop: bool | None = None

    def call_after_loop(self, seed, prompt, latents, config) -> None:
        self.model.transformer = None
        gc.collect()
        self.alive_after_loop = self.transformer_ref() is not None


class _Support:
    @staticmethod
    def tiny_model(model_class):
        model = model_class.__new__(model_class)
        nn.Module.__init__(model)
        model.model_config = ModelConfig.ideogram4_6_dev()
        model.callbacks = CallbackRegistry()
        model.prompt_cache = {}
        model.tiling_config = None
        model.bits = None
        model.lora_paths = None
        model.lora_scales = None
        model.tokenizers = {"ideogram4_6": _FakeTokenizer()}
        model.transformer = Ideogram46Transformer(TINY_CONFIG)
        model.text_encoder = _FakeTextEncoder()
        model.vae = _FakeVAE()
        return model

    @staticmethod
    def parse(monkeypatch, module, argv):
        monkeypatch.setattr(sys, "argv", ["prog", "--prompt", "x", *argv])
        return module.build_parser().parse_args()

    @staticmethod
    def reference(tmp_path, size=(512, 512), name="a.png") -> str:
        PIL.Image.new("RGB", size).save(tmp_path / name)
        return str(tmp_path / name)


# --- registry ------------------------------------------------------------------------


@pytest.mark.fast
@pytest.mark.parametrize(
    "name", ["ideogram-4.6-dev", "ideogram4.6-dev", "ideogram-4.6", "ideogram4.6", "ideogram-ai/Ideogram-4.6-dev"]
)
def test_every_ideogram_4_6_name_resolves_to_the_4_6_entry(name):
    assert ConfigResolution.resolve_key(name) == "ideogram-4.6-dev"


@pytest.mark.fast
@pytest.mark.parametrize("name", ["ideogram", "ideogram4", "ideogram-4", "ideogram-4-fp8"])
def test_the_ideogram_4_names_still_resolve_to_ideogram_4(name):
    assert ConfigResolution.resolve_key(name) == "ideogram-4-fp8"


@pytest.mark.fast
@pytest.mark.parametrize(
    "path",
    ["/models/Ideogram-4.6-dev-MLX-8bit", "mlx-community/Ideogram-4.6-dev-8bit", "/models/ideogram4.6-q8"],
)
def test_a_saved_4_6_checkpoint_name_is_not_read_as_ideogram_4(path):
    # "ideogram" is an Ideogram 4 alias and a substring of every 4.6 name; the longer alias has to win.
    assert ConfigResolution.resolve_key(path) == "ideogram-4.6-dev"


@pytest.mark.fast
def test_the_registry_entry_has_no_guidance_and_runs_12_steps():
    config = ModelConfig.ideogram4_6_dev()
    assert config.supports_guidance is False
    assert ui_defaults.MODEL_INFERENCE_STEPS["ideogram-4.6-dev"] == Ideogram46Scheduler.NUM_STEPS == 12


# --- official checkpoint names -------------------------------------------------------
# Tensor names read from the safetensors headers of ideogram-ai/Ideogram-4.6-dev @ 3293483fef40 (captured
# 2026-12-10): transformer/ as stored, text_encoder/ after the component's prefix filter and key transform
# (vision tower dropped). Neither component has a mapping, so the names must be the module's own.


@pytest.mark.fast
@pytest.mark.parametrize(
    ("fixture", "build"),
    [("ideogram4_6_transformer", Ideogram46Transformer), ("ideogram4_6_text_encoder", Ideogram46TextEncoder)],
)
def test_the_official_checkpoint_names_are_exactly_the_module_parameters(fixture, build):
    official = set((CHECKPOINT_KEYS / f"{fixture}.txt").read_text().split())
    parameters = {name for name, _ in tree_flatten(build().parameters())}
    # inv_freq is computed at construction; the checkpoint does not store it.
    assert parameters - official == {"rotary_emb.inv_freq"}
    assert official - parameters == set()


@pytest.mark.fast
def test_the_text_encoder_component_drops_the_vision_tower():
    component = next(c for c in Ideogram46WeightDefinition.get_components() if c.name == "text_encoder")
    assert component.weight_prefix_filters == ["language_model."]
    assert component.key_transform is Ideogram4WeightMapping.transform_text_encoder_key


@pytest.mark.fast
def test_the_vae_is_float32_and_not_quantized():
    vae = next(c for c in Ideogram46WeightDefinition.get_components() if c.name == "vae")
    assert vae.precision == mx.float32
    assert vae.skip_quantization is True


# --- latents, references and the joint sequence --------------------------------------


@pytest.mark.fast
@pytest.mark.parametrize(
    ("width", "height", "message"),
    [
        (240, 512, "width must be in"),
        (512, 8208, "height must be in"),
        (520, 512, "multiple of 16"),
        (4096, 4112, "4096 x 4096"),
        (256, 1600, "aspect ratio"),
    ],
)
def test_output_sizes_outside_the_model_limits_are_rejected(width, height, message):
    with pytest.raises(ValueError, match=message):
        Ideogram46LatentCreator.validate_dimensions(width=width, height=height)


@pytest.mark.fast
@pytest.mark.parametrize(("width", "height"), [(256, 256), (1024, 1024), (4096, 4096), (8192, 2048), (256, 1536)])
def test_output_sizes_inside_the_model_limits_pass(width, height):
    Ideogram46LatentCreator.validate_dimensions(width=width, height=height)


@pytest.mark.fast
def test_pack_latents_is_the_inverse_of_unpack_latents():
    mx.random.seed(0)
    tokens = mx.random.normal((1, (64 // 16) * (96 // 16), 128))
    latents = Ideogram46LatentCreator.unpack_latents(tokens, height=64, width=96)
    assert latents.shape == (1, 32, 8, 12)
    assert latents.dtype == mx.float32
    packed = Ideogram46LatentCreator.pack_latents(latents, height=64, width=96)
    assert mx.allclose(packed, tokens, atol=1e-5).item()
    assert mx.allclose(Ideogram46LatentCreator.pack_latents(latents[:, :, None], height=64, width=96), tokens, atol=1e-5).item()  # fmt: skip


@pytest.mark.fast
@pytest.mark.parametrize(
    ("size", "expected"),
    [((1024, 768), (1024, 768)), ((1000, 750), (992, 736)), ((8192, 8192), (4096, 4096)), ((20, 20), (32, 32))],
)
def test_reference_sizes_snap_to_multiples_of_32_within_the_pixel_limit(size, expected):
    assert Ideogram46ReferenceImages.snap_size(size) == expected


@pytest.mark.fast
def test_a_very_thin_reference_stays_within_the_pixel_limit():
    # 589824 x 1 would become 589824 x 32 once the short side is raised to one token.
    width, height = Ideogram46ReferenceImages.snap_size((589824, 1))
    assert height == 32 and width % 32 == 0 and width * height <= Ideogram46ReferenceImages.MAX_REFERENCE_PIXELS


@pytest.mark.fast
@pytest.mark.parametrize(
    ("size", "expected"),
    [
        ((1000, 750), (992, 736)),
        ((1024, 1024), (1024, 1024)),
        ((257, 257), (256, 256)),
        ((272, 1632), (272, 1632)),
        ((271, 1626), (256, 1536)),
        ((1626, 271), (1536, 256)),
        ((8192, 8192), (4096, 4096)),
    ],
)
def test_an_auto_sized_edit_runs_on_the_reference_grid_unless_that_breaks_an_output_limit(size, expected):
    # 272 x 1632 on the 32-pixel grid is 256 x 1632, over the 6:1 aspect limit; the 16-pixel grid keeps it valid.
    # 271 x 1626 is over 6:1 on both grids (256 x 1600, 256 x 1616), so its long side is cut to 6:1.
    assert Ideogram46ReferenceImages.auto_output_size(size) == expected


@pytest.mark.fast
def test_an_auto_sized_edit_of_a_reference_over_the_aspect_limit_is_rejected():
    # Only rounding is absorbed: 300 x 3000 is 10:1 itself and needs an explicit size.
    with pytest.raises(ValueError, match="aspect ratio"):
        Ideogram46ReferenceImages.generation_size([(300, 3000)], width=None, height=None)
    assert Ideogram46ReferenceImages.generation_size([(300, 3000)], width=512, height=512) == (512, 512)


@pytest.mark.fast
def test_reference_images_over_the_token_budget_are_rejected():
    # 4096 x 4096 is 128 x 128 = 16384 tokens; two of them pass the 20480 limit.
    images = [PIL.Image.new("RGB", (4096, 4096)), PIL.Image.new("RGB", (4096, 4096))]
    with pytest.raises(ValueError, match="32768 tokens"):
        Ideogram46ReferenceImages.prepare(images)
    assert Ideogram46ReferenceImages.prepare(images[:1])[0].size == (4096, 4096)


@pytest.mark.fast
def test_reference_tokens_and_positions_follow_the_text():
    vae = _FakeVAE()
    references = [PIL.Image.new("RGB", (64, 96)), PIL.Image.new("RGB", (128, 64))]
    tokens, positions = Ideogram46ReferenceImages.encode(vae, references, start_position=7)

    # One token per 32 x 32 pixels, 512 channels: 2 x 3 for the first image, 4 x 2 for the second.
    assert tokens.shape == (2 * 3 + 4 * 2, 512)
    assert positions.shape == (14, 3)
    assert positions.min() == 7
    # The second image starts after the longer side of the first, plus the vision-start slot.
    first, second = positions[:6], positions[6:]
    assert first[:, 1].max() - first[:, 1].min() == 2 and first[:, 2].max() - first[:, 2].min() == 1
    assert second.min() - first.min() == max(3, 2) + 1


@pytest.mark.fast
def test_the_joint_sequence_is_text_then_references_then_image():
    tokens = np.arange(1, 6, dtype=np.int64)
    ref_latents, ref_positions = mx.ones((6, 512)), np.full((6, 3), 9, dtype=np.int64)
    inputs = Ideogram46PromptEncoder.build_inputs(
        tokens, height=64, width=96, ref_in_channels=512, ref_latents=ref_latents, ref_positions=ref_positions
    )

    indicator = inputs["indicator"][0].tolist()
    assert indicator == [Ideogram46TokenType.LLM_TOKEN] * 5 + [Ideogram46TokenType.REFERENCE_LATENT] * 6 + [Ideogram46TokenType.OUTPUT_IMAGE] * 24  # fmt: skip
    assert inputs["cond_len"] == 11 and inputs["num_text_tokens"] == 5
    assert inputs["position_ids"].shape == (1, 35, 3)
    assert inputs["position_ids"][0, 4].tolist() == [4, 4, 4]
    assert inputs["position_ids"][0, 11].tolist() == [65536, 65536, 65536]
    assert inputs["position_ids"][0, -1].tolist() == [65536, 65536 + 3, 65536 + 5]
    # Reference latents sit on the reference rows only.
    assert mx.all(inputs["ref_latents"][0, 5:11] == 1).item()
    assert mx.all(inputs["ref_latents"][0, :5] == 0).item() and mx.all(inputs["ref_latents"][0, 11:] == 0).item()


@pytest.mark.fast
def test_the_schedule_runs_from_noise_to_image_and_shifts_with_resolution():
    t_small, s_small = Ideogram46Scheduler.make_timesteps(12, 512, 512)
    t_large, _ = Ideogram46Scheduler.make_timesteps(12, 2048, 2048)

    assert len(t_small) == len(s_small) == 12
    # The loop walks the arrays from the end: t is the current time, s the next, each step moves toward the image.
    assert np.all(np.diff(t_small) < 0) and np.all(s_small > t_small)
    assert np.allclose(s_small[1:], t_small[:-1])
    # More pixels, more time spent at high noise: the schedule mean grows with log(pixels).
    assert np.all(t_large[:-1] < t_small[:-1])
    with pytest.raises(ValueError, match=">= 1"):
        Ideogram46Scheduler.make_timesteps(0, 512, 512)


# --- the generation loop on a tiny transformer ---------------------------------------


@pytest.mark.fast
def test_text_to_image_opens_the_assistant_turn_and_edit_does_not():
    with patch("mflux.models.ideogram4_6.variants.ideogram4_6_core.AppleSiliconUtil.is_m1_or_m2", return_value=True):
        txt2img = _Support.tiny_model(Ideogram46)
        txt2img.generate_image(seed=1, prompt="a cup", num_inference_steps=1, height=256, width=256)
        edit = _Support.tiny_model(Ideogram46Edit)
        edit._generate(
            seed=1,
            prompt="a cup",
            num_inference_steps=1,
            height=256,
            width=256,
            references=[PIL.Image.new("RGB", (64, 64))],
        )

    assert txt2img.tokenizers["ideogram4_6"].texts == ["<|im_start|>user\na cup<|im_end|>\n<|im_start|>assistant\n"]
    assert edit.tokenizers["ideogram4_6"].texts == ["<|im_start|>user\na cup<|im_end|>\n"]


@pytest.mark.fast
def test_generate_image_returns_the_requested_size_and_encodes_a_prompt_once():
    model = _Support.tiny_model(Ideogram46)
    with patch("mflux.models.ideogram4_6.variants.ideogram4_6_core.AppleSiliconUtil.is_m1_or_m2", return_value=True):
        first = model.generate_image(seed=1, prompt="a cup", num_inference_steps=2, height=256, width=320)
        model.generate_image(seed=2, prompt="a cup", num_inference_steps=2, height=256, width=320)

    assert first.image.size == (320, 256)
    assert first.steps == 2
    assert model.text_encoder.calls == 1


@pytest.mark.fast
@pytest.mark.parametrize("bake_lora", [True, False])
def test_the_metadata_of_a_lora_run_records_whether_it_was_baked(bake_lora):
    model = _Support.tiny_model(Ideogram46)
    model.bake_lora = bake_lora
    with patch("mflux.models.ideogram4_6.variants.ideogram4_6_core.AppleSiliconUtil.is_m1_or_m2", return_value=True):
        plain = model.generate_image(seed=1, prompt="a cup", num_inference_steps=1, height=256, width=256)
        model.lora_paths, model.lora_scales = ["anime.safetensors"], [1.0]
        adapted = model.generate_image(seed=1, prompt="a cup", num_inference_steps=1, height=256, width=256)

    assert "bake_lora" not in plain.generation_parameters
    assert adapted.generation_parameters["bake_lora"] is bake_lora


@pytest.mark.fast
@pytest.mark.parametrize("write_fails", [False, True])
def test_saving_records_that_the_runtime_adapters_are_now_baked(tmp_path, write_fails):
    model = _Support.tiny_model(Ideogram46)
    model.vae = model.text_encoder = None  # Only the transformer carries adapters.
    model.bake_lora = False
    name, linear = next((n, m) for n, m in model.transformer.named_modules() if isinstance(m, nn.Linear))
    parent_path, _, leaf = name.rpartition(".")
    setattr(dict(model.transformer.named_modules())[parent_path], leaf, LoRALinear.from_linear(linear, r=2))

    with (
        patch.object(ModelSaver, "_save_tokenizer"),
        patch.object(ModelSaver, "_save_weights", side_effect=OSError("disk full") if write_fails else None),
        pytest.raises(OSError, match="disk full") if write_fails else nullcontext(),
    ):
        model.save_model(str(tmp_path))

    assert not any(isinstance(module, LoRALinear) for _, module in model.named_modules())
    assert model.bake_lora is True


@pytest.mark.fast
def test_a_save_refused_before_baking_keeps_the_runtime_record(tmp_path):
    model = _Support.tiny_model(Ideogram46)
    model.bake_lora = False
    name, linear = next((n, m) for n, m in model.transformer.named_modules() if isinstance(m, nn.Linear))
    parent_path, _, leaf = name.rpartition(".")
    setattr(dict(model.transformer.named_modules())[parent_path], leaf, LoRALinear.from_linear(linear, r=2))

    with patch.object(ModelSaver, "save_model", side_effect=ValueError("refused")), pytest.raises(ValueError):
        model.save_model(str(tmp_path))

    assert model.bake_lora is False


@pytest.mark.fast
def test_a_released_text_encoder_still_serves_the_cached_prompt_and_names_the_cause_otherwise():
    model = _Support.tiny_model(Ideogram46)
    with patch("mflux.models.ideogram4_6.variants.ideogram4_6_core.AppleSiliconUtil.is_m1_or_m2", return_value=True):
        model.generate_image(seed=1, prompt="a cup", num_inference_steps=1, height=256, width=256)
        model.text_encoder = None
        model.generate_image(seed=2, prompt="a cup", num_inference_steps=1, height=256, width=256)
        with pytest.raises(ValueError, match="text encoder was released"):
            model.generate_image(seed=2, prompt="a plate", num_inference_steps=1, height=256, width=256)


@pytest.mark.fast
def test_generate_image_releases_the_transformer_before_the_after_loop_callbacks():
    # MemorySaver frees the transformer in call_after_loop; the predict closure must not keep it alive.
    model = _Support.tiny_model(Ideogram46)
    callback = _DropTransformerAfterLoop(model)
    model.callbacks.register(callback)

    with patch("mflux.models.ideogram4_6.variants.ideogram4_6_core.AppleSiliconUtil.is_m1_or_m2", return_value=False):
        model.generate_image(seed=1, prompt="x", num_inference_steps=2, height=256, width=256)

    assert callback.alive_after_loop is False


@pytest.mark.fast
def test_an_edit_comes_back_at_the_size_of_the_first_reference(tmp_path):
    # 300 x 270 is not a multiple of 32: the model runs at 288 x 256 and the result is resized back.
    PIL.Image.new("RGB", (300, 270), (10, 20, 30)).save(tmp_path / "a.png")
    PIL.Image.new("RGB", (64, 64)).save(tmp_path / "b.png")
    model = _Support.tiny_model(Ideogram46Edit)

    with patch("mflux.models.ideogram4_6.variants.ideogram4_6_core.AppleSiliconUtil.is_m1_or_m2", return_value=True):
        generated = model.generate_image(
            seed=1, prompt="x", image_paths=[tmp_path / "a.png", tmp_path / "b.png"], num_inference_steps=1
        )

    assert generated.image.size == (300, 270)
    assert (generated.width, generated.height) == (300, 270)
    assert generated.generation_parameters["auto_size"] is True and generated.generation_parameters["snapback"] is True
    assert model.vae.encoded == [(1, 3, 256, 288), (1, 3, 64, 64)]


@pytest.mark.fast
def test_snapback_restores_unchanged_pixels_only_at_the_reference_size(tmp_path):
    # The fake VAE decodes to mid-grey. Against a mid-grey reference nothing changed, so snapback returns the
    # reference; the same edit at another size, or with snapback off, keeps the model output.
    reference = PIL.Image.new("RGB", (256, 256), (128, 128, 128))
    reference.putpixel((0, 0), (131, 128, 128))
    reference.save(tmp_path / "a.png")
    model = _Support.tiny_model(Ideogram46Edit)

    with patch("mflux.models.ideogram4_6.variants.ideogram4_6_core.AppleSiliconUtil.is_m1_or_m2", return_value=True):
        snapped = model.generate_image(seed=1, prompt="x", image_paths=[tmp_path / "a.png"], num_inference_steps=1)
        raw = model.generate_image(
            seed=1, prompt="x", image_paths=[tmp_path / "a.png"], num_inference_steps=1, snapback=False
        )
        resized = model.generate_image(
            seed=1, prompt="x", image_paths=[tmp_path / "a.png"], num_inference_steps=1, height=256, width=320
        )

    assert snapped.image.getpixel((0, 0)) == (131, 128, 128)
    assert raw.image.getpixel((0, 0)) == (128, 128, 128)
    assert resized.image.size == (320, 256)


@pytest.mark.fast
def test_an_edit_needs_a_reference_and_both_or_neither_dimension():
    model = _Support.tiny_model(Ideogram46Edit)
    with pytest.raises(ValueError, match="at least one reference image"):
        model.generate_image(seed=1, prompt="x", image_paths=[])
    with pytest.raises(ValueError, match="both width and height"):
        model.generate_image(seed=1, prompt="x", image_paths=["a.png"], width=512)


# --- the commands --------------------------------------------------------------------


@pytest.mark.fast
@pytest.mark.parametrize("edit", [False, True], ids=["generate", "edit"])
def test_the_commands_reject_a_negative_prompt_a_foreign_model_and_a_foreign_base(monkeypatch, tmp_path, edit):
    module = ideogram4_6_edit_generate if edit else ideogram4_6_generate
    command = module.Ideogram46EditCommand if edit else module.Ideogram46Command
    extra = ["--image-paths", _Support.reference(tmp_path)] if edit else []

    assert command.validate(_Support.parse(monkeypatch, module, extra)) is ModelConfig.ideogram4_6_dev()
    with pytest.raises(ValueError, match="--negative-prompt is not supported"):
        command.validate(_Support.parse(monkeypatch, module, [*extra, "--negative-prompt", "blurry"]))
    with pytest.raises(ValueError, match="only accepts the aliases"):
        command.validate(_Support.parse(monkeypatch, module, [*extra, "--model", "ideogram4"]))
    saved = [*extra, "--model", "/models/my-checkpoint", "--base-model"]
    assert command.validate(_Support.parse(monkeypatch, module, [*saved, "ideogram-4.6-dev"])) is ModelConfig.ideogram4_6_dev()  # fmt: skip
    with pytest.raises(ValueError):
        command.validate(_Support.parse(monkeypatch, module, [*saved, "dev"]))


@pytest.mark.fast
def test_the_generate_command_checks_the_size_before_any_weights_load(monkeypatch):
    args = _Support.parse(monkeypatch, ideogram4_6_generate, ["--width", "1000"])
    with pytest.raises(ValueError, match="multiple of 16"):
        ideogram4_6_generate.Ideogram46Command.validate(args)


@pytest.mark.fast
def test_the_edit_command_checks_sizes_and_references_before_any_weights_load(monkeypatch, tmp_path):
    command = ideogram4_6_edit_generate.Ideogram46EditCommand
    reference = _Support.reference(tmp_path)
    huge = _Support.reference(tmp_path, size=(4096, 4096), name="huge.png")

    def validate(*argv):
        return command.validate(_Support.parse(monkeypatch, ideogram4_6_edit_generate, list(argv)))

    with pytest.raises(ValueError, match="width must be in"):
        validate("--image-paths", reference, "--width", "240", "--height", "512")
    with pytest.raises(ValueError, match="32768 tokens"):
        validate("--image-paths", huge, huge)
    with pytest.raises(ValueError, match="reference image not found"):
        validate("--image-paths", str(tmp_path / "missing.png"))
    with pytest.raises(ValueError, match="both --width and --height"):
        validate("--image-paths", reference, "--width", "512")
    # A reference too small to be an output size needs an explicit size.
    small = _Support.reference(tmp_path, size=(64, 64), name="small.png")
    with pytest.raises(ValueError, match="width must be in"):
        validate("--image-paths", small)
    validate("--image-paths", small, "--width", "256", "--height", "256")


@pytest.mark.fast
def test_the_edit_command_follows_the_reference_unless_a_size_is_given(monkeypatch, tmp_path):
    command = ideogram4_6_edit_generate.Ideogram46EditCommand
    reference = pathlib.Path(_Support.reference(tmp_path, size=(640, 480)))

    def size(*argv):
        args = _Support.parse(monkeypatch, ideogram4_6_edit_generate, ["--image-paths", str(reference), *argv])
        return command._explicit_size(args, reference)

    assert size() == (None, None)
    assert size("--width", "auto", "--height", "auto") == (None, None)
    assert size("--width", "512", "--height", "768") == (512, 768)
    assert size("--width", "2x", "--height", "2x") == (1280, 960)
    # 1x next to another factor is a size, not "auto".
    assert size("--width", "1x", "--height", "2x") == (640, 960)


@pytest.mark.fast
def test_a_sidecar_replays_the_auto_size_and_the_snapback_choice(monkeypatch, tmp_path):
    # An auto-sized edit of a 1000 x 750 reference records 1000 x 750, which is on no grid: the replay must size
    # itself from the reference again, and must not turn snapback back on.
    command = ideogram4_6_edit_generate.Ideogram46EditCommand
    reference = pathlib.Path(_Support.reference(tmp_path, size=(1000, 750)))
    sidecar = tmp_path / "edit.json"
    recorded = {"prompt": "x", "seed": 1, "steps": 12, "width": 1000, "height": 750, "image_paths": [str(reference)]}
    calls = []

    class _Recorder:
        def generate_image(self, **kwargs):
            calls.append(kwargs)

    def replay(parameters, *argv):
        sidecar.write_text(json.dumps({**recorded, **parameters}))
        base = ["--image-paths", str(reference), "--config-from-metadata", str(sidecar), *argv]
        monkeypatch.setattr(sys, "argv", ["prog", *base])
        args = ideogram4_6_edit_generate.build_parser().parse_args()
        command.validate(args)
        command.generate(_Recorder(), args, 1, "x")
        return calls[-1]

    replayed = replay({"auto_size": True, "snapback": False})
    assert (replayed["width"], replayed["height"], replayed["snapback"]) == (None, None, False)
    typed = replay({"auto_size": True, "snapback": False}, "--width", "512", "--height", "512")
    assert (typed["width"], typed["height"]) == (512, 512)
    assert replay({"auto_size": True})["snapback"] is True
    # A sidecar without the fields keeps its recorded size, and that size is checked.
    with pytest.raises(ValueError, match="multiple of 16"):
        replay({})


@pytest.mark.fast
def test_a_caller_can_change_the_size_and_snapback_of_a_replayed_sidecar(monkeypatch, tmp_path):
    # A plugin parses the sidecar, changes args and then calls load (which validates again) and generate.
    command = ideogram4_6_edit_generate.Ideogram46EditCommand
    reference = _Support.reference(tmp_path, size=(1000, 750))
    sidecar = tmp_path / "edit.json"
    sidecar.write_text(json.dumps({"prompt": "x", "width": 1000, "height": 750, "auto_size": True, "snapback": False}))
    calls = []

    class _Recorder:
        def generate_image(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(sys, "argv", ["prog", "--image-paths", reference, "--config-from-metadata", str(sidecar)])
    args = ideogram4_6_edit_generate.build_parser().parse_args()
    assert args.no_snapback is True
    args.width = args.height = 512
    args.no_snapback = False
    command.validate(args)
    command.generate(_Recorder(), args, 1, "x")

    assert (calls[0]["width"], calls[0]["height"], calls[0]["snapback"]) == (512, 512, True)


@pytest.mark.fast
def test_the_edit_command_passes_no_snapback_to_the_model(monkeypatch, tmp_path):
    calls = []

    class _Recorder:
        def generate_image(self, **kwargs):
            calls.append(kwargs)

    command = ideogram4_6_edit_generate.Ideogram46EditCommand
    base = ["--image-paths", _Support.reference(tmp_path, size=(64, 64)), "--steps", "3"]
    command.generate(_Recorder(), _Support.parse(monkeypatch, ideogram4_6_edit_generate, base), 5, "x")
    command.generate(
        _Recorder(), _Support.parse(monkeypatch, ideogram4_6_edit_generate, [*base, "--no-snapback"]), 5, "x"
    )

    assert [call["snapback"] for call in calls] == [True, False]
    assert calls[0]["num_inference_steps"] == 3 and calls[0]["width"] is None and calls[0]["height"] is None
