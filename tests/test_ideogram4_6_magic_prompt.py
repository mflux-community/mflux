import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from mlx.utils import tree_flatten
from PIL import Image

from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear
from mflux.models.ideogram4_6.cli import ideogram4_6_edit_generate, ideogram4_6_generate, ideogram4_6_magic_prompt
from mflux.models.ideogram4_6.magic_prompt.magic_prompt import Ideogram46MagicPrompt
from mflux.models.ideogram4_6.magic_prompt.magic_prompt_text import Ideogram46Expansion, Ideogram46MagicPromptText
from mflux.models.qwen21.model.qwen21_text_encoder.text_encoder import QwenImage21TextEncoder

pytestmark = pytest.mark.fast

SYSTEM_PROMPTS = {
    Ideogram46MagicPromptText.TEXT_TO_IMAGE_BRIEF: "BRIEF",
    Ideogram46MagicPromptText.TEXT_TO_IMAGE_CAPTION: "CAPTION",
    Ideogram46MagicPromptText.IMAGE_TO_IMAGE: "EDIT",
}


def test_text_to_image_is_two_calls_and_the_second_reads_the_brief():
    calls = []

    def generate(system, text, images):
        calls.append((system, text, images))
        if system == "BRIEF":
            return '{"aspect_ratio": "16:9", "prompt": "medium: photograph\\nscene: a cat"}'
        return (
            '{"aspect_ratio":"16:9","high_level_description":"A cat.","compositional_deconstruction":'
            '{"background":"a room","elements":[{"desc":"the cat","type":"obj","bbox":[0,0,10,10]},'
            '{"desc":"a sign","text":"HI","type":"text","note":"extra"}]}}'
        )

    expansion = Ideogram46MagicPromptText.expand(generate, SYSTEM_PROMPTS, "a cat", aspect_ratio="16:9")

    assert calls == [
        ("BRIEF", "Aspect ratio: 16:9\nPrompt: a cat", []),
        ("CAPTION", "Aspect ratio: 16:9\nPrompt: medium: photograph\nscene: a cat", []),
    ]
    assert expansion.brief == "medium: photograph\nscene: a cat"
    # No aspect ratio, no bbox, element keys in the trained order, unknown keys kept after them, minified.
    assert expansion.caption == (
        '{"high_level_description":"A cat.","compositional_deconstruction":{"background":"a room","elements":'
        '[{"type":"obj","desc":"the cat"},{"type":"text","text":"HI","desc":"a sign","note":"extra"}]}}'
    )


def test_an_edit_is_one_call_with_the_references_and_their_ratios():
    calls = []

    def generate(system, text, images):
        calls.append((system, text, [image.size for image in images]))
        return (
            '```json\n{"target_canvas":"4:3","instruction_caption":{"content_change_instructions":'
            '[{"desc":"paint it blue","type":"obj","bbox":[1,2,3,4]}],"high_level_instruction":"Blue door.",'
            '"unknown":"dropped"}}\n```'
        )

    references = [Image.new("RGB", (2048, 1536)), Image.new("RGB", (100, 900))]
    expansion = Ideogram46MagicPromptText.expand(generate, SYSTEM_PROMPTS, "make the door blue", "1:1", references)

    assert calls == [
        (
            "EDIT",
            "REFERENCE IMAGE ASPECT RATIOS:\n  image 1: 4:3\n  image 2: 1:6\n\nUSER PROMPT:\nmake the door blue",
            [(1024, 768), (100, 900)],
        )
    ]
    assert expansion.brief is None
    assert expansion.caption == (
        '{"instruction_caption":{"high_level_instruction":"Blue door.",'
        '"content_change_instructions":[{"type":"obj","desc":"paint it blue"}]}}'
    )


@pytest.mark.parametrize(
    "size, expected",
    [((1024, 1024), "1:1"), ((1920, 1080), "16:9"), ((700, 100), "6:1"), ((100, 601), "1:6"), ((600, 100), "6:1")],
)
def test_a_reference_ratio_is_in_lowest_terms_and_clamped(size, expected):
    assert Ideogram46MagicPromptText.lowest_terms_aspect(*size) == expected


@pytest.mark.parametrize("answer", ["not json", "[1, 2]", '{"prompt": ""}', '{"prompt": 3}'])
def test_an_answer_without_a_brief_is_an_error(answer):
    with pytest.raises(RuntimeError, match="no brief"):
        Ideogram46MagicPromptText.parse_brief(answer)


def test_a_caption_that_is_not_json_is_an_error():
    with pytest.raises(RuntimeError, match="JSON caption"):
        Ideogram46MagicPromptText.parse_text_to_image_caption("Here is your caption: a cat")


def test_an_edit_answer_without_an_instruction_caption_is_an_error():
    with pytest.raises(RuntimeError, match="instruction_caption"):
        Ideogram46MagicPromptText.parse_instruction_caption('{"target_canvas": "1:1"}')


def test_non_ascii_text_is_kept_as_written():
    caption = Ideogram46MagicPromptText.parse_text_to_image_caption('{"high_level_description": "Café «été»"}')
    assert json.loads(caption) == {"high_level_description": "Café «été»"}
    assert "Café «été»" in caption


def test_sampling_is_greedy_without_do_sample():
    logits = mx.array([0.1, 3.0, 2.9, -1.0])
    assert Ideogram46MagicPrompt.sample(logits, {"do_sample": False}, np.random.default_rng(0)) == 1


def test_sampling_keeps_the_top_k_then_the_top_p_mass():
    # Probabilities 0.5, 0.3, 0.15, 0.05. top_k=3 leaves 0.526, 0.316, 0.158; top_p=0.8 then keeps the first two.
    logits = mx.array(np.log([0.5, 0.3, 0.15, 0.05]))
    sampling = {"do_sample": True, "temperature": 1.0, "top_k": 3, "top_p": 0.8}
    rng = np.random.default_rng(0)
    drawn = [Ideogram46MagicPrompt.sample(logits, sampling, rng) for _ in range(2000)]
    assert set(drawn) == {0, 1}
    assert abs(drawn.count(0) / len(drawn) - 0.625) < 0.04


def test_sampling_with_the_same_seed_repeats():
    logits = mx.array(np.linspace(-1.0, 1.0, 50))
    sampling = {"do_sample": True, "temperature": 0.7, "top_k": 20, "top_p": 0.8}
    first = [Ideogram46MagicPrompt.sample(logits, sampling, np.random.default_rng(3)) for _ in range(5)]
    again = [Ideogram46MagicPrompt.sample(logits, sampling, np.random.default_rng(3)) for _ in range(5)]
    assert first == again


def test_a_reference_ratio_needs_a_positive_size():
    with pytest.raises(ValueError, match="positive"):
        Ideogram46MagicPromptText.lowest_terms_aspect(0, 10)


def test_only_a_large_reference_is_shrunk():
    small = Image.new("RGB", (640, 480))
    assert Ideogram46MagicPromptText.shrink_reference(small) is small
    assert Ideogram46MagicPromptText.shrink_reference(Image.new("RGB", (3000, 1500))).size == (1024, 512)


def test_a_missing_system_prompt_is_a_load_error(tmp_path):
    path = tmp_path / "system_prompts.json"
    path.write_text(json.dumps({"text_to_image_brief": {"text": "a"}, "image_to_image": {"text": "b"}}))
    with pytest.raises(ValueError, match="text_to_image_caption"):
        Ideogram46MagicPromptText.load_system_prompts(str(path))


class _Tiny:
    # A Qwen3-VL small enough for a unit test, written to disk the way the Ideogram repository stores it:
    # text_encoder/ without the output head, and magic_prompt_lora/ with the head and a PEFT adapter.
    CONFIG = dict(
        image_token_id=99,
        text_config=dict(
            vocab_size=128,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            intermediate_size=128,
            head_dim=32,
            max_position_embeddings=2048,
            rms_norm_eps=1e-6,
            attention_bias=False,
            rope_parameters=dict(rope_type="default", mrope_section=[8, 4, 4], rope_theta=5000000.0),
        ),
        vision_config=dict(
            depth=2,
            hidden_size=32,
            intermediate_size=40,
            num_heads=2,
            patch_size=2,
            temporal_patch_size=2,
            in_channels=3,
            spatial_merge_size=2,
            out_hidden_size=64,
            num_position_embeddings=16,
            deepstack_visual_indexes=[0],
            hidden_act="gelu_pytorch_tanh",
        ),
    )
    RANK, ALPHA = 4, 8

    @staticmethod
    def write(root: Path, adapter_config: dict | None = None) -> dict[str, mx.array]:
        config = json.loads(json.dumps(_Tiny.CONFIG))
        text = config["text_config"]
        text["rope_theta"] = text["rope_parameters"]["rope_theta"]
        text["rope_scaling"] = {"mrope_section": text["rope_parameters"]["mrope_section"]}
        mx.random.seed(0)
        model = QwenImage21TextEncoder(config)
        weights = {name: value for name, value in tree_flatten(model.parameters()) if "rotary" not in name}
        weights = {name: mx.random.normal(value.shape) * 0.05 for name, value in weights.items()}
        # The checkpoint stores the patch embedding as PyTorch does, (out, in, t, h, w).
        patch = "visual.patch_embed.proj.weight"
        weights[patch] = weights[patch].transpose(0, 4, 1, 2, 3)
        head = {"lm_head.weight": weights.pop("lm_head.weight")}
        (root / "text_encoder").mkdir(parents=True)
        (root / "magic_prompt_lora").mkdir()
        (root / "text_encoder" / "config.json").write_text(json.dumps(_Tiny.CONFIG))
        mx.save_safetensors(str(root / "text_encoder" / "model.safetensors"), weights)
        mx.save_safetensors(str(root / "magic_prompt_lora" / "lm_head.safetensors"), head)
        adapter = {}
        for name, value in weights.items():
            if value.ndim == 2 and name.endswith(".weight") and "embed" not in name:
                key = f"base_model.model.model.{name.removesuffix('.weight')}"
                adapter[f"{key}.lora_A.weight"] = mx.random.normal((_Tiny.RANK, value.shape[1])) * 0.2
                adapter[f"{key}.lora_B.weight"] = mx.random.normal((value.shape[0], _Tiny.RANK)) * 0.2
        mx.save_safetensors(str(root / "magic_prompt_lora" / "adapter_model.safetensors"), adapter)
        (root / "magic_prompt_lora" / "adapter_config.json").write_text(
            json.dumps({"r": _Tiny.RANK, "lora_alpha": _Tiny.ALPHA, **(adapter_config or {})})
        )
        return adapter

    @staticmethod
    def logits(model: QwenImage21TextEncoder) -> np.ndarray:
        # One prompt with a 4x4-patch image (four image tokens after the 2x2 merge) and some text.
        ids = mx.array([[1, 99, 99, 99, 99, 5, 6, 7]])
        pixels = mx.array(np.random.default_rng(0).standard_normal((16, 24)).astype(np.float32))
        hidden = model(ids, pixel_values=pixels, image_grid_thw=mx.array([[1, 4, 4]]))
        return np.asarray(model.lm_head(model.language_model.norm(hidden)))


def test_the_adapter_is_applied_to_every_layer_it_names_as_peft_applies_it(tmp_path):
    adapter = _Tiny.write(tmp_path)
    model = Ideogram46MagicPrompt._load_llm(tmp_path, tmp_path / "magic_prompt_lora", quantize=None)

    wrapped = {name for name, module in model.named_modules() if isinstance(module, LoRALinear)}
    assert len(wrapped) == len(adapter) // 2 > 0
    assert any(name.startswith("visual.") for name in wrapped) and any("language_model" in name for name in wrapped)

    # The same model with W + alpha / r * B A written into the weights and no adapter.
    with_adapter = _Tiny.logits(model)
    for name in wrapped:
        parent_path, _, leaf = name.rpartition(".")
        lora = dict(model.named_modules())[name]
        key = f"base_model.model.model.{name}"
        delta = (_Tiny.ALPHA / _Tiny.RANK) * adapter[f"{key}.lora_B.weight"] @ adapter[f"{key}.lora_A.weight"]
        lora.linear.weight = lora.linear.weight + delta
        setattr(dict(model.named_modules())[parent_path], leaf, lora.linear)
    merged = _Tiny.logits(model)

    assert np.abs(merged).max() > 0.01
    np.testing.assert_allclose(with_adapter, merged, atol=2e-4 * np.abs(merged).max())


def test_the_adapter_changes_the_output(tmp_path):
    _Tiny.write(tmp_path)
    model = Ideogram46MagicPrompt._load_llm(tmp_path, tmp_path / "magic_prompt_lora", quantize=None)
    with_adapter = _Tiny.logits(model)
    for _, module in model.named_modules():
        if isinstance(module, LoRALinear):
            module.scale = 0.0
    assert np.abs(with_adapter - _Tiny.logits(model)).max() > 0.01


def test_quantizing_the_rewrite_model_leaves_the_head_the_adapter_and_odd_widths_in_float(tmp_path):
    _Tiny.write(tmp_path)
    model = Ideogram46MagicPrompt._load_llm(tmp_path, tmp_path / "magic_prompt_lora", quantize=8)

    modules = dict(model.named_modules())
    assert isinstance(modules["lm_head"], nn.Linear)
    assert isinstance(modules["language_model.layers.0.mlp.gate_proj"].linear, nn.QuantizedLinear)
    # 40 inputs: the 64-wide quantization groups do not divide it.
    assert isinstance(modules["visual.blocks.0.mlp.linear_fc2"].linear, nn.Linear)
    assert np.isfinite(_Tiny.logits(model)).all()


@pytest.mark.parametrize("option", ["use_dora", "use_rslora"])
def test_an_adapter_with_an_option_that_is_not_implemented_is_a_load_error(tmp_path, option):
    _Tiny.write(tmp_path, adapter_config={option: True})
    with pytest.raises(ValueError, match=option):
        Ideogram46MagicPrompt._load_llm(tmp_path, tmp_path / "magic_prompt_lora", quantize=None)


def test_an_adapter_that_does_not_fit_the_text_encoder_is_a_load_error(tmp_path):
    adapter = _Tiny.write(tmp_path)
    key = "base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_A.weight"
    adapter[key] = mx.zeros((_Tiny.RANK, 7))
    mx.save_safetensors(str(tmp_path / "magic_prompt_lora" / "adapter_model.safetensors"), adapter)
    with pytest.raises(ValueError, match="does not fit"):
        Ideogram46MagicPrompt._load_llm(tmp_path, tmp_path / "magic_prompt_lora", quantize=None)


def test_an_adapter_whose_rank_is_not_the_configured_one_is_a_load_error(tmp_path):
    # The scale is lora_alpha / r: with another rank in the file it would be applied at the wrong strength.
    _Tiny.write(tmp_path, adapter_config={"r": _Tiny.RANK * 2})
    with pytest.raises(ValueError, match="its configuration says"):
        Ideogram46MagicPrompt._load_llm(tmp_path, tmp_path / "magic_prompt_lora", quantize=None)


class _Repository:
    @staticmethod
    def write(root: Path, without: tuple[str, ...] = ()) -> Path:
        # The files the rewrite reads, empty: enough for the resolver.
        names = ["text_encoder/config.json", "text_encoder/model.safetensors"]
        names += [f"magic_prompt_lora/{name}" for name in Ideogram46MagicPrompt.LORA_FILES]
        for name in names:
            if name not in without:
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).touch()
        return root

    @staticmethod
    def patch_hub(monkeypatch, snapshots: list[Path], downloaded: Path | None = None) -> list[dict]:
        from mflux.models.common.resolution.path_resolution import PathResolution
        from mflux.models.ideogram4_6.magic_prompt import magic_prompt

        downloads = []
        monkeypatch.setattr(PathResolution, "_cached_snapshots", lambda repo: snapshots)
        monkeypatch.setattr(
            magic_prompt, "snapshot_download", lambda **kwargs: downloads.append(kwargs) or str(downloaded)
        )
        return downloads


def test_a_local_copy_of_the_repository_is_read_and_a_saved_checkpoint_falls_back_to_the_cache(tmp_path, monkeypatch):
    from mflux.models.common.config import ModelConfig

    original = _Repository.write(tmp_path / "original")
    cached = _Repository.write(tmp_path / "cached")
    saved = tmp_path / "saved"
    (saved / "text_encoder").mkdir(parents=True)
    downloads = _Repository.patch_hub(monkeypatch, [cached])
    config = ModelConfig.ideogram4_6_dev()

    assert Ideogram46MagicPrompt.resolve_root(str(original), config) == original
    assert Ideogram46MagicPrompt.resolve_root(str(saved), config) == cached
    assert Ideogram46MagicPrompt.resolve_root(None, config) == cached
    assert downloads == []


@pytest.mark.parametrize(
    "absent",
    [
        tuple(f"magic_prompt_lora/{name}" for name in Ideogram46MagicPrompt.LORA_FILES),
        ("magic_prompt_lora/lm_head.safetensors",),
        ("magic_prompt_lora/system_prompts.json",),
        ("magic_prompt_lora/processor_config.json",),
        ("text_encoder/model.safetensors",),
    ],
)
def test_a_cached_snapshot_without_all_the_rewrite_files_is_downloaded_again(tmp_path, monkeypatch, capsys, absent):
    # Image generation alone caches text_encoder/ and no magic_prompt_lora/.
    from mflux.models.common.config import ModelConfig

    partial = _Repository.write(tmp_path / "partial", without=absent)
    complete = _Repository.write(tmp_path / "complete")
    downloads = _Repository.patch_hub(monkeypatch, [partial], downloaded=complete)
    config = ModelConfig.ideogram4_6_dev()

    assert Ideogram46MagicPrompt.resolve_root(None, config) == complete
    assert [download["repo_id"] for download in downloads] == [config.model_name]
    assert "magic_prompt_lora/*" in downloads[0]["allow_patterns"]
    assert "text_encoder/*.safetensors" in downloads[0]["allow_patterns"]
    assert "Downloading" in capsys.readouterr().out


def test_a_repository_that_does_not_ship_the_adapter_is_an_error_that_names_the_files(tmp_path, monkeypatch):
    from mflux.models.common.config import ModelConfig

    partial = _Repository.write(tmp_path / "partial", without=("magic_prompt_lora/adapter_model.safetensors",))
    _Repository.patch_hub(monkeypatch, [], downloaded=partial)

    with pytest.raises(FileNotFoundError, match="adapter_model.safetensors"):
        Ideogram46MagicPrompt.resolve_root(None, ModelConfig.ideogram4_6_dev())


def test_an_answer_that_fills_the_token_limit_is_an_error(monkeypatch):
    magic = object.__new__(Ideogram46MagicPrompt)
    magic.sampling = {"eos_token_id": [2, 3], "do_sample": False}

    class _Processor:
        tokenizer = None

        def apply_chat_template(self, messages, **kwargs):
            return "text"

        def __call__(self, **kwargs):
            return {"input_ids": np.array([[1, 2, 3]])}

    class _LLM:
        def generate(self, input_ids, **kwargs):
            assert kwargs["stop_token_ids"] == (2, 3)
            return [5] * kwargs["max_new_tokens"]

    magic.processor, magic.llm = _Processor(), _LLM()
    monkeypatch.setattr(Ideogram46MagicPrompt, "MAX_NEW_TOKENS", 8)
    with pytest.raises(RuntimeError, match="cut off"):
        magic._generate("system", "user", [], np.random.default_rng(0))


class _Commands:
    @staticmethod
    def parse(monkeypatch, module, argv):
        monkeypatch.setattr(sys, "argv", ["mflux", "--prompt", "a fox", *argv])
        return module.build_parser().parse_args()

    @staticmethod
    def fake_magic_prompt(monkeypatch, calls, missing=()):
        class _Magic:
            def __init__(self, **kwargs):
                calls.append(("load", kwargs))

            def expand(self, prompt, **kwargs):
                calls.append(("expand", prompt, kwargs))
                return type("Expansion", (), {"caption": '{"caption":1}', "brief": None, "missing": missing})()

        monkeypatch.setattr(ideogram4_6_magic_prompt, "Ideogram46MagicPrompt", _Magic)


class _Recorder:
    def __init__(self):
        self.calls = []

    def generate_image(self, **kwargs):
        self.calls.append(kwargs)


def test_without_the_option_nothing_is_loaded_and_the_prompt_goes_through(monkeypatch):
    calls = []
    _Commands.fake_magic_prompt(monkeypatch, calls)
    command = ideogram4_6_generate.Ideogram46Command
    args = _Commands.parse(monkeypatch, ideogram4_6_generate, ["--seed", "4"])

    caption = command.magic_prompt(args, "a fox")
    model = _Recorder()
    command.generate(model, args, 4, "a fox", caption)

    assert caption is None and calls == []
    assert model.calls[0]["prompt"] == "a fox" and model.calls[0]["original_prompt"] is None


def test_the_generate_command_rewrites_once_with_the_aspect_ratio_and_the_first_seed(monkeypatch):
    calls = []
    _Commands.fake_magic_prompt(monkeypatch, calls)
    command = ideogram4_6_generate.Ideogram46Command
    args = _Commands.parse(
        monkeypatch,
        ideogram4_6_generate,
        ["--magic-prompt", "--seed", "4", "9", "--width", "1280", "--height", "720", "-q", "8"],
    )

    caption = command.magic_prompt(args, "a fox")
    model = _Recorder()
    for seed in args.seed:
        command.generate(model, args, seed, "a fox", caption)

    assert calls[0] == ("load", {"model_path": None, "quantize": 8})
    assert calls[1] == ("expand", "a fox", {"aspect_ratio": "16:9", "reference_images": [], "seed": 4})
    assert len(calls) == 2
    assert [call["prompt"] for call in model.calls] == ['{"caption":1}'] * 2
    assert [call["original_prompt"] for call in model.calls] == ["a fox"] * 2


def test_the_edit_command_gives_the_rewrite_its_reference_images(monkeypatch, tmp_path):
    calls = []
    _Commands.fake_magic_prompt(monkeypatch, calls)
    reference = tmp_path / "reference.png"
    Image.new("RGB", (96, 64), "red").save(reference)
    command = ideogram4_6_edit_generate.Ideogram46EditCommand
    args = _Commands.parse(
        monkeypatch, ideogram4_6_edit_generate, ["--magic-prompt", "--seed", "2", "--image-paths", str(reference)]
    )

    caption = command.magic_prompt(args, "a fox")
    model = _Recorder()
    command.generate(model, args, 2, "a fox", caption)

    assert [image.size for image in calls[1][2]["reference_images"]] == [(96, 64)]
    assert calls[1][2]["seed"] == 2
    assert model.calls[0]["prompt"] == '{"caption":1}' and model.calls[0]["original_prompt"] == "a fox"


@pytest.mark.parametrize("module", [ideogram4_6_generate, ideogram4_6_edit_generate])
def test_a_size_the_model_rejects_stops_the_command_before_the_rewrite(monkeypatch, tmp_path, module):
    calls = []
    _Commands.fake_magic_prompt(monkeypatch, calls)
    reference = tmp_path / "reference.png"
    Image.new("RGB", (96, 64), "red").save(reference)
    images = ["--image-paths", str(reference)] if module is ideogram4_6_edit_generate else []
    argv = ["mflux", "--prompt", "a fox", "--magic-prompt", "--width", "1000", "--height", "1024", *images]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit):
        module.main()

    assert calls == []


def test_with_the_option_the_prompt_file_is_read_once_for_all_seeds(monkeypatch, tmp_path):
    calls = []
    _Commands.fake_magic_prompt(monkeypatch, calls)
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("a fox")
    model = _Recorder()

    def generate_image(**kwargs):
        model.calls.append(kwargs)
        prompt_file.write_text("a badger")
        return type("Image", (), {"save": lambda self, **kwargs: None})()

    model.generate_image = generate_image
    monkeypatch.setattr(ideogram4_6_generate.Ideogram46Command, "load", lambda args: model)
    monkeypatch.setattr(ideogram4_6_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    argv = ["mflux", "--prompt-file", str(prompt_file), "--magic-prompt", "--seed", "1", "2"]
    monkeypatch.setattr(sys, "argv", [*argv, "--output", str(tmp_path / "out.png")])

    ideogram4_6_generate.main()

    assert [call["original_prompt"] for call in model.calls] == ["a fox", "a fox"]
    assert len([call for call in calls if call[0] == "expand"]) == 1


@pytest.mark.parametrize("magic", [False, True])
def test_a_prompt_from_stdin_reaches_the_first_seed(monkeypatch, tmp_path, magic):
    # stdin can be read once: without the option the seed loop reads it, with it the rewrite does.
    import io

    calls = []
    _Commands.fake_magic_prompt(monkeypatch, calls)
    model = _Recorder()
    model.generate_image = lambda **kwargs: (
        model.calls.append(kwargs) or type("Image", (), {"save": lambda self, **kwargs: None})()
    )
    monkeypatch.setattr(ideogram4_6_generate.Ideogram46Command, "load", lambda args: model)
    monkeypatch.setattr(ideogram4_6_generate.CallbackManager, "register_callbacks", lambda **kwargs: None)
    monkeypatch.setattr(sys, "stdin", io.StringIO("a piped fox"))
    argv = ["mflux", "--prompt", "-", "--seed", "1", "--output", str(tmp_path / "out.png")]
    monkeypatch.setattr(sys, "argv", [*argv, "--magic-prompt"] if magic else argv)

    ideogram4_6_generate.main()

    assert len(model.calls) == 1
    if magic:
        assert (model.calls[0]["prompt"], model.calls[0]["original_prompt"]) == ('{"caption":1}', "a piped fox")
    else:
        assert (model.calls[0]["prompt"], model.calls[0]["original_prompt"]) == ("a piped fox", None)


def test_a_cached_text_encoder_without_a_shard_its_index_names_is_downloaded_again(tmp_path, monkeypatch):
    from mflux.models.common.config import ModelConfig

    partial = _Repository.write(tmp_path / "partial")
    index = {"weight_map": {"a": "model.safetensors", "b": "model-00002-of-00002.safetensors"}}
    (partial / "text_encoder" / "model.safetensors.index.json").write_text(json.dumps(index))
    complete = _Repository.write(tmp_path / "complete")
    downloads = _Repository.patch_hub(monkeypatch, [partial], downloaded=complete)

    assert Ideogram46MagicPrompt.resolve_root(None, ModelConfig.ideogram4_6_dev()) == complete
    assert len(downloads) == 1


def test_a_text_encoder_that_lacks_weights_is_a_load_error_not_random_weights(tmp_path):
    _Tiny.write(tmp_path)
    file = tmp_path / "text_encoder" / "model.safetensors"
    weights = {name: value for name, value in mx.load(str(file)).items() if "layers.1." not in name}
    mx.save_safetensors(str(file), weights)

    with pytest.raises(ValueError, match="lack 11 weights"):
        Ideogram46MagicPrompt._load_llm(tmp_path, tmp_path / "magic_prompt_lora", quantize=None)


@pytest.mark.parametrize("module", [ideogram4_6_generate, ideogram4_6_edit_generate])
def test_an_empty_prompt_from_stdin_ends_the_command_with_its_message(monkeypatch, tmp_path, capsys, module):
    import io

    calls = []
    _Commands.fake_magic_prompt(monkeypatch, calls)
    monkeypatch.setattr(module, "Ideogram46" if module is ideogram4_6_generate else "Ideogram46Edit", None)
    reference = tmp_path / "reference.png"
    Image.new("RGB", (512, 512), "red").save(reference)
    images = ["--image-paths", str(reference)] if module is ideogram4_6_edit_generate else []
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    monkeypatch.setattr(sys, "argv", ["mflux", "--prompt", "-", "--magic-prompt", "--seed", "1", *images])

    module.main()

    assert "No prompt provided via stdin" in capsys.readouterr().out
    assert calls == []


@pytest.mark.parametrize(
    ("caption", "edit", "missing"),
    [
        ("{}", False, ("compositional_deconstruction",)),
        ('{"instruction_caption":null}', False, ("compositional_deconstruction",)),
        ('{"instruction_caption":{}}', False, ("compositional_deconstruction",)),
        ("{}", True, ("instruction_caption",)),
        ('{"instruction_caption":null}', True, ("instruction_caption",)),
        ('{"compositional_deconstruction":{"background":"snow"}}', False, ("compositional_deconstruction.elements",)),
        ('{"compositional_deconstruction":{"background":"snow","elements":[]}}', False, ()),
        (
            '{"instruction_caption":{"high_level_instruction":"make it red"}}',
            True,
            (
                "instruction_caption.content_change_instructions",
                "instruction_caption.content_that_stay_the_same",
                "instruction_caption.style_change_instructions",
                "instruction_caption.style_that_stay_the_same",
            ),
        ),
    ],
)
def test_the_parts_a_caption_must_have_are_named_when_the_llm_leaves_them_out(caption, edit, missing):
    assert Ideogram46MagicPromptText.missing_parts(caption, edit=edit) == missing


def test_an_expansion_carries_the_missing_parts_of_its_caption():
    answers = iter(['{"prompt":"a brief"}', "{}"])
    prompts = {key: key for key in Ideogram46MagicPromptText.SYSTEM_PROMPT_KEYS}
    expansion = Ideogram46MagicPromptText.expand(lambda *_: next(answers), prompts, "a fox")
    assert expansion.caption == "{}" and expansion.missing == ("compositional_deconstruction",)


def test_a_text_to_image_answer_with_an_empty_instruction_caption_is_reported_not_raised():
    answers = iter(['{"prompt":"a brief"}', '{"instruction_caption":null}'])
    prompts = {key: key for key in Ideogram46MagicPromptText.SYSTEM_PROMPT_KEYS}
    expansion = Ideogram46MagicPromptText.expand(lambda *_: next(answers), prompts, "a fox")
    assert expansion.missing == ("compositional_deconstruction",)


@pytest.mark.parametrize(("missing", "warned"), [(("compositional_deconstruction",), True), ((), False)])
def test_the_command_warns_about_an_incomplete_caption(monkeypatch, capsys, missing, warned):
    _Commands.fake_magic_prompt(monkeypatch, [], missing=missing)
    args = _Commands.parse(monkeypatch, ideogram4_6_generate, ["--magic-prompt"])

    assert ideogram4_6_generate.Ideogram46Command.magic_prompt(args, "a fox") == '{"caption":1}'
    assert ("has no compositional_deconstruction" in capsys.readouterr().out) is warned


@pytest.mark.parametrize("module", [ideogram4_6_generate, ideogram4_6_edit_generate])
@pytest.mark.parametrize(("flag", "prompt"), [(["--magic-prompt"], "a fox"), ([], '{"caption":1}')])
def test_a_sidecar_of_a_rewritten_run_gives_the_rewrite_what_was_typed(monkeypatch, tmp_path, module, flag, prompt):
    # The sidecar's prompt is the caption. With the option it is rewritten from the typed text again,
    # without it the caption is replayed as it is.
    reference = tmp_path / "reference.png"
    Image.new("RGB", (512, 512), "red").save(reference)
    sidecar = tmp_path / "run.json"
    sidecar.write_text(json.dumps({"prompt": '{"caption":1}', "original_prompt": "a fox", "seed": 3}))
    images = ["--image-paths", str(reference)] if module is ideogram4_6_edit_generate else []
    monkeypatch.setattr(sys, "argv", ["mflux", "-C", str(sidecar), *flag, *images])

    assert module.build_parser().parse_args().prompt == prompt


def test_a_sidecar_without_a_typed_prompt_gives_the_rewrite_its_prompt(monkeypatch, tmp_path):
    sidecar = tmp_path / "run.json"
    sidecar.write_text(json.dumps({"prompt": "a fox", "seed": 3}))
    monkeypatch.setattr(sys, "argv", ["mflux", "-C", str(sidecar), "--magic-prompt"])

    assert ideogram4_6_generate.build_parser().parse_args().prompt == "a fox"


@pytest.mark.parametrize("module", [ideogram4_6_generate, ideogram4_6_edit_generate])
def test_a_model_path_that_cannot_load_stops_the_command_before_the_rewrite(monkeypatch, tmp_path, module):
    calls = []
    _Commands.fake_magic_prompt(monkeypatch, calls)
    reference = tmp_path / "reference.png"
    Image.new("RGB", (512, 512), "red").save(reference)
    images = ["--image-paths", str(reference)] if module is ideogram4_6_edit_generate else []
    missing = str(tmp_path / "nope" / "model")
    argv = ["mflux", "--prompt", "a fox", "--magic-prompt", "--model", missing, "--base-model", "ideogram-4.6-dev"]
    monkeypatch.setattr(sys, "argv", [*argv, *images])

    with pytest.raises(FileNotFoundError, match="Model not found"):
        module.main()

    assert calls == []


def test_the_cache_limit_is_set_before_the_rewrite_model_loads(monkeypatch):
    calls = []
    _Commands.fake_magic_prompt(monkeypatch, calls)
    monkeypatch.setattr(ideogram4_6_magic_prompt.mx, "set_cache_limit", lambda limit: calls.append(("limit", limit)))
    args = _Commands.parse(monkeypatch, ideogram4_6_generate, ["--magic-prompt", "--mlx-cache-limit-gb", "2"])

    ideogram4_6_generate.Ideogram46Command.magic_prompt(args, "a fox")

    assert [call[0] for call in calls] == ["limit", "load", "expand"] and calls[0][1] == 2 * 1000**3


@pytest.mark.parametrize(("tokens", "fits"), [(2048, True), (2049, False)])
def test_a_caption_longer_than_the_image_model_reads_is_an_error_of_the_rewrite(monkeypatch, tokens, fits):
    class _Processor:
        @staticmethod
        def tokenizer(text, add_special_tokens):
            assert text == "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n" and not add_special_tokens
            return {"input_ids": [0] * tokens}

    magic_prompt = object.__new__(Ideogram46MagicPrompt)
    magic_prompt.processor, magic_prompt.system_prompts = _Processor(), {}
    monkeypatch.setattr(
        Ideogram46MagicPromptText, "expand", lambda **_: Ideogram46Expansion(caption="{}", brief="a brief")
    )

    if fits:
        assert magic_prompt.expand("a fox").caption == "{}"
    else:
        with pytest.raises(RuntimeError, match="2049 tokens"):
            magic_prompt.expand("a fox")
