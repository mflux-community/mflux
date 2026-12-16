import json
import random
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import PIL.Image
import pytest
from mlx import nn
from mlx.utils import tree_flatten

from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear
from mflux.models.common.lora.mapping.lora_loader import LoRALoader
from mflux.models.common.training.dataset.batch import DataItem
from mflux.models.common.training.runner import TrainingRunner
from mflux.models.common.training.state.training_spec import LoraTargetSpec, TrainingLoopSpec, TrainingSpec
from mflux.models.common.training.trainer import TrainingTrainer
from mflux.models.flux3.latent_creator.flux3_latent_creator import Flux3LatentCreator
from mflux.models.flux3.training_adapter import flux3_training_adapter as adapter_module
from mflux.models.flux3.weights.flux3_lora_mapping import Flux3LoRAMapping
from tests.training.helpers.flux3_tiny import Flux3Tiny, Flux3TinyEncoders, Flux3TinyKlein, Flux3TinyRun

Flux3TrainingAdapter = adapter_module.Flux3TrainingAdapter


class _Adapter:
    @staticmethod
    def create(monkeypatch, *, model_config: ModelConfig | None = None, quantize: int | None = None):
        monkeypatch.setattr(adapter_module, "Flux3Klein", Flux3TinyKlein)
        Flux3TinyEncoders.install(monkeypatch)
        return Flux3TrainingAdapter(
            model_config=model_config or ModelConfig.flux3_image_klein_base(), quantize=quantize
        )

    @staticmethod
    def spec(*, timestep_type=None, targets=None, quantize=None, preview_prompts=None) -> SimpleNamespace:
        return SimpleNamespace(
            model="flux3-image-klein-base",
            steps=4,
            guidance=4.0,
            quantize=quantize,
            training_loop=TrainingLoopSpec(num_epochs=1, batch_size=1, timestep_type=timestep_type),
            lora_layers=SimpleNamespace(targets=targets or []),
            monitoring=None if preview_prompts is None else SimpleNamespace(preview_prompts=preview_prompts),
        )

    @staticmethod
    def trainable_keys(model: nn.Module) -> list[str]:
        return [key for key, _ in tree_flatten(model.trainable_parameters())]

    @staticmethod
    def cond(inputs: dict) -> dict:
        return {
            "prompt_embeds": inputs["encoder_hidden_states"],
            "text_ids": inputs["txt_ids"],
            "img_ids": inputs["img_ids"],
        }

    @staticmethod
    def loras_by_name(transformer: nn.Module) -> dict[str, LoRALinear]:
        return {name: module for name, module in transformer.named_modules() if isinstance(module, LoRALinear)}


class _Lora:
    # Decimal alphas on non-power-of-two ranks (scales 1.3 / 3 and 0.3 / 5, which fp32 cannot hold exactly),
    # plus global targets, including the one BFL stores half-swapped.
    @staticmethod
    def targets() -> list[LoraTargetSpec]:
        return [
            *Flux3Tiny.targets(
                num_layers=1, num_single_layers=2, mode_rank=3, mode_alpha=1.3, single_rank=5, single_alpha=0.3
            ),
            LoraTargetSpec(module_path="norm_out.linear", rank=2, alpha=3.0),
            LoraTargetSpec(module_path="context_embedder", rank=2),
            LoraTargetSpec(module_path="x_embedders.image", rank=2),
            LoraTargetSpec(module_path="single_stream_modulations.image.linear", rank=2),
        ]

    @staticmethod
    def trained(monkeypatch):
        adapter = _Adapter.create(monkeypatch)
        Flux3Tiny.inject(adapter.transformer(), _Lora.targets(), b_seed=20)
        return adapter


class _ExtremeRng:
    def __init__(self, low: bool):
        self.low = low

    def gauss(self, mu: float, sigma: float) -> float:  # noqa: ARG002
        return -60.0 if self.low else 60.0

    def random(self) -> float:
        return 0.0 if self.low else 1.0 - 2**-53


class _NeverConstructed:
    def __init__(self, **kwargs):  # noqa: ARG002
        raise AssertionError("the FLUX 3 model must not be constructed")


@pytest.mark.fast
def test_trainer_loss_is_the_flow_matching_velocity_error(monkeypatch):
    adapter = _Adapter.create(monkeypatch)
    spec = _Adapter.spec()
    base_config = adapter.create_config(spec, width=48, height=32)
    inputs = Flux3Tiny.inputs(height=2, width=3)
    item = DataItem(
        data_id=0,
        prompt="a caption",
        image_path="image.png",
        clean_latents=inputs["hidden_states"],
        cond=_Adapter.cond(inputs),
        width=48,
        height=32,
    )
    seen = {}
    predict_noise = adapter.predict_noise

    def spy(**kwargs):
        velocity = predict_noise(**kwargs)
        seen.update(kwargs, velocity=velocity)
        return velocity

    monkeypatch.setattr(adapter, "predict_noise", spy)
    loss = TrainingTrainer._single_example_loss(adapter, spec, base_config, item, random.Random(5))

    sigma = float(seen["sigmas"][seen["t"]])
    clean = np.array(item.clean_latents)
    noise = (np.array(seen["latents_t"]) - (1 - sigma) * clean) / sigma
    expected = np.mean((np.array(seen["velocity"]) - (noise - clean)) ** 2)
    assert float(loss) == pytest.approx(float(expected), rel=1e-4)


@pytest.mark.fast
def test_predict_noise_feeds_sigma_as_the_timestep(monkeypatch):
    adapter = _Adapter.create(monkeypatch)
    calls = []

    def transformer(**kwargs):
        calls.append(kwargs)
        return mx.ones_like(kwargs["hidden_states"]).astype(mx.bfloat16)

    adapter._flux3.transformer = transformer
    inputs = Flux3Tiny.inputs(height=2, width=3)
    sigmas = mx.array([0.625], dtype=mx.float32)

    velocity = adapter.predict_noise(
        t=0, latents_t=inputs["hidden_states"], sigmas=sigmas, cond=_Adapter.cond(inputs), config=None
    )

    call = calls[-1]
    assert set(call) == {"hidden_states", "img_ids", "encoder_hidden_states", "txt_ids", "timestep"}
    assert call["timestep"].shape == (1,)
    assert float(call["timestep"][0]) == 0.625
    assert velocity.dtype == mx.float32


@pytest.mark.fast
@pytest.mark.parametrize(
    "timestep_type,median",
    [(None, 0.5), ("sigmoid", 0.5), ("shift", 0.874), ("uniform", 0.5)],
)
def test_sigma_distributions(monkeypatch, timestep_type, median):
    adapter = _Adapter.create(monkeypatch)
    adapter.create_config(_Adapter.spec(timestep_type=timestep_type), width=48, height=32)
    rng = random.Random(1337)

    sigmas = [adapter.sample_sigma(rng=rng, image_seq_len=6) for _ in range(20_000)]

    assert float(np.median(sigmas)) == pytest.approx(median, abs=0.02)
    assert all(Flux3TrainingAdapter.SIGMA_MIN <= sigma <= Flux3TrainingAdapter.SIGMA_MAX for sigma in sigmas)
    assert all(Flux3TrainingAdapter._bfloat16(sigma) == sigma for sigma in sigmas)


@pytest.mark.fast
@pytest.mark.parametrize("timestep_type", [None, "shift", "uniform"])
def test_sigma_boundary_draws_land_on_representable_bounds(monkeypatch, timestep_type):
    adapter = _Adapter.create(monkeypatch)
    adapter.create_config(_Adapter.spec(timestep_type=timestep_type), width=48, height=32)

    low = adapter.sample_sigma(rng=_ExtremeRng(low=True), image_seq_len=6)
    high = adapter.sample_sigma(rng=_ExtremeRng(low=False), image_seq_len=6)

    assert low == Flux3TrainingAdapter.SIGMA_MIN == 0.001007080078125
    assert high == 1.0
    assert Flux3TrainingAdapter._bfloat16(Flux3TrainingAdapter.SIGMA_MIN) == Flux3TrainingAdapter.SIGMA_MIN
    assert Flux3TrainingAdapter._bfloat16(0.001) < 0.001


@pytest.mark.fast
def test_bfloat16_rounding_matches_mlx():
    rng = random.Random(9)
    values = [0.001, 0.5, 1.0, Flux3TrainingAdapter.SIGMA_MIN] + [rng.random() for _ in range(2000)]
    expected = mx.array(values, dtype=mx.float32).astype(mx.bfloat16).astype(mx.float32).tolist()
    assert [Flux3TrainingAdapter._bfloat16(value) for value in values] == expected


@pytest.mark.fast
def test_distilled_is_refused_before_any_model_is_constructed(monkeypatch):
    monkeypatch.setattr(adapter_module, "Flux3Klein", _NeverConstructed)

    with pytest.raises(ValueError, match="needs the Base checkpoint"):
        Flux3TrainingAdapter.validate_spec(_Adapter.spec(), ModelConfig.flux3_image_klein())
    with pytest.raises(ValueError, match="needs the Base checkpoint"):
        Flux3TrainingAdapter(model_config=ModelConfig.flux3_image_klein(), quantize=None)


@pytest.mark.fast
def test_unknown_timestep_type_and_unsupported_bits_are_refused(monkeypatch):
    base = ModelConfig.flux3_image_klein_base()
    with pytest.raises(ValueError, match="timestep_type"):
        Flux3TrainingAdapter.validate_spec(_Adapter.spec(timestep_type="content"), base)
    for bits in (2, 6, 16):
        with pytest.raises(ValueError, match=f"{bits}-bit"):
            Flux3TrainingAdapter.validate_spec(_Adapter.spec(quantize=bits), base)
    # A pre-quantized model reports its own width once loaded.
    with pytest.raises(ValueError, match="5-bit"):
        _Adapter.create(monkeypatch, quantize=5)
    Flux3TrainingAdapter.validate_spec(_Adapter.spec(timestep_type="shift", quantize=8), base)


@pytest.mark.fast
def test_only_lora_matrices_are_trainable(monkeypatch):
    adapter = _Adapter.create(monkeypatch)
    targets = Flux3Tiny.targets(num_layers=1, num_single_layers=2)
    Flux3Tiny.inject(adapter.transformer(), targets)

    adapter.freeze_base()
    TrainingTrainer._unfreeze_lora_layers(adapter.transformer())

    keys = _Adapter.trainable_keys(adapter.model())
    assert all(key.endswith((".lora_A", ".lora_B")) for key in keys)
    assert len(keys) == (1 + 1 + 2) * len(Flux3Tiny.PARTS) * 2


@pytest.mark.fast
def test_blanket_unfreeze_would_expose_quantized_weights():
    # Guards the freezing assumption: QuantizedLinear freezes itself but does not override unfreeze, and MLX has
    # no gradient with respect to quantized weights.
    model = nn.Module()
    model.layer = LoRALinear.from_linear(nn.QuantizedLinear.from_linear(nn.Linear(128, 128), group_size=64, bits=8))
    model.freeze()
    model.layer.unfreeze(keys=["lora_A", "lora_B"], strict=False)
    assert sorted(_Adapter.trainable_keys(model)) == ["layer.lora_A", "layer.lora_B"]

    model.unfreeze()

    assert "layer.linear.weight" in _Adapter.trainable_keys(model)
    with pytest.raises((RuntimeError, ValueError), match="quantized"):
        _, grads = nn.value_and_grad(model, lambda m, x: m.layer(x).sum())(model, mx.ones((1, 128)))
        mx.eval(grads)


@pytest.mark.fast
def test_prompt_cache_never_joins_the_trainable_parameters(monkeypatch, tmp_path):
    adapter = _Adapter.create(monkeypatch)
    model = adapter.model()
    Flux3Tiny.inject(adapter.transformer(), Flux3Tiny.targets(num_layers=1, num_single_layers=2))
    adapter.freeze_base()
    TrainingTrainer._unfreeze_lora_layers(adapter.transformer())
    adapter.create_config(_Adapter.spec(), width=48, height=32)
    image_path = tmp_path / "image.png"
    PIL.Image.new("RGB", (48, 32), (10, 120, 200)).save(image_path)

    clean_latents, cond = adapter.encode_data(data_id=0, image_path=image_path, prompt="a caption", width=48, height=32)
    assert model.prompt_cache == {}
    assert clean_latents.dtype == mx.float32
    assert clean_latents.shape == (1, 6, Flux3Tiny.IN_CHANNELS)
    assert mx.array_equal(cond["img_ids"], Flux3LatentCreator.prepare_ids(2, 3)).item()

    adapter.generate_preview_image(seed=1, prompt="a preview", width=48, height=32, steps=2)
    assert model.prompt_cache == {}

    model._fail_generation = True
    with pytest.raises(RuntimeError, match="preview generation failed"):
        adapter.generate_preview_image(seed=1, prompt="another preview", width=48, height=32, steps=2)
    assert model.prompt_cache == {}
    assert not any(key.startswith("prompt_cache") for key in _Adapter.trainable_keys(model))


@pytest.mark.fast
def test_prompt_cache_hazard_control(monkeypatch):
    # Why the cache stays empty during training: MLX leaves FLUX 3's tuple entries out of the parameters,
    # but list and dict entries would be trained and weight-decayed.
    adapter = _Adapter.create(monkeypatch)
    model = adapter.model()
    adapter.freeze_base()
    arrays = (mx.zeros((1, 3, Flux3Tiny.JOINT_DIM)), mx.zeros((3, 4)))

    model.prompt_cache = {"tuple": arrays}
    assert _Adapter.trainable_keys(model) == []

    model.prompt_cache = {"list": list(arrays), "dict": {"tokens": arrays[0]}}
    assert sorted(_Adapter.trainable_keys(model)) == [
        "prompt_cache.dict.tokens",
        "prompt_cache.list.0",
        "prompt_cache.list.1",
    ]


@pytest.mark.fast
@pytest.mark.parametrize(
    ("guidance_config", "expected_guidance"),
    [({}, 3.5), ({"guidance": None}, 3.5), ({"guidance": 0.0}, 0.0), ({"guidance": 4.0}, 4.0)],
)
def test_released_text_encoder_leaves_previews_working(monkeypatch, tmp_path, guidance_config, expected_guidance):
    adapter = _Adapter.create(monkeypatch)
    model = adapter.model()
    config_path = Flux3TinyRun.write_config(tmp_path, model="flux3-klein-base")
    config = json.loads(Path(config_path).read_text())
    config.pop("guidance")
    config.update(guidance_config)
    config["monitoring"] = {"generate_image_frequency": 1}
    (tmp_path / "data" / "preview.txt").write_text("a fox in fresh snow")
    spec = TrainingSpec.from_conf(config, config_path, create_output_dir=False)
    adapter.create_config(spec, width=48, height=32)

    assert adapter.release_text_encoder(spec) is True

    assert model.text_encoder is None
    assert not any(key.startswith("text_encoder") for key, _ in tree_flatten(model.parameters()))
    adapter.freeze_base()
    image = adapter.generate_preview_image(seed=1, prompt="a fox in fresh snow", width=48, height=32, steps=2)
    assert image.size == (48, 32)
    assert model._generate_calls[-1]["guidance"] == expected_guidance
    assert model.prompt_cache == {}
    with pytest.raises(ValueError, match="not encoded before the text encoder was released"):
        adapter.generate_preview_image(seed=1, prompt="an unseen prompt", width=48, height=32, steps=2)


@pytest.mark.fast
def test_release_without_previews_encodes_nothing(monkeypatch):
    adapter = _Adapter.create(monkeypatch)
    encoded = []
    monkeypatch.setattr(adapter, "_encode_prompt", encoded.append)

    assert adapter.release_text_encoder(_Adapter.spec()) is True

    assert encoded == []
    assert adapter.model().text_encoder is None


@pytest.mark.fast
def test_zero_lora_training_forward_equals_inference(monkeypatch):
    Flux3Tiny.use_float32(monkeypatch)
    adapter = _Adapter.create(monkeypatch)
    inputs = Flux3Tiny.inputs(height=2, width=3)
    expected = adapter.transformer()(**inputs)

    Flux3Tiny.inject(adapter.transformer(), Flux3Tiny.targets(num_layers=1, num_single_layers=2))
    adapter.set_gradient_checkpointing(True)
    actual = adapter.predict_noise(
        t=0, latents_t=inputs["hidden_states"], sigmas=inputs["timestep"], cond=_Adapter.cond(inputs), config=None
    )

    assert mx.array_equal(actual, expected.astype(mx.float32)).item()


@pytest.mark.fast
def test_save_then_resume_load_restores_outputs_and_scales(monkeypatch, tmp_path):
    Flux3Tiny.use_float32(monkeypatch)
    trained = _Lora.trained(monkeypatch)
    path = tmp_path / "adapter.safetensors"

    trained.save_lora_adapter(path=path, training_spec=_Adapter.spec(targets=_Lora.targets()))

    weights = mx.load(str(path))
    assert all(key.startswith("diffusion_model.") for key in weights)
    assert all(key.endswith((".lora_A.weight", ".lora_B.weight", ".alpha")) for key in weights)
    # The portable fp32 alpha, which ComfyUI and the generic loader read.
    assert float(weights["diffusion_model.content_mode_blocks.image.0.q_proj.alpha"].item()) == float(np.float32(1.3))
    assert float(weights["diffusion_model.single_blocks.1.mlp_in.alpha"].item()) == float(np.float32(0.3))
    assert float(weights["diffusion_model.final_layer.image.adaLN_modulation.1.alpha"].item()) == 3.0

    resumed = _Adapter.create(monkeypatch)
    resumed.load_lora_adapter(path=path)

    inputs = Flux3Tiny.inputs(height=2, width=3)
    assert mx.array_equal(resumed.transformer()(**inputs), trained.transformer()(**inputs)).item()
    trained_loras = _Adapter.loras_by_name(trained.transformer())
    resumed_loras = _Adapter.loras_by_name(resumed.transformer())
    assert resumed_loras.keys() == trained_loras.keys()
    for name, lora in trained_loras.items():
        assert resumed_loras[name].scale == lora.scale, name
        assert resumed_loras[name]._mflux_lora_role == "train"
        assert mx.array_equal(resumed_loras[name].lora_A, lora.lora_A).item(), name
        assert mx.array_equal(resumed_loras[name].lora_B, lora.lora_B).item(), name


@pytest.mark.fast
def test_resume_without_exact_scale_metadata_falls_back_to_alpha_over_rank(monkeypatch, tmp_path):
    # Files from other tools, or saved before the exact scales were recorded, carry only the fp32 alpha.
    trained = _Lora.trained(monkeypatch)
    saved = tmp_path / "adapter.safetensors"
    trained.save_lora_adapter(path=saved, training_spec=_Adapter.spec(targets=_Lora.targets()))
    weights = mx.load(str(saved))
    portable = tmp_path / "portable.safetensors"
    mx.save_safetensors(str(portable), weights)

    resumed = _Adapter.create(monkeypatch)
    resumed.load_lora_adapter(path=portable)

    lora = _Adapter.loras_by_name(resumed.transformer())["mode_blocks.image.0.attn.to_q"]
    alpha = float(weights["diffusion_model.content_mode_blocks.image.0.q_proj.alpha"].item())
    assert lora.scale == alpha / 3


@pytest.mark.fast
def test_saved_file_loads_through_the_generic_flux3_mapping(monkeypatch, tmp_path, capsys):
    Flux3Tiny.use_float32(monkeypatch)
    trained = _Lora.trained(monkeypatch)
    path = tmp_path / "adapter.safetensors"
    trained.save_lora_adapter(path=path, training_spec=_Adapter.spec(targets=_Lora.targets()))
    module_count = len(Flux3Tiny.loras(trained.transformer()))
    inputs = Flux3Tiny.inputs(height=2, width=3)

    for flow_map in (False, True):
        transformer = Flux3Tiny.transformer(flow_map=flow_map)
        capsys.readouterr()
        LoRALoader.load_and_apply_lora(
            lora_mapping=Flux3LoRAMapping.get_mapping(),
            transformer=transformer,
            lora_paths=[str(path)],
            lora_scales=[1.0],
            bake_lora=False,
        )
        printed = capsys.readouterr().out
        assert f"Applied to {module_count} layers" in printed, printed
        assert "unmatched keys" not in printed, printed
        if not flow_map:
            # Same base weights: the generic loader folds alpha / rank into B, so outputs match to rounding.
            assert mx.allclose(transformer(**inputs), trained.transformer()(**inputs), rtol=1e-5, atol=1e-6).item()


@pytest.mark.fast
@pytest.mark.parametrize(
    "model,timestep_type,timestep_options,message",
    [
        ("flux3-image-klein", "sigmoid", {}, "needs the Base checkpoint"),
        ("flux3-image-klein-base", "content", {}, "timestep_type"),
        ("flux3-image-klein-base", "shift", {"timestep_low": 1}, "Remove timestep_low"),
        ("flux3-image-klein-base", "uniform", {"timestep_high": 2}, "Remove timestep_low"),
    ],
)
def test_runner_refuses_bad_flux3_configs_before_constructing_a_model(
    tmp_path, monkeypatch, model, timestep_type, timestep_options, message
):
    monkeypatch.setattr(adapter_module, "Flux3Klein", _NeverConstructed)
    config_path = Path(Flux3TinyRun.write_config(tmp_path, model=model, timestep_type=timestep_type))
    config = json.loads(config_path.read_text())
    config["training_loop"].update(timestep_options)
    config_path.write_text(json.dumps(config))

    with pytest.raises(ValueError, match=message):
        TrainingRunner.train(config_path=str(config_path), resume_path=None)
