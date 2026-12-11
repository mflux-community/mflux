# CLIs hard-wired to one model must honour or reject --model, never silently ignore it.
# Regression tests for the bug where mflux-generate-krea2 --model dev still constructed
# krea/Krea-2-Turbo without a word of warning (same story on the z-image-turbo and both
# ernie CLIs). Each single-model CLI now routes --model through
# ConfigResolution.resolve_restricted: builtin registry names must be an alias of the
# CLI's own model, while paths and HuggingFace repo ids (which parse_args marks by
# setting model_path) load weights from the path and take their config from the family:
# --base-model names the entry, a family alias in the name selects it (#694), and any
# other name keeps the CLI's own config.

import sys
from types import SimpleNamespace

import pytest

from mflux.models.boogu.cli import boogu_image_generate
from mflux.models.common.config.model_config import AVAILABLE_MODELS
from mflux.models.common.resolution.config_resolution import ConfigResolution
from mflux.models.dreamlite.cli import dreamlite_edit_generate, dreamlite_generate
from mflux.models.ernie_image.cli import ernie_image_generate, ernie_image_turbo_generate
from mflux.models.fibo2.cli import fibo2_edit_generate, fibo2_generate
from mflux.models.flux2.cli import flux2_edit_generate, flux2_generate
from mflux.models.flux3.cli import flux3_edit_generate, flux3_generate
from mflux.models.ideogram4.cli import ideogram4_generate
from mflux.models.ideogram4_6.cli import ideogram4_6_edit_generate, ideogram4_6_generate
from mflux.models.iris.cli import iris_generate
from mflux.models.krea2.cli import krea2_controlnet_generate, krea2_generate
from mflux.models.lens.cli import lens_generate
from mflux.models.moss_image.cli import moss_image_generate
from mflux.models.qwen.cli import qwen_image_edit_generate, qwen_image_generate
from mflux.models.qwen21.cli import qwen21_controlnet_generate, qwen21_edit_generate, qwen21_generate
from mflux.models.sensenova.cli import sensenova_generate
from mflux.models.z_image.cli import z_image_generate, z_image_turbo_generate
from mflux.utils.exceptions import ModelConfigError

# (CLI module, registry key, a foreign model that must be rejected, the CLI's
# extra_keys, extra argv its parser requires beyond --prompt).
CLI_MODELS = [
    (krea2_generate, "krea-2", "dev", (), ()),
    (
        krea2_controlnet_generate,
        "krea-2-controlnet-depth",
        "krea-2",
        (),
        ("--depth-image-path", "depth.png"),
    ),
    (z_image_turbo_generate, "z-image-turbo", "dev", (), ()),
    (ernie_image_generate, "ernie-image", "ernie-image-turbo", (), ()),
    (ernie_image_turbo_generate, "ernie-image-turbo", "ernie-image", (), ()),
    (lens_generate, "lens-turbo", "dev", (), ()),
    (boogu_image_generate, "boogu-image-turbo", "dev", (), ()),
    (moss_image_generate, "moss-image-sft", "dev", moss_image_generate.FAMILY_MODELS, ()),
    (sensenova_generate, "sensenova-u1.5", "dev", (), ()),
    # Mobile is the same network, so it runs in both DreamLite commands
    (dreamlite_generate, "dreamlite", "dev", dreamlite_generate.FAMILY_MODELS, ()),
    (
        dreamlite_edit_generate,
        "dreamlite",
        "fibo2",
        dreamlite_generate.FAMILY_MODELS,
        ("--image-paths", "ref.png"),
    ),
    (ideogram4_generate, "ideogram-4-fp8", "dev", (), ()),
    # Ideogram 4 and 4.6 are different networks: each command rejects the other's names
    (ideogram4_6_generate, "ideogram-4.6-dev", "ideogram4", (), ()),
    (ideogram4_6_edit_generate, "ideogram-4.6-dev", "ideogram-4-fp8", (), ("--image-paths", "ref.png")),
    (z_image_generate, "z-image", "dev", z_image_generate.FAMILY_MODELS, ()),
    (flux2_generate, "flux2-klein-4b", "dev", flux2_generate.FAMILY_MODELS, ()),
    (
        flux2_edit_generate,
        "flux2-klein-4b",
        "qwen-image",
        flux2_edit_generate.FAMILY_MODELS,
        ("--image-paths", "ref.png"),
    ),
    (flux3_generate, "flux3-image-klein", "dev", flux3_generate.FAMILY_MODELS, ()),
    (
        flux3_edit_generate,
        "flux3-image-klein",
        "flux2-klein-4b",
        flux3_edit_generate.FAMILY_MODELS,
        ("--image-paths", "ref.png"),
    ),
    (iris_generate, "iris-3b", "dev", iris_generate.FAMILY_MODELS, ()),
    (qwen21_generate, "qwen-image-2.1", "dev", qwen21_generate.FAMILY_MODELS, ()),
    (qwen21_edit_generate, "qwen-image-2.1", "dev", qwen21_edit_generate.FAMILY_MODELS, ()),
    (
        qwen21_controlnet_generate,
        "qwen-image-2.1-controlnet-union",
        "z-image-controlnet",
        qwen21_controlnet_generate.FAMILY_MODELS,
        (),
    ),
    (qwen_image_generate, "qwen-image", "dev", (), ()),
    (qwen_image_edit_generate, "qwen-image-edit", "qwen-image", (), ("--image-paths", "ref.png")),
    # Edit Turbo runs in both FIBO 2 commands; FIBO 1 runs in neither
    (fibo2_generate, "fibo2", "fibo", fibo2_generate.FAMILY_MODELS, ()),
    (fibo2_edit_generate, "fibo2", "fibo-edit", fibo2_generate.FAMILY_MODELS, ("--image-paths", "ref.png")),
]


@pytest.mark.fast
class TestRestrictedModelConfig:
    # The CLI's own parser derives model_path from --model, so these tests go through
    # build_parser().parse_args() rather than constructing argument combinations no CLI
    # can produce.
    @staticmethod
    def _resolve_via_parser(
        monkeypatch, module, registry_key, extra_argv=(), extra_keys=(), base_argv=(), base_model=None
    ):
        model_argv = list(extra_argv)
        if base_model is not None:
            model_argv += ["--base-model", base_model]
        monkeypatch.setattr(sys, "argv", ["prog", "--prompt", "test", *model_argv, *base_argv])
        args = module.build_parser().parse_args()
        return ConfigResolution.resolve_restricted(
            args.model, registry_key, model_path=args.model_path, extra_keys=extra_keys, base_model=args.base_model
        )

    @pytest.mark.parametrize(
        "module,registry_key,foreign,extra_keys,base_argv", CLI_MODELS, ids=lambda v: getattr(v, "__name__", v)
    )
    def test_omitted_model_returns_registry_entry(
        self, monkeypatch, module, registry_key, foreign, extra_keys, base_argv
    ):
        config = self._resolve_via_parser(monkeypatch, module, registry_key, extra_keys=extra_keys, base_argv=base_argv)
        assert config is AVAILABLE_MODELS[registry_key]

    @pytest.mark.parametrize(
        "module,registry_key,foreign,extra_keys,base_argv", CLI_MODELS, ids=lambda v: getattr(v, "__name__", v)
    )
    def test_all_aliases_accepted(self, monkeypatch, module, registry_key, foreign, extra_keys, base_argv):
        expected = AVAILABLE_MODELS[registry_key]
        for alias in expected.aliases:
            config = self._resolve_via_parser(
                monkeypatch, module, registry_key, ["--model", alias], extra_keys=extra_keys, base_argv=base_argv
            )
            assert config is expected

    @pytest.mark.parametrize(
        "module,registry_key,foreign,extra_keys,base_argv", CLI_MODELS, ids=lambda v: getattr(v, "__name__", v)
    )
    def test_foreign_model_rejected(self, monkeypatch, module, registry_key, foreign, extra_keys, base_argv):
        with pytest.raises(ModelConfigError, match="only accepts the aliases"):
            self._resolve_via_parser(
                monkeypatch, module, registry_key, ["--model", foreign], extra_keys=extra_keys, base_argv=base_argv
            )

    @pytest.mark.parametrize(
        "module,registry_key,foreign,extra_keys,base_argv",
        [m for m in CLI_MODELS if m[3]],
        ids=lambda v: getattr(v, "__name__", v),
    )
    def test_family_siblings_accepted(self, monkeypatch, module, registry_key, foreign, extra_keys, base_argv):
        # Every sibling the CLI declares resolves to its own registry entry, not the
        # default's, so a klein-9b run really configures the 9B transformer.
        for key in extra_keys:
            config = self._resolve_via_parser(
                monkeypatch, module, registry_key, ["--model", key], extra_keys=extra_keys, base_argv=base_argv
            )
            assert config is AVAILABLE_MODELS[key]

    def test_flux2_family_covers_every_flux2_registry_entry(self):
        # The family tuples are registry-derived; this pins that derivation against a
        # future variant registered under a different naming scheme.
        flux2_keys = {key for key in AVAILABLE_MODELS if key.startswith("flux2-")}
        assert set(flux2_generate.FAMILY_MODELS) | {"flux2-klein-4b"} == flux2_keys
        assert set(flux2_edit_generate.FAMILY_MODELS) | {"flux2-klein-4b"} == flux2_keys

    def test_flux3_family_covers_every_flux3_registry_entry(self):
        flux3_keys = {key for key in AVAILABLE_MODELS if key.startswith("flux3-")}
        assert set(flux3_generate.FAMILY_MODELS) | {"flux3-image-klein"} == flux3_keys
        assert set(flux3_edit_generate.FAMILY_MODELS) | {"flux3-image-klein"} == flux3_keys
        assert flux3_generate.FAMILY_MODELS == ("flux3-image-klein-base",)

    def test_iris_family_covers_every_iris_registry_entry(self):
        iris_keys = {key for key in AVAILABLE_MODELS if key.startswith("iris-")}
        assert set(iris_generate.FAMILY_MODELS) | {"iris-3b"} == iris_keys
        assert iris_generate.FAMILY_MODELS == ("iris-3b-base",)

    def test_moss_family_covers_every_moss_registry_entry(self):
        moss_keys = {key for key in AVAILABLE_MODELS if key.startswith("moss-")}
        assert set(moss_image_generate.FAMILY_MODELS) | {"moss-image-sft"} == moss_keys
        assert moss_image_generate.FAMILY_MODELS == ("moss-image-base",)

    @pytest.mark.parametrize(
        ("path", "key"),
        [
            # The folder mflux-save names after the repo, a short name, and names that carry no family alias.
            ("~/models/MOSS-Image-Base-mflux-q8", "moss-image-base"),
            ("~/models/moss-base-q4", "moss-image-base"),
            ("~/models/MOSS-Image-SFT-mflux-q8", "moss-image-sft"),
            ("~/models/moss-image-q4", "moss-image-sft"),
            ("~/models/my-finetune", "moss-image-sft"),
        ],
    )
    def test_moss_checkpoint_name_selects_the_family_entry(self, monkeypatch, path, key):
        config = self._resolve_via_parser(
            monkeypatch,
            moss_image_generate,
            "moss-image-sft",
            ["--model", path],
            extra_keys=moss_image_generate.FAMILY_MODELS,
        )
        assert config is AVAILABLE_MODELS[key]

    def test_z_image_cli_rejects_the_controlnet_sibling(self, monkeypatch):
        # The base CLI runs z-image and z-image-turbo; the ControlNet entry has its own
        # command and needs a control image, so its alias must not slip in here.
        with pytest.raises(ModelConfigError, match="only accepts the aliases"):
            self._resolve_via_parser(
                monkeypatch,
                z_image_generate,
                "z-image",
                ["--model", "z-image-controlnet"],
                extra_keys=z_image_generate.FAMILY_MODELS,
            )

    def test_krea2_raw_rejected_by_krea2_cli(self, monkeypatch):
        # Same architecture, but the generate CLI runs the Turbo checkpoint only; Raw is
        # the training base and must not be silently swapped for Turbo.
        with pytest.raises(ModelConfigError, match="only accepts the aliases"):
            self._resolve_via_parser(monkeypatch, krea2_generate, "krea-2", ["--model", "krea-2-raw"])

    def test_qwen21_controlnet_cli_rejects_turbo(self, monkeypatch):
        # alibaba-pai trained the ControlNet branch with the base model, not with the distilled Turbo.
        with pytest.raises(ModelConfigError, match="only accepts the aliases"):
            self._resolve_via_parser(
                monkeypatch,
                qwen21_controlnet_generate,
                "qwen-image-2.1-controlnet-union",
                ["--model", "qwen-image-2.1-turbo"],
            )

    def test_z_image_controlnet_alias_rejected_despite_shared_repo_id(self, monkeypatch):
        # z-image-turbo and its ControlNet share model_name "Tongyi-MAI/Z-Image-Turbo";
        # identity comparison keeps the ControlNet alias out of the plain turbo CLI.
        assert (
            AVAILABLE_MODELS["z-image-turbo"].model_name
            == AVAILABLE_MODELS["z-image-turbo-controlnet-union-2.1"].model_name
        )
        with pytest.raises(ModelConfigError, match="only accepts the aliases"):
            self._resolve_via_parser(
                monkeypatch, z_image_turbo_generate, "z-image-turbo", ["--model", "z-image-controlnet"]
            )

    def test_own_repo_id_keeps_cli_config(self, monkeypatch):
        # The repo id is not a builtin spelling, so parse_args routes it through
        # model_path; validation must not judge it (exact-match on this shared repo id
        # resolves to the ControlNet entry). Metadata reruns (-C) restore the repo id
        # from the sidecar and take this same path.
        config = self._resolve_via_parser(
            monkeypatch, z_image_turbo_generate, "z-image-turbo", ["--model", "Tongyi-MAI/Z-Image-Turbo"]
        )
        assert config is AVAILABLE_MODELS["z-image-turbo"]

    @pytest.mark.parametrize(
        "module,registry_key,path",
        [
            # Directory names whose substrings infer to a different model on main's
            # resolution rules; each loaded on main and must keep loading.
            (z_image_turbo_generate, "z-image-turbo", "~/models/zimage-q8"),
            (krea2_generate, "krea-2", "~/Developer/mflux/my-turbo-q8"),
            (ernie_image_turbo_generate, "ernie-image-turbo", "~/models/ernie-image-q4"),
        ],
        ids=lambda v: getattr(v, "__name__", v),
    )
    def test_local_checkpoint_path_keeps_cli_config(self, monkeypatch, module, registry_key, path):
        config = self._resolve_via_parser(monkeypatch, module, registry_key, ["--model", path])
        assert config is AVAILABLE_MODELS[registry_key]

    def test_saved_checkpoint_name_keeps_cli_config(self, monkeypatch):
        config = self._resolve_via_parser(monkeypatch, krea2_generate, "krea-2", ["--model", "my-krea-2-finetune"])
        assert config is AVAILABLE_MODELS["krea-2"]


# (flux2 CLI module, the parser argv its required --image-paths needs beyond --prompt).
FLUX2_BASE_ARGV = [
    (flux2_generate, ()),
    (flux2_edit_generate, ("--image-paths", "ref.png")),
]


FLUX3_BASE_ARGV = [
    (flux3_generate, ()),
    (flux3_edit_generate, ("--image-paths", "ref.png")),
]


@pytest.mark.fast
class TestFlux3SavedModelIdentity:
    # A saved model is identified by its directory name alone: a Base model saved under a name without
    # "flux3-klein-base" loads as the distilled entry, unless --base-model says otherwise.
    @pytest.mark.parametrize(
        "checkpoint,expected_key",
        [
            ("/Volumes/models/flux3-klein-q8", "flux3-image-klein"),
            ("/Volumes/models/flux3-image-klein-q4", "flux3-image-klein"),
            ("/Volumes/models/flux3-klein-base-q8", "flux3-image-klein-base"),
            ("/Volumes/models/flux3-image-klein-base-q6", "flux3-image-klein-base"),
            ("/Volumes/models/flux3-base-q8", "flux3-image-klein-base"),
            ("/Volumes/models/my-saved-model", "flux3-image-klein"),
            ("/Volumes/models/my-base-model-q8", "flux3-image-klein"),
        ],
    )
    @pytest.mark.parametrize("module,base_argv", FLUX3_BASE_ARGV, ids=lambda v: getattr(v, "__name__", v))
    def test_directory_name_selects_the_entry(self, monkeypatch, module, base_argv, checkpoint, expected_key):
        config = TestRestrictedModelConfig._resolve_via_parser(
            monkeypatch,
            module,
            "flux3-image-klein",
            extra_argv=["--model", checkpoint],
            extra_keys=module.FAMILY_MODELS,
            base_argv=base_argv,
        )
        assert config is AVAILABLE_MODELS[expected_key]

    @pytest.mark.parametrize("module,base_argv", FLUX3_BASE_ARGV, ids=lambda v: getattr(v, "__name__", v))
    def test_base_model_flag_overrides_a_neutral_directory_name(self, monkeypatch, module, base_argv):
        config = TestRestrictedModelConfig._resolve_via_parser(
            monkeypatch,
            module,
            "flux3-image-klein",
            extra_argv=["--model", "/Volumes/models/my-saved-model"],
            extra_keys=module.FAMILY_MODELS,
            base_model="flux3-klein-base",
            base_argv=base_argv,
        )
        assert config is AVAILABLE_MODELS["flux3-image-klein-base"]

    @pytest.mark.parametrize("module,base_argv", FLUX3_BASE_ARGV, ids=lambda v: getattr(v, "__name__", v))
    def test_flux2_base_is_not_accepted(self, monkeypatch, module, base_argv):
        with pytest.raises(ModelConfigError, match="only accepts the aliases"):
            TestRestrictedModelConfig._resolve_via_parser(
                monkeypatch,
                module,
                "flux3-image-klein",
                extra_argv=["--model", "/Volumes/models/my-saved-model"],
                extra_keys=module.FAMILY_MODELS,
                base_model="flux2-klein-base-4b",
                base_argv=base_argv,
            )


@pytest.mark.fast
class TestFlux2BaseModelPassthrough:
    # --base-model is parsed and validated by the general argument set, but only the flux2
    # commands pass it to resolution. Without it a custom checkpoint (repo id or local path)
    # runs on the sibling its name carries, or on the CLI default's geometry when it carries
    # none; before #694 it always got the default, which corrupts any family sibling whose
    # transformer differs — a community klein-9b checkpoint reshaped as a 4B dies at its
    # first attention layer.
    @pytest.mark.parametrize("module,base_argv", FLUX2_BASE_ARGV, ids=lambda v: getattr(v, "__name__", v))
    def test_explicit_base_selects_family_sibling(self, monkeypatch, module, base_argv):
        config = TestRestrictedModelConfig._resolve_via_parser(
            monkeypatch,
            module,
            "flux2-klein-4b",
            extra_argv=["--model", "mlx-community/flux2-klein-9b-8bit"],
            extra_keys=module.FAMILY_MODELS,
            base_model="flux2-klein-9b",
            base_argv=base_argv,
        )
        assert config is AVAILABLE_MODELS["flux2-klein-9b"]

    @pytest.mark.parametrize("module,base_argv", FLUX2_BASE_ARGV, ids=lambda v: getattr(v, "__name__", v))
    def test_omitted_model_with_base_selects_family_sibling(self, monkeypatch, module, base_argv):
        config = TestRestrictedModelConfig._resolve_via_parser(
            monkeypatch,
            module,
            "flux2-klein-4b",
            extra_keys=module.FAMILY_MODELS,
            base_model="flux2-klein-9b",
            base_argv=base_argv,
        )
        assert config is AVAILABLE_MODELS["flux2-klein-9b"]

    @pytest.mark.parametrize("module,base_argv", FLUX2_BASE_ARGV, ids=lambda v: getattr(v, "__name__", v))
    def test_foreign_base_rejected(self, monkeypatch, module, base_argv):
        # A base naming a model outside the CLI's family must not silently load foreign
        # geometry into this pipeline.
        with pytest.raises(ModelConfigError, match="only accepts the aliases"):
            TestRestrictedModelConfig._resolve_via_parser(
                monkeypatch,
                module,
                "flux2-klein-4b",
                extra_argv=["--model", "my-local-finetune"],
                extra_keys=module.FAMILY_MODELS,
                base_model="dev",
                base_argv=base_argv,
            )

    @pytest.mark.parametrize("module,base_argv", FLUX2_BASE_ARGV, ids=lambda v: getattr(v, "__name__", v))
    def test_unrelated_checkpoint_without_base_keeps_cli_config(self, monkeypatch, module, base_argv):
        # No flag and no family alias in the name: the checkpoint runs on the CLI default's geometry.
        config = TestRestrictedModelConfig._resolve_via_parser(
            monkeypatch,
            module,
            "flux2-klein-4b",
            extra_argv=["--model", "/tmp/models/my-finetune-q8"],
            extra_keys=module.FAMILY_MODELS,
            base_argv=base_argv,
        )
        assert config is AVAILABLE_MODELS["flux2-klein-4b"]

    # No flag, but the name carries a family alias: the sibling is inferred from it, as from_name did
    # before #650 (#694). Longest alias wins, so "base" and "kv" names are not claimed by the plain
    # "flux2-klein" alias of the default entry.
    @pytest.mark.parametrize(
        "checkpoint,expected_key",
        [
            ("mlx-community/flux2-klein-9b-8bit", "flux2-klein-9b"),
            ("mlx-community/flux2-klein-base-9b-8bit", "flux2-klein-base-9b"),
            ("/Volumes/models/flux2-klein-base-4b-q8", "flux2-klein-base-4b"),
            ("someone/Flux2-Klein-9B-KV-4bit", "flux2-klein-9b-kv"),
            ("mlx-community/flux2-klein-4b-8bit", "flux2-klein-4b"),
            # The official repo ids are not builtin names either; they infer through the short aliases.
            ("black-forest-labs/FLUX.2-klein-9B", "flux2-klein-9b"),
            ("black-forest-labs/FLUX.2-klein-9b-kv", "flux2-klein-9b-kv"),
            ("black-forest-labs/FLUX.2-klein-base-9B", "flux2-klein-base-9b"),
        ],
    )
    @pytest.mark.parametrize("module,base_argv", FLUX2_BASE_ARGV, ids=lambda v: getattr(v, "__name__", v))
    def test_family_alias_in_checkpoint_name_selects_sibling(
        self, monkeypatch, module, base_argv, checkpoint, expected_key
    ):
        config = TestRestrictedModelConfig._resolve_via_parser(
            monkeypatch,
            module,
            "flux2-klein-4b",
            extra_argv=["--model", checkpoint],
            extra_keys=module.FAMILY_MODELS,
            base_argv=base_argv,
        )
        assert config is AVAILABLE_MODELS[expected_key]

    @pytest.mark.parametrize("module,base_argv", FLUX2_BASE_ARGV, ids=lambda v: getattr(v, "__name__", v))
    def test_explicit_base_overrides_name_inference(self, monkeypatch, module, base_argv):
        # The flag is the explicit control: a checkpoint whose name says 9b but is declared as klein-base-9b
        # runs as klein-base-9b.
        config = TestRestrictedModelConfig._resolve_via_parser(
            monkeypatch,
            module,
            "flux2-klein-4b",
            extra_argv=["--model", "mlx-community/flux2-klein-9b-8bit"],
            extra_keys=module.FAMILY_MODELS,
            base_model="flux2-klein-base-9b",
            base_argv=base_argv,
        )
        assert config is AVAILABLE_MODELS["flux2-klein-base-9b"]

    # Runs main() until model construction and stops inside stubbed generate_image (SystemExit 0), so tests can
    # assert that argument-level validation let an invocation through without loading any weights.
    @staticmethod
    def _run_main_until_generation(monkeypatch, module, *argv):
        class StubModel:
            def __init__(self, *args, **kwargs):
                pass

            def generate_image(self, **kwargs):
                raise SystemExit(0)

        monkeypatch.setattr(module, "Flux2Klein" if module is flux2_generate else "Flux2KleinEdit", StubModel)
        monkeypatch.setattr(module, "CallbackManager", SimpleNamespace(register_callbacks=lambda **_: None))
        monkeypatch.setattr(sys, "argv", ["prog", "--prompt", "test", *argv])
        with pytest.raises(SystemExit) as exit_info:
            module.main()
        return exit_info.value.code

    @pytest.mark.parametrize("module,base_argv", FLUX2_BASE_ARGV, ids=lambda v: getattr(v, "__name__", v))
    def test_explicit_distilled_base_rejects_guidance(self, monkeypatch, module, base_argv):
        # Once --base-model names a distilled entry the checkpoint's lineage is known, so it must get the same guidance
        # rejection as its builtin name; before this flag existed that invocation died at model load instead of here.
        # Through the stub, so a regression ends in exit 0 rather than in a weight download.
        exit_code = self._run_main_until_generation(
            monkeypatch,
            module,
            "--model",
            "mlx-community/flux2-klein-9b-8bit",
            "--base-model",
            "flux2-klein-9b",
            "--width",
            "512",
            "--height",
            "512",
            "--guidance",
            "3.0",
            *base_argv,
        )
        assert exit_code == 2

    @pytest.mark.parametrize("module,base_argv", FLUX2_BASE_ARGV, ids=lambda v: getattr(v, "__name__", v))
    def test_explicit_base_entry_keeps_guidance(self, monkeypatch, module, base_argv):
        # The same guard must not reject a checkpoint declared as one of the guidance-capable base entries.
        exit_code = self._run_main_until_generation(
            monkeypatch,
            module,
            "--model",
            "mlx-community/flux2-klein-base-9b-8bit",
            "--base-model",
            "flux2-klein-base-9b",
            "--width",
            "512",
            "--height",
            "512",
            "--guidance",
            "3.0",
            *base_argv,
        )
        assert exit_code == 0

    # A name spelled after the default entry resolves to the very same object as the fallback, so the guard must
    # ask the name, not compare configs, or a klein-4b checkpoint would slip past it.
    @pytest.mark.parametrize("checkpoint", ["mlx-community/flux2-klein-9b-8bit", "mlx-community/flux2-klein-4b-8bit"])
    @pytest.mark.parametrize("module,base_argv", FLUX2_BASE_ARGV, ids=lambda v: getattr(v, "__name__", v))
    def test_inferred_distilled_name_rejects_guidance(self, monkeypatch, module, base_argv, checkpoint):
        # The name selected a distilled entry for the geometry, so it is trusted for the distillation too (#694):
        # the same rejection as the builtin name or the explicit flag, instead of CFG silently running on distilled
        # weights. Through the stub, so a regression ends in exit 0 rather than in a weight download.
        exit_code = self._run_main_until_generation(
            monkeypatch,
            module,
            "--model",
            checkpoint,
            "--width",
            "512",
            "--height",
            "512",
            "--guidance",
            "3.0",
            *base_argv,
        )
        assert exit_code == 2

    @pytest.mark.parametrize("module,base_argv", FLUX2_BASE_ARGV, ids=lambda v: getattr(v, "__name__", v))
    def test_inferred_base_name_keeps_guidance(self, monkeypatch, module, base_argv):
        exit_code = self._run_main_until_generation(
            monkeypatch,
            module,
            "--model",
            "mlx-community/flux2-klein-base-9b-8bit",
            "--width",
            "512",
            "--height",
            "512",
            "--guidance",
            "3.0",
            *base_argv,
        )
        assert exit_code == 0

    @pytest.mark.parametrize("module,base_argv", FLUX2_BASE_ARGV, ids=lambda v: getattr(v, "__name__", v))
    def test_custom_checkpoint_without_base_keeps_guidance_unjudged(self, monkeypatch, module, base_argv):
        # No --base-model: the checkpoint's lineage is unknown (it may be a klein-base fine-tune), so guidance stays unjudged.
        exit_code = self._run_main_until_generation(
            monkeypatch,
            module,
            "--model",
            "mlx-community/some-finetune",
            "--width",
            "512",
            "--height",
            "512",
            "--guidance",
            "3.0",
            *base_argv,
        )
        assert exit_code == 0


@pytest.mark.fast
class TestZImageFamilyInference:
    # The z-image CLI serves z-image and its distilled sibling, so the same name inference
    # applies (#694): a turbo-named checkpoint runs with guidance forced off instead of CFG
    # over distilled weights. The ControlNet entry is not in this family, so its name lands
    # on turbo, never on the ControlNet config.
    @pytest.mark.parametrize(
        "checkpoint,expected_key",
        [
            ("mlx-community/Z-Image-Turbo-8bit", "z-image-turbo"),
            ("/models/zimage-turbo-q8", "z-image-turbo"),
            ("Tongyi-MAI/Z-Image-Turbo", "z-image-turbo"),
            ("/models/z-image-turbo-controlnet-q8", "z-image-turbo"),
            ("/models/zimage-q8", "z-image"),
            ("Tongyi-MAI/Z-Image", "z-image"),
            ("/models/my-finetune", "z-image"),
        ],
    )
    def test_family_alias_in_checkpoint_name_selects_sibling(self, monkeypatch, checkpoint, expected_key):
        config = TestRestrictedModelConfig._resolve_via_parser(
            monkeypatch,
            z_image_generate,
            "z-image",
            ["--model", checkpoint],
            extra_keys=z_image_generate.FAMILY_MODELS,
        )
        assert config is AVAILABLE_MODELS[expected_key]


@pytest.mark.fast
class TestFamilyInferenceHardening:
    # #701: the basename is the only path segment that names the checkpoint. A parent
    # directory naming a sibling must not reshape it, and the z-image CLI's --base-model
    # must actually reach resolution.
    @pytest.mark.parametrize("module,base_argv", FLUX2_BASE_ARGV, ids=lambda v: getattr(v, "__name__", v))
    def test_parent_directory_alias_is_not_a_signal(self, monkeypatch, module, base_argv):
        config = TestRestrictedModelConfig._resolve_via_parser(
            monkeypatch,
            module,
            "flux2-klein-4b",
            extra_argv=["--model", "/Volumes/flux2-klein-9b-experiments/my-4b-finetune"],
            extra_keys=module.FAMILY_MODELS,
            base_argv=base_argv,
        )
        assert config is AVAILABLE_MODELS["flux2-klein-4b"]

    def test_z_image_base_model_overrides_the_name(self, monkeypatch):
        # The turbo-named checkpoint is declared as the CFG-capable base entry: the flag
        # must win over the name, which requires the CLI to pass it through (#701).
        config = TestRestrictedModelConfig._resolve_via_parser(
            monkeypatch,
            z_image_generate,
            "z-image",
            ["--model", "mlx-community/Z-Image-Turbo-8bit"],
            extra_keys=z_image_generate.FAMILY_MODELS,
            base_model="z-image",
        )
        assert config is AVAILABLE_MODELS["z-image"]

    def test_z_image_foreign_base_rejected(self, monkeypatch):
        with pytest.raises(ModelConfigError, match="only accepts the aliases"):
            TestRestrictedModelConfig._resolve_via_parser(
                monkeypatch,
                z_image_generate,
                "z-image",
                ["--model", "/models/finetune"],
                extra_keys=z_image_generate.FAMILY_MODELS,
                base_model="dev",
            )

    def test_z_image_parent_directory_alias_is_not_a_signal(self, monkeypatch):
        config = TestRestrictedModelConfig._resolve_via_parser(
            monkeypatch,
            z_image_generate,
            "z-image",
            ["--model", "/models/z-image-turbo-stuff/finetune"],
            extra_keys=z_image_generate.FAMILY_MODELS,
        )
        assert config is AVAILABLE_MODELS["z-image"]

    def test_official_repo_id_still_selects_its_entry(self, monkeypatch):
        # The exact repo id contains slashes, so it must match before the basename search.
        config = TestRestrictedModelConfig._resolve_via_parser(
            monkeypatch,
            flux2_generate,
            "flux2-klein-4b",
            ["--model", "black-forest-labs/FLUX.2-klein-9B"],
            extra_keys=flux2_generate.FAMILY_MODELS,
        )
        assert config is AVAILABLE_MODELS["flux2-klein-9b"]

    def test_guidance_rejection_names_the_escape_hatch(self, monkeypatch, capsys):
        with pytest.raises(SystemExit):
            monkeypatch.setattr(
                sys,
                "argv",
                ["prog", "--prompt", "t", "--model", "mlx-community/flux2-klein-9b-8bit", "--guidance", "3.0"],
            )
            flux2_generate.main()
        assert "--base-model" in capsys.readouterr().err
