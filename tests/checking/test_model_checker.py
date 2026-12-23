import hashlib
import json
import os
import pathlib as P
import struct

import pytest

from mflux.models.common.checking.model_checker import ModelChecker
from mflux.models.common.config.model_config import AVAILABLE_MODELS
from mflux.models.common.resolution.model_revisions import ModelRevisions
from mflux.models.common.weights.loading.weight_definition import ComponentDefinition


def write_safetensors(path, metadata=None, names=None, data_offsets=None):
    header = {"__metadata__": metadata or {}}
    for name in names or ["weight"]:
        header[name] = {"dtype": "F32", "shape": [1], "data_offsets": data_offsets or [0, 4]}
    encoded = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"\0\0\0\0")


def write_index(path, shard_names, metadata=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    index = {"weight_map": {f"weight_{index}": name for index, name in enumerate(shard_names)}}
    if metadata is not None:
        index["metadata"] = metadata
    path.write_text(json.dumps(index))


def link_to_missing_blob(link, content):
    # Make a Hugging Face snapshot entry that points to a blob that is not in the cache.
    blob = link.parents[3] / "blobs" / hashlib.sha256(content).hexdigest()
    blob.parent.mkdir(parents=True, exist_ok=True)
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(os.path.relpath(blob, link.parent))
    return blob


@pytest.fixture
def qwen_definition(monkeypatch):
    class Definition:
        @staticmethod
        def get_components():
            return [ComponentDefinition(name="transformer", hf_subdir="transformer")]

    monkeypatch.setattr(ModelChecker, "_definition_for", staticmethod(lambda key: Definition))
    monkeypatch.setattr(
        ModelChecker, "_resolve_model_key", staticmethod(lambda reference, base_model=None: "qwen-image")
    )


@pytest.mark.fast
def test_mflux_package_passes_when_all_parts_are_present(tmp_path, qwen_definition):
    root = tmp_path / "qwen-image-mflux-q6"
    write_safetensors(
        root / "transformer" / "0.safetensors",
        {"mflux_version": "0.21.0", "quantization_level": "6"},
        names=["weight_0"],
    )
    write_index(root / "transformer" / "model.safetensors.index.json", ["0.safetensors"])

    result = ModelChecker.check(str(root))

    assert result.check == "pass"
    assert result.format == "mflux"
    assert result.size_bytes > 0


@pytest.mark.fast
def test_supported_hugging_face_safetensors_package_passes(tmp_path, qwen_definition):
    root = tmp_path / "qwen-image"
    write_safetensors(root / "transformer" / "model.safetensors")

    result = ModelChecker.check(str(root))

    assert result.check == "pass"
    assert result.format == "safetensors"


@pytest.mark.fast
def test_incomplete_mflux_package_warns_and_prints_the_fix_command(tmp_path, qwen_definition):
    root = tmp_path / "qwen-image-mflux-q6"
    write_safetensors(root / "transformer" / "0.safetensors", {"mflux_version": "0.21.0"}, names=["weight_0"])
    write_index(root / "transformer" / "model.safetensors.index.json", ["0.safetensors", "1.safetensors"])

    result = ModelChecker.check(str(root))

    assert result.check == "warn"
    assert "1.safetensors" in " ".join(result.problems)
    assert f"mflux-check model --fix {root}" in ModelChecker.format_result(result, str(root))


@pytest.mark.fast
def test_cached_hugging_face_reference_never_downloads(tmp_path, qwen_definition, monkeypatch):
    snapshot = tmp_path / "models--mflux-community--qwen-image-mflux-q6" / "snapshots" / "abc123"
    write_safetensors(snapshot / "transformer" / "0.safetensors", {"mflux_version": "0.21.0"})
    monkeypatch.setattr("mflux.models.common.checking.model_checker.HF_HUB_CACHE", str(tmp_path))

    result = ModelChecker.check("mflux-community/qwen-image-mflux-q6")

    assert result.check == "pass"
    assert result.format == "mflux"


@pytest.fixture
def cached_snapshots(tmp_path, monkeypatch):
    cache = tmp_path / "models--mflux-community--qwen-image-mflux-q6" / "snapshots"
    old_snapshot = cache / "abc123"
    current_snapshot = cache / "def456"
    write_safetensors(
        current_snapshot / "transformer" / "0.safetensors", {"mflux_version": "0.21.0"}, names=["weight_0"]
    )
    write_index(current_snapshot / "transformer" / "model.safetensors.index.json", ["0.safetensors", "1.safetensors"])
    monkeypatch.setattr("mflux.models.common.checking.model_checker.HF_HUB_CACHE", str(tmp_path))
    return old_snapshot, current_snapshot


@pytest.mark.fast
def test_repair_restores_a_missing_blob_with_the_expected_hash(cached_snapshots, qwen_definition):
    old_snapshot, current_snapshot = cached_snapshots
    source = old_snapshot / "transformer" / "1.safetensors"
    write_safetensors(source, {"mflux_version": "0.21.0"}, names=["weight_1"])
    blob = link_to_missing_blob(current_snapshot / "transformer" / "1.safetensors", source.read_bytes())
    os.utime(old_snapshot, (0, 0))  # The checker resolves the newest snapshot.

    assert ModelChecker.check("mflux-community/qwen-image-mflux-q6").check == "warn"
    assert "Restored 1 shard" in ModelChecker.repair("mflux-community/qwen-image-mflux-q6")
    assert blob.read_bytes() == source.read_bytes()
    assert ModelChecker.check("mflux-community/qwen-image-mflux-q6").check == "pass"


@pytest.mark.fast
def test_repair_rejects_a_shard_from_another_revision(cached_snapshots, qwen_definition):
    old_snapshot, current_snapshot = cached_snapshots
    write_safetensors(old_snapshot / "transformer" / "1.safetensors", {"mflux_version": "0.20.0"}, names=["weight_1"])
    blob = link_to_missing_blob(current_snapshot / "transformer" / "1.safetensors", b"other revision")

    assert ModelChecker.repair("mflux-community/qwen-image-mflux-q6") == (
        "No local replacement is available. The check did not download files."
    )
    assert not blob.exists()


@pytest.mark.fast
def test_repair_skips_a_missing_shard_without_a_blob_hash(cached_snapshots, qwen_definition):
    old_snapshot, current_snapshot = cached_snapshots
    write_safetensors(old_snapshot / "transformer" / "1.safetensors", {"mflux_version": "0.21.0"}, names=["weight_1"])

    assert ModelChecker.repair("mflux-community/qwen-image-mflux-q6") == (
        "No local replacement is available. The check did not download files."
    )
    assert not (current_snapshot / "transformer" / "1.safetensors").exists()


@pytest.mark.fast
def test_repair_never_writes_through_a_link_outside_the_blobs_directory(tmp_path, cached_snapshots, qwen_definition):
    old_snapshot, current_snapshot = cached_snapshots
    source = old_snapshot / "transformer" / "1.safetensors"
    write_safetensors(source, {"mflux_version": "0.21.0"}, names=["weight_1"])
    outside = tmp_path / "outside" / hashlib.sha256(source.read_bytes()).hexdigest()
    outside.parent.mkdir()
    (current_snapshot / "transformer" / "1.safetensors").symlink_to(outside)

    assert ModelChecker.repair("mflux-community/qwen-image-mflux-q6") == (
        "No local replacement is available. The check did not download files."
    )
    assert not outside.exists()


@pytest.mark.fast
def test_index_metadata_identifies_an_mflux_package_with_a_missing_shard(tmp_path, qwen_definition):
    root = tmp_path / "qwen-image-mflux-q6"
    write_safetensors(root / "transformer" / "0.safetensors", names=["weight_0"])
    write_index(
        root / "transformer" / "model.safetensors.index.json",
        ["0.safetensors", "1.safetensors"],
        metadata={"quantization_level": "6", "mflux_version": "0.21.0"},
    )

    result = ModelChecker.check(str(root))

    assert result.check == "warn"
    assert result.format == "mflux"


@pytest.mark.fast
def test_invalid_quantization_level_fails(tmp_path, qwen_definition):
    root = tmp_path / "qwen-image-mflux-q6"
    write_safetensors(root / "transformer" / "0.safetensors", {"quantization_level": "q6"}, names=["weight_0"])

    result = ModelChecker.check(str(root))

    assert result.check == "fail"
    assert "Invalid quantization_level 'q6'" in " ".join(result.problems)


@pytest.mark.fast
def test_variant_selector_chooses_the_component_directory(tmp_path, monkeypatch):
    class Definition:
        @staticmethod
        def get_components():
            return [
                ComponentDefinition(
                    name="transformer",
                    hf_subdir="",
                    variant_selector=lambda root: ComponentDefinition(name="transformer", hf_subdir="transformer"),
                )
            ]

    monkeypatch.setattr(ModelChecker, "_definition_for", staticmethod(lambda key: Definition))
    monkeypatch.setattr(
        ModelChecker, "_resolve_model_key", staticmethod(lambda reference, base_model=None: "krea-2-raw")
    )
    root = tmp_path / "Krea-2-Raw"
    write_safetensors(root / "transformer" / "model.safetensors")

    result = ModelChecker.check(str(root))

    assert result.check == "pass"
    assert result.problems == ()


@pytest.mark.fast
def test_variant_selector_error_is_a_problem_not_a_crash(tmp_path, monkeypatch):
    def select(root):
        raise FileNotFoundError(f"No transformer in {root}.")

    class Definition:
        @staticmethod
        def get_components():
            return [ComponentDefinition(name="transformer", hf_subdir="", variant_selector=select)]

    monkeypatch.setattr(ModelChecker, "_definition_for", staticmethod(lambda key: Definition))
    monkeypatch.setattr(ModelChecker, "_resolve_model_key", staticmethod(lambda reference, base_model=None: "krea-2"))
    root = tmp_path / "Krea-2-Turbo"
    write_safetensors(root / "vae" / "diffusion_pytorch_model.safetensors")

    result = ModelChecker.check(str(root))

    assert result.check == "fail"
    assert "No transformer in" in " ".join(result.problems)


@pytest.mark.fast
def test_empty_package_with_missing_index_shards_warns(tmp_path, qwen_definition):
    root = tmp_path / "qwen-image-mflux-q6"
    write_index(root / "transformer" / "model.safetensors.index.json", ["0.safetensors"])

    result = ModelChecker.check(str(root))

    assert result.check == "warn"
    assert result.format == "mflux"
    assert "misses shards: 0.safetensors" in " ".join(result.problems)


@pytest.mark.fast
def test_index_rejects_tensor_absent_from_its_shard(tmp_path, qwen_definition):
    root = tmp_path / "qwen-image-mflux-q6"
    write_safetensors(root / "transformer" / "0.safetensors", {"mflux_version": "0.21.0"}, names=["other"])
    write_index(root / "transformer" / "model.safetensors.index.json", ["0.safetensors"])

    result = ModelChecker.check(str(root))

    assert result.check == "fail"
    assert "assigns tensors absent from shards: weight_0 in 0.safetensors" in " ".join(result.problems)


@pytest.mark.fast
def test_repair_skips_shard_with_unexpected_tensors(tmp_path, qwen_definition, monkeypatch):
    cache = tmp_path / "models--mflux-community--qwen-image-mflux-q6" / "snapshots"
    old_snapshot = cache / "abc123"
    current_snapshot = cache / "def456"
    write_safetensors(old_snapshot / "transformer" / "1.safetensors", {"mflux_version": "0.21.0"}, names=["other"])
    write_safetensors(
        current_snapshot / "transformer" / "0.safetensors", {"mflux_version": "0.21.0"}, names=["weight_0"]
    )
    write_index(current_snapshot / "transformer" / "model.safetensors.index.json", ["0.safetensors", "1.safetensors"])
    monkeypatch.setattr("mflux.models.common.checking.model_checker.HF_HUB_CACHE", str(tmp_path))

    assert ModelChecker.repair("mflux-community/qwen-image-mflux-q6") == (
        "No local replacement is available. The check did not download files."
    )
    assert not (current_snapshot / "transformer" / "1.safetensors").exists()


@pytest.mark.fast
def test_repair_rejects_non_local_shard_names(tmp_path, qwen_definition, monkeypatch):
    cache = tmp_path / "models--mflux-community--qwen-image-mflux-q6" / "snapshots"
    snapshot = cache / "abc123"
    write_safetensors(snapshot / "transformer" / "0.safetensors", {"mflux_version": "0.21.0"}, names=["weight_0"])
    (snapshot / "transformer" / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"weight_1": "../1.safetensors"}})
    )
    monkeypatch.setattr("mflux.models.common.checking.model_checker.HF_HUB_CACHE", str(tmp_path))

    assert ModelChecker.repair("mflux-community/qwen-image-mflux-q6") == (
        "No local replacement is available. The check did not download files."
    )
    assert not (snapshot / "1.safetensors").exists()


@pytest.mark.fast
def test_safetensors_rejects_offsets_beyond_the_payload(tmp_path, qwen_definition):
    root = tmp_path / "qwen-image"
    write_safetensors(root / "transformer" / "model.safetensors", data_offsets=[0, 5])

    result = ModelChecker.check(str(root))

    assert result.check == "fail"
    assert "has invalid data_offsets" in " ".join(result.problems)


@pytest.mark.fast
def test_safetensors_rejects_a_shape_that_does_not_fit_its_bytes(tmp_path):
    path = tmp_path / "model.safetensors"
    header = json.dumps({"weight": {"dtype": "F32", "shape": [10], "data_offsets": [0, 4]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0\0\0\0")

    with pytest.raises(ValueError, match="does not match its data_offsets"):
        ModelChecker._read_header(path)


@pytest.mark.fast
def test_safetensors_rejects_an_unknown_dtype(tmp_path):
    path = tmp_path / "model.safetensors"
    header = json.dumps({"weight": {"dtype": "F33", "shape": [1], "data_offsets": [0, 4]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0\0\0\0")

    with pytest.raises(ValueError, match="unknown dtype"):
        ModelChecker._read_header(path)


@pytest.mark.fast
def test_unrecognized_hugging_face_safetensors_package_passes_structural_check(tmp_path, monkeypatch):
    root = tmp_path / "flux-3-image-klein"
    write_safetensors(root / "transformer" / "model.safetensors")
    monkeypatch.setattr(ModelChecker, "_resolve_model_key", staticmethod(lambda reference, base_model=None: None))

    result = ModelChecker.check(str(root))

    assert result.check == "pass"
    assert result.format == "safetensors"
    assert result.problems == ()


@pytest.mark.fast
@pytest.mark.parametrize("key", list(AVAILABLE_MODELS))
def test_every_available_model_has_a_checker_definition(key):
    assert ModelChecker._definition_for(key) is not None


@pytest.mark.fast
def test_base_model_identifies_a_saved_package_in_a_plain_named_folder(tmp_path):
    root = tmp_path / "my-finetune"
    write_safetensors(root / "transformer" / "0.safetensors", {"mflux_version": "0.21.0"})

    without = ModelChecker.check(str(root))
    with_base = ModelChecker.check(str(root), base_model="schnell")

    assert "Cannot identify a model that an MFlux CLI supports." in without.problems
    assert with_base.model == "schnell"
    assert "Cannot identify a model that an MFlux CLI supports." not in with_base.problems


@pytest.mark.fast
def test_pinned_repository_checks_the_pinned_snapshot(tmp_path, monkeypatch):
    reference = "mflux-community/pinned-model"
    snapshots = tmp_path / "models--mflux-community--pinned-model" / "snapshots"
    (snapshots / "pinned").mkdir(parents=True)
    newer = snapshots / "newer"
    newer.mkdir()
    os.utime(newer, (os.path.getmtime(snapshots / "pinned") + 100,) * 2)
    monkeypatch.setattr("mflux.models.common.checking.model_checker.HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setitem(ModelRevisions.PINNED, reference, "pinned")

    assert ModelChecker._resolve(reference) == (snapshots / "pinned", "")


@pytest.mark.fast
def test_pinned_repository_fails_when_the_pinned_snapshot_is_absent(tmp_path, monkeypatch):
    reference = "mflux-community/pinned-model"
    (tmp_path / "models--mflux-community--pinned-model" / "snapshots" / "newer").mkdir(parents=True)
    monkeypatch.setattr("mflux.models.common.checking.model_checker.HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setitem(ModelRevisions.PINNED, reference, "pinned")

    root, problem = ModelChecker._resolve(reference)

    assert root is None
    assert "pinned revision pinned" in problem


SENSENOVA_KEYS = P.Path(__file__).parents[1] / "resources" / "checkpoint_keys"


@pytest.fixture
def sensenova_key(monkeypatch):
    monkeypatch.setattr(
        ModelChecker, "_resolve_model_key", staticmethod(lambda reference, base_model=None: "sensenova-u1.5")
    )
    transformer = (SENSENOVA_KEYS / "sensenova_u15_transformer.txt").read_text().split()
    text_encoder = (SENSENOVA_KEYS / "sensenova_u15_text_encoder.txt").read_text().split()
    return transformer, text_encoder


@pytest.mark.fast
def test_sensenova_upstream_shards_at_the_repository_root_pass(tmp_path, sensenova_key):
    # Both streams share the upstream shards; the checker reads each component through its key filter.
    transformer, text_encoder = sensenova_key
    names = sorted(transformer + text_encoder + ["lm_head.weight", "vision_model.embeddings.patch_embedding.weight"])
    write_safetensors(tmp_path / "model-00001-of-00002.safetensors", names=names[: len(names) // 2])
    write_safetensors(tmp_path / "model-00002-of-00002.safetensors", names=names[len(names) // 2 :])

    result = ModelChecker.check(str(tmp_path))

    assert (result.check, result.format, result.problems) == ("pass", "safetensors", ())


@pytest.mark.fast
def test_sensenova_upstream_shards_without_a_stream_fail(tmp_path, sensenova_key):
    transformer, _ = sensenova_key
    write_safetensors(tmp_path / "model-00001-of-00001.safetensors", names=transformer)

    result = ModelChecker.check(str(tmp_path))

    assert result.check == "fail"
    assert any(problem.startswith("Component text_encoder misses required weights") for problem in result.problems)


@pytest.mark.fast
def test_sensenova_saved_package_passes_in_its_component_directories(tmp_path, sensenova_key):
    metadata = {"mflux_version": "0.21.0", "quantization_level": "4"}
    write_safetensors(tmp_path / "transformer" / "0.safetensors", metadata, names=["weight_0"])
    write_safetensors(tmp_path / "text_encoder" / "0.safetensors", metadata, names=["weight_1"])

    result = ModelChecker.check(str(tmp_path))

    assert (result.check, result.format, result.problems) == ("pass", "mflux", ())


@pytest.fixture
def dreamlite_names(monkeypatch):
    monkeypatch.setattr(ModelChecker, "_resolve_model_key", staticmethod(lambda reference, base_model=None: "dreamlite"))  # fmt: skip
    return {
        component: (SENSENOVA_KEYS / f"dreamlite_{component}.txt").read_text().split()
        for component in ("unet", "vae", "text_encoder")
    }


@pytest.mark.fast
def test_dreamlite_upstream_component_directories_pass(tmp_path, dreamlite_names):
    write_safetensors(tmp_path / "unet" / "diffusion_pytorch_model.safetensors", names=dreamlite_names["unet"])
    write_safetensors(tmp_path / "vae" / "diffusion_pytorch_model.safetensors", names=dreamlite_names["vae"])
    write_safetensors(tmp_path / "text_encoder" / "model.safetensors", names=dreamlite_names["text_encoder"])

    result = ModelChecker.check(str(tmp_path))

    assert (result.check, result.format, result.problems) == ("pass", "safetensors", ())


@pytest.mark.fast
def test_dreamlite_without_its_unet_fails(tmp_path, dreamlite_names):
    write_safetensors(tmp_path / "vae" / "diffusion_pytorch_model.safetensors", names=dreamlite_names["vae"])
    write_safetensors(tmp_path / "text_encoder" / "model.safetensors", names=dreamlite_names["text_encoder"])

    result = ModelChecker.check(str(tmp_path))

    assert result.check == "fail"
    assert any("unet" in problem for problem in result.problems)


@pytest.mark.fast
def test_dreamlite_saved_package_passes_in_its_component_directories(tmp_path, dreamlite_names):
    metadata = {"mflux_version": "0.21.0", "quantization_level": "8"}
    for index, component in enumerate(("vae", "unet", "text_encoder")):
        write_safetensors(tmp_path / component / "0.safetensors", metadata, names=[f"weight_{index}"])

    result = ModelChecker.check(str(tmp_path))

    assert (result.check, result.format, result.problems) == ("pass", "mflux", ())


@pytest.mark.fast
@pytest.mark.parametrize(
    ("key", "transformer_fixture"),
    [
        ("kandinsky-imagesr-2.0", "kandinsky_imagesr_2_0_transformer.txt"),
        ("kandinsky-imagesr-2.0-flash", "kandinsky_imagesr_2_0_flash_transformer.txt"),
    ],
)
def test_kandinsky_imagesr_upstream_package_passes(tmp_path, monkeypatch, key, transformer_fixture):
    monkeypatch.setattr(ModelChecker, "_resolve_model_key", staticmethod(lambda reference, base_model=None: key))
    vae_names = (SENSENOVA_KEYS / "flux1_schnell_vae.txt").read_text().split()
    transformer_names = (SENSENOVA_KEYS / transformer_fixture).read_text().split()
    write_safetensors(tmp_path / "vae" / "diffusion_pytorch_model.safetensors", names=vae_names)
    write_safetensors(tmp_path / "transformer" / "diffusion_pytorch_model.safetensors", names=transformer_names)

    result = ModelChecker.check(str(tmp_path))

    assert (result.check, result.format, result.problems) == ("pass", "safetensors", ())


# Set these variables to run the known-model cases on a host that has the packages:
#   MFLUX_CHECK_KNOWN_HF_MODEL     a Hugging Face reference in the local cache (safetensors format)
#   MFLUX_CHECK_KNOWN_MFLUX_MODEL  a local path to an MFlux-saved package
@pytest.mark.known_model
@pytest.mark.parametrize(
    ("variable", "format_name"),
    [("MFLUX_CHECK_KNOWN_HF_MODEL", "safetensors"), ("MFLUX_CHECK_KNOWN_MFLUX_MODEL", "mflux")],
)
def test_known_good_model_passes(variable, format_name):
    reference = os.environ.get(variable)
    if not reference:
        pytest.skip(f"{variable} is not set.")
    if ModelChecker._resolve(reference)[0] is None:
        pytest.skip(f"{reference} is not available on this host.")

    result = ModelChecker.check(reference)

    assert result.check == "pass"
    assert result.format == format_name
