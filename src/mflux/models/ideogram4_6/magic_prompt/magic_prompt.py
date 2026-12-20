import json
import re
from collections.abc import Sequence
from pathlib import Path

import mlx.core as mx
import numpy as np
from huggingface_hub import snapshot_download
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten
from PIL import Image
from transformers import AutoTokenizer

from mflux.models.common.config import ModelConfig
from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear
from mflux.models.common.resolution.model_revisions import ModelRevisions
from mflux.models.common.resolution.path_resolution import PathResolution
from mflux.models.common_models.qwen3_vl.qwen3_vl_multimodal import Qwen3VLMultimodal
from mflux.models.common_models.qwen3_vl.qwen3_vl_processor import Qwen3VLProcessor
from mflux.models.ideogram4_6.magic_prompt.magic_prompt_text import Ideogram46Expansion, Ideogram46MagicPromptText
from mflux.models.ideogram4_6.model.ideogram4_6_text_encoder.prompt_encoder import Ideogram46PromptEncoder
from mflux.models.qwen21.model.qwen21_text_encoder.text_encoder import QwenImage21TextEncoder


class Ideogram46MagicPrompt:
    # Ideogram's magic prompt: the LoRA in magic_prompt_lora/ of the Ideogram 4.6 repo, on the Qwen3-VL-8B the
    # repo ships as its text encoder, rewrites a plain prompt into the JSON caption the image model was trained
    # on. The adapter serves the rewrite only. The image model reads the text encoder without it, so this is a
    # second copy of the LLM, loaded for the rewrite and released before the image model loads.

    LORA_SUBDIR = "magic_prompt_lora"
    ADAPTER_KEY_PREFIX = "base_model.model.model."
    MAX_NEW_TOKENS = 4096
    LORA_FILES = (
        "adapter_config.json",
        "adapter_model.safetensors",
        "lm_head.safetensors",
        "system_prompts.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "processor_config.json",
        "chat_template.jinja",
    )
    DOWNLOAD_PATTERNS = ["text_encoder/*.safetensors", "text_encoder/*.json", f"{LORA_SUBDIR}/*"]

    def __init__(
        self,
        model_path: str | None = None,
        quantize: int | None = None,
        model_config: ModelConfig | None = None,
    ):
        root = Ideogram46MagicPrompt.resolve_root(model_path, model_config or ModelConfig.ideogram4_6_dev())
        lora_dir = root / Ideogram46MagicPrompt.LORA_SUBDIR
        self.system_prompts = Ideogram46MagicPromptText.load_system_prompts(str(lora_dir / "system_prompts.json"))
        self.sampling = json.loads((lora_dir / "generation_config.json").read_text())
        if self.sampling.get("repetition_penalty", 1.0) != 1.0:
            raise ValueError(
                "The magic prompt's generation_config.json sets a repetition penalty, which is not implemented."
            )
        tokenizer = AutoTokenizer.from_pretrained(str(lora_dir), local_files_only=True)
        self.processor = Qwen3VLProcessor(lora_dir, tokenizer)
        self.llm = Ideogram46MagicPrompt._load_llm(root, lora_dir, quantize)
        self.bits = quantize

    @staticmethod
    def resolve_root(model_path: str | None, model_config: ModelConfig) -> Path:
        # A checkpoint saved by mflux keeps only what image generation reads: the language model, without the
        # vision tower, the output head and the adapter. The rewrite then reads the original repo.
        if model_path is not None:
            local = Path(model_path).expanduser()
            if not Ideogram46MagicPrompt.missing_files(local):
                return local
        # The cache is checked here, file by file: a snapshot that image generation downloaded has
        # text_encoder/ but not magic_prompt_lora/, and PathResolution would take it as complete.
        repo = model_config.model_name
        for snapshot in PathResolution._cached_snapshots(repo):
            if not Ideogram46MagicPrompt.missing_files(snapshot):
                return snapshot
        print(
            f"The magic prompt needs text_encoder/ and {Ideogram46MagicPrompt.LORA_SUBDIR}/ of {repo} "
            "(about 18 GB), and the Hugging Face cache does not have all of them yet. Downloading."
        )
        root = Path(
            snapshot_download(
                repo_id=repo,
                allow_patterns=Ideogram46MagicPrompt.DOWNLOAD_PATTERNS,
                revision=ModelRevisions.get(repo),
            )
        )
        missing = Ideogram46MagicPrompt.missing_files(root)
        if missing:
            raise FileNotFoundError(f"{repo} has no {', '.join(missing)}: the magic prompt cannot load.")
        return root

    @staticmethod
    def missing_files(root: Path) -> list[str]:
        # What the rewrite reads and root does not have. A broken link in the cache counts as missing.
        lora = Ideogram46MagicPrompt.LORA_SUBDIR
        names = ["text_encoder/config.json", *(f"{lora}/{name}" for name in Ideogram46MagicPrompt.LORA_FILES)]
        missing = [name for name in names if not (root / name).is_file()]
        if not any(file.is_file() for file in (root / "text_encoder").glob("*.safetensors")):
            missing.append("text_encoder/*.safetensors")
        elif not PathResolution._indexed_shards_present(root / "text_encoder"):
            missing.append("text_encoder/*.safetensors (a shard that the index names)")
        return missing

    def expand(
        self,
        prompt: str,
        aspect_ratio: str = "1:1",
        reference_images: Sequence[Image.Image] | None = None,
        seed: int | None = None,
    ) -> Ideogram46Expansion:
        rng = np.random.default_rng(seed)
        expansion = Ideogram46MagicPromptText.expand(
            generate=lambda system, text, images: self._generate(system, text, images, rng),
            system_prompts=self.system_prompts,
            prompt=prompt,
            aspect_ratio=aspect_ratio,
            reference_images=reference_images,
        )
        # The LLM may write more than the image model reads. Counted here, with the same tokenizer and wrapping
        # as the prompt encoder, so a caption that is too long fails before the image model loads.
        try:
            Ideogram46PromptEncoder.tokenize(
                self.processor, expansion.caption, add_generation_prompt=not reference_images
            )
        except ValueError as error:
            raise RuntimeError(
                f"The magic prompt wrote a caption the image model cannot read: {error}. Another seed gives another caption."
            ) from error
        return expansion

    def _generate(self, system_prompt: str, user_text: str, images: list[Image.Image], rng: np.random.Generator) -> str:
        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": user_text}]
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image.convert("RGB") for image in images], return_tensors="np")
        pixel_values = image_grid_thw = None
        if images:
            pixel_values = mx.array(inputs["pixel_values"])
            image_grid_thw = mx.array(inputs["image_grid_thw"])
        stop = self.sampling["eos_token_id"]
        tokens = self.llm.generate(
            mx.array(inputs["input_ids"]),
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            max_new_tokens=Ideogram46MagicPrompt.MAX_NEW_TOKENS,
            stop_token_ids=tuple(stop if isinstance(stop, list) else [stop]),
            pick=lambda logits: Ideogram46MagicPrompt.sample(logits, self.sampling, rng),
        )
        if len(tokens) >= Ideogram46MagicPrompt.MAX_NEW_TOKENS:
            raise RuntimeError(f"The magic prompt ran past {Ideogram46MagicPrompt.MAX_NEW_TOKENS} tokens; the answer is cut off.")  # fmt: off
        mx.clear_cache()
        return self.processor.tokenizer.decode(tokens, skip_special_tokens=True)

    @staticmethod
    def sample(logits: mx.array, sampling: dict, rng: np.random.Generator) -> int:
        # transformers' order: temperature, then top-k, then top-p (the smallest set whose mass reaches top_p).
        if not sampling.get("do_sample", False):
            return int(mx.argmax(logits).item())
        scores = np.asarray(logits.astype(mx.float32), dtype=np.float64) / sampling.get("temperature", 1.0)
        top_k = sampling.get("top_k") or 0
        order = np.argsort(-scores, kind="stable")
        if 0 < top_k < scores.size:
            order = order[:top_k]
        probs = np.exp(scores[order] - scores[order[0]])
        probs /= probs.sum()
        top_p = sampling.get("top_p", 1.0)
        if top_p < 1.0:
            keep = int(np.searchsorted(np.cumsum(probs), top_p, side="left")) + 1
            order, probs = order[:keep], probs[:keep] / probs[:keep].sum()
        return int(rng.choice(order, p=probs))

    @staticmethod
    def _load_llm(root: Path, lora_dir: Path, quantize: int | None) -> QwenImage21TextEncoder:
        config = json.loads((root / "text_encoder" / "config.json").read_text())
        if "text_config" not in config or "vision_config" not in config:
            raise ValueError(f"{root / 'text_encoder'} is not a Qwen3-VL checkpoint with a vision tower.")
        text = config["text_config"]
        rope = text.get("rope_parameters", {})
        text.setdefault("rope_theta", rope.get("rope_theta"))
        text.setdefault("rope_scaling", {"mrope_section": rope.get("mrope_section")})
        llm = QwenImage21TextEncoder(config)

        weights: dict[str, mx.array] = {}
        for file in sorted((root / "text_encoder").glob("*.safetensors")):
            weights.update(mx.load(str(file)))
        weights.update(mx.load(str(lora_dir / "lm_head.safetensors")))
        weights = {key: Qwen3VLMultimodal.vision_weight(key, value) for key, value in weights.items()}
        # update() rejects a weight the model does not have, not one the files do not have: a text encoder
        # with a shard missing would run on random weights. The rotary frequencies are computed, not stored.
        absent = [
            name for name, _ in tree_flatten(llm.parameters()) if name not in weights and not name.endswith(".inv_freq")
        ]
        if absent:
            raise ValueError(
                f"{root / 'text_encoder'} and the magic prompt's output head lack {len(absent)} weights of "
                f"Qwen3-VL, the first is {absent[0]}."
            )
        llm.update(tree_unflatten(list(weights.items())), strict=True)
        del weights
        if quantize is not None:
            # The adapter is trained on the full-precision weights and stays in float; only the base is packed.
            nn.quantize(llm, bits=quantize, class_predicate=Ideogram46MagicPrompt._quantized)
            # The weights are still lazy reads of the files. One layer at a time, so that the full-precision
            # model is never in memory as a whole.
            for _, module in llm.named_modules():
                if isinstance(module, nn.QuantizedLinear):
                    mx.eval(module.parameters())
        Ideogram46MagicPrompt._attach_adapter(llm, lora_dir)
        llm.has_generation_head = True
        mx.eval(llm.parameters())
        return llm

    @staticmethod
    def _quantized(path: str, module: nn.Module) -> bool:
        # The output head stays in float, and so does a layer whose width the 64-wide groups do not divide
        # (the vision MLP, 4304).
        return isinstance(module, nn.Linear) and not path.startswith("lm_head") and module.weight.shape[-1] % 64 == 0

    @staticmethod
    def _attach_adapter(llm: nn.Module, lora_dir: Path) -> None:
        config = json.loads((lora_dir / "adapter_config.json").read_text())
        unsupported = [
            key
            for key in ("use_dora", "use_rslora", "fan_in_fan_out", "lora_bias", "rank_pattern", "alpha_pattern")
            if config.get(key)
        ]
        if unsupported:
            raise ValueError(f"The magic prompt adapter uses {unsupported}, which is not supported.")
        scale = config["lora_alpha"] / config["r"]
        pairs: dict[str, dict[str, mx.array]] = {}
        prefix = Ideogram46MagicPrompt.ADAPTER_KEY_PREFIX
        for key, tensor in mx.load(str(lora_dir / "adapter_model.safetensors")).items():
            match = re.fullmatch(re.escape(prefix) + r"(.+)\.(lora_A|lora_B)\.weight", key)
            if match is None:
                raise ValueError(f"Unexpected magic prompt adapter key {key}")
            pairs.setdefault(match.group(1), {})[match.group(2)] = tensor
        modules = dict(llm.named_modules())
        dtype = llm.lm_head.weight.dtype
        for path, pair in pairs.items():
            if set(pair) != {"lora_A", "lora_B"} or path not in modules:
                raise ValueError(f"The magic prompt adapter does not fit the text encoder at {path}")
            ranks = (pair["lora_A"].shape[0], pair["lora_B"].shape[1])
            if ranks != (config["r"], config["r"]):
                raise ValueError(
                    f"The magic prompt adapter has rank {ranks} at {path}, its configuration says {config['r']}"
                )
            parent_path, _, name = path.rpartition(".")
            base = modules[path]
            lora = LoRALinear.from_linear(base, r=pair["lora_A"].shape[0], scale=scale)
            if (pair["lora_A"].shape[1], pair["lora_B"].shape[0]) != (lora.lora_A.shape[0], lora.lora_B.shape[1]):
                raise ValueError(f"The magic prompt adapter does not fit the text encoder at {path}")
            # PEFT stores A as (r, in) and B as (out, r); LoRALinear multiplies x @ A @ B in the activation dtype.
            # The file is float32: cast once here, not on every token.
            lora.lora_A = pair["lora_A"].T.astype(dtype)
            lora.lora_B = pair["lora_B"].T.astype(dtype)
            setattr(modules[parent_path], name, lora)
