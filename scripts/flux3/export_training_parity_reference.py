import argparse
import functools
import hashlib
import importlib.util
import json
import platform
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
from torch import nn


class ReferenceLoRA(nn.Module):
    def __init__(self, linear: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = linear
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(0.08 * torch.randn(rank, linear.in_features))
        self.lora_B = nn.Parameter(0.05 * torch.randn(linear.out_features, rank))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * nn.functional.linear(nn.functional.linear(x, self.lora_A), self.lora_B)


class TrainingParityExporter:
    REVISION = "bfc8889a4497f846416f253a3972a1941ac698b9"
    SOURCE_SHA256 = "d4c0d2aea5282ae63ac32a1f3029a738ddab951bb1033d6f3a2e9bd192c89934"
    SOURCE_URL = f"https://raw.githubusercontent.com/black-forest-labs/flux-3-image-klein/{REVISION}/src/flux3/dit.py"
    SEED = 20261028
    CONFIG = {
        "in_channels": 8,
        "cond_in_channels": 8,
        "joint_attention_dim": 16,
        "num_layers": 1,
        "num_single_layers": 2,
        "num_attention_heads": 4,
        "attention_head_dim": 8,
        "mlp_ratio": 2.0,
        "axes_dims_rope": [2, 2, 2, 2],
        "timestep_channels": 256,
        "flow_map": False,
    }
    SIGMAS = {"low": 0.203125, "mid": 0.625, "high": 0.875}
    BLOCK_PARTS = {"q_proj", "k_proj", "v_proj", "attn_out", "mlp_in", "mlp_out"}
    GLOBAL_TARGETS = {
        "txt_in",
        "time_in.in_layer",
        "time_in.out_layer",
        "final_layer.image.linear",
        "final_layer.image.adaLN_modulation.1",
    }

    @staticmethod
    def export(reference_path: Path, output: Path) -> None:
        if not torch.backends.mps.is_available():
            raise RuntimeError("Export this reference on MPS; the fixture comparison does not execute PyTorch.")
        reference = TrainingParityExporter._load_reference(reference_path)
        torch.set_float32_matmul_precision("highest")
        torch.manual_seed(TrainingParityExporter.SEED)
        model = reference.DiT(flow_map=False).eval()
        for name, parameter in model.named_parameters():
            if name.endswith("_norm.scale"):
                with torch.no_grad():
                    parameter.copy_(1.0 + 0.1 * torch.randn_like(parameter))
            parameter.requires_grad_(False)
        arrays = {f"weight/{name}": value.detach().numpy().copy() for name, value in model.state_dict().items()}
        targets = TrainingParityExporter._inject(model)
        for name, module in model.named_modules():
            if isinstance(module, ReferenceLoRA):
                arrays[f"lora/{name}/A"] = module.lora_A.detach().numpy().copy()
                arrays[f"lora/{name}/B"] = module.lora_B.detach().numpy().copy()
        model.to("mps")
        inputs = TrainingParityExporter._inputs()
        arrays.update({f"input/{name}": value for name, value in inputs.items()})
        clean, noise = (torch.from_numpy(inputs[name]).to("mps") for name in ("clean", "noise"))
        for label, sigma in TrainingParityExporter.SIGMAS.items():
            model.zero_grad(set_to_none=True)
            packed = TrainingParityExporter._pack(reference, inputs, (1.0 - sigma) * clean + sigma * noise, sigma)
            prediction = model(packed)
            loss = (prediction - (noise - clean)).square().mean()
            loss.backward()
            arrays[f"case/{label}/sigma"] = np.array(sigma, dtype=np.float32)
            arrays[f"case/{label}/prediction"] = prediction.detach().cpu().numpy().copy()
            arrays[f"case/{label}/loss"] = loss.detach().cpu().numpy().copy()
            for name, module in model.named_modules():
                if isinstance(module, ReferenceLoRA):
                    for factor in ("A", "B"):
                        grad = getattr(module, f"lora_{factor}").grad
                        if grad is None or not bool(torch.isfinite(grad).all()) or not bool(torch.any(grad != 0)):
                            raise RuntimeError(
                                f"Missing, non-finite or zero reference gradient: {label}/{name}/{factor}"
                            )
                        arrays[f"case/{label}/gradient/{name}/{factor}"] = grad.detach().cpu().numpy().copy()
        metadata = {
            "schema": 1,
            "source_url": TrainingParityExporter.SOURCE_URL,
            "reference_revision": TrainingParityExporter.REVISION,
            "reference_sha256": TrainingParityExporter.SOURCE_SHA256,
            "torch_version": torch.__version__,
            "device": "mps",
            "platform": platform.platform(),
            "seed": TrainingParityExporter.SEED,
            "config": TrainingParityExporter.CONFIG,
            "targets": targets,
            "cases": list(TrainingParityExporter.SIGMAS),
            "adaptations": ["tiny model size constants", "constant float64 RoPE on CPU, rotations returned to MPS"],
            "objective": "mean((velocity - (noise - clean)) ** 2)",
        }
        arrays["metadata"] = np.array(json.dumps(metadata, sort_keys=True))
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("wb") as fixture:
            np.savez_compressed(fixture, **arrays)
        size = output.stat().st_size
        if size >= 2_000_000:
            raise RuntimeError("Reference fixture exceeds the 2 MB budget")
        print(
            json.dumps(
                {
                    "output": str(output),
                    "bytes": size,
                    "lora_layers": len(targets),
                    "gradients_per_case": 2 * len(targets),
                    "losses": {label: float(arrays[f"case/{label}/loss"]) for label in TrainingParityExporter.SIGMAS},
                },
                indent=2,
            )
        )

    @staticmethod
    def _load_reference(path: Path) -> ModuleType:
        if hashlib.sha256(path.read_bytes()).hexdigest() != TrainingParityExporter.SOURCE_SHA256:
            raise ValueError(f"BFL dit.py must match pinned source: {TrainingParityExporter.SOURCE_URL}")
        spec = importlib.util.spec_from_file_location("flux3_bfl_training_reference", path)
        if spec is None or spec.loader is None:
            raise RuntimeError("Could not import BFL source")
        reference = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = reference
        spec.loader.exec_module(reference)
        reference.HIDDEN, reference.HEADS = 32, 4
        reference.DEPTH, reference.DEPTH_SINGLE = 1, 2
        reference.AXES_DIM, reference.MLP_RATIO = (2, 2, 2, 2), 2.0
        reference.IN_CHANNELS = {"image": 8, "image_cond": 8, "text": 16}
        # MPS has no float64; ids are fixed, so only the constant positional calculation moves to the host.
        reference.rope = functools.partial(TrainingParityExporter._host_rope, reference.rope)
        return reference

    @staticmethod
    def _host_rope(original, pos: torch.Tensor, dim: int, theta: int) -> torch.Tensor:
        return original(pos.cpu(), dim, theta).to(pos.device)

    @staticmethod
    def _inject(model: nn.Module) -> list[dict]:
        targets = []
        for name, linear in list(model.named_modules()):
            if not isinstance(linear, nn.Linear):
                continue
            block = name.startswith(("content_mode_blocks.image.", "txt_mode_blocks.", "single_blocks."))
            if not (
                block
                and name.rsplit(".", 1)[-1] in TrainingParityExporter.BLOCK_PARTS
                or name in TrainingParityExporter.GLOBAL_TARGETS
            ):
                continue
            rank, alpha = (5, 0.3) if name.startswith("single_blocks.") else (3, 1.3)
            if name in TrainingParityExporter.GLOBAL_TARGETS:
                rank, alpha = 2, 3.0
            parent_name, _, child = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child, ReferenceLoRA(linear, rank, alpha))
            targets.append({"name": name, "rank": rank, "alpha": alpha})
        return targets

    @staticmethod
    def _inputs() -> dict[str, np.ndarray]:
        rng = np.random.default_rng(TrainingParityExporter.SEED + 1)
        clean = rng.standard_normal((6, 8)).astype(np.float32)
        noise = rng.standard_normal((6, 8)).astype(np.float32)
        # Training latents/noise have bf16 values with fp32 interpolation state.
        clean = torch.from_numpy(clean).bfloat16().float().numpy()
        noise = torch.from_numpy(noise).bfloat16().float().numpy()
        image_ids = np.array([[0, y * 0.5, x * 0.5, 0] for y in range(2) for x in range(3)], dtype=np.float32)
        text_ids = np.zeros((4, 4), dtype=np.float32)
        text_ids[:, 3] = np.arange(4)
        return {
            "clean": clean,
            "noise": noise,
            "text": rng.standard_normal((4, 16)).astype(np.float32),
            "image_ids": image_ids,
            "text_ids": text_ids,
        }

    @staticmethod
    def _pack(reference: ModuleType, inputs: dict, noisy: torch.Tensor, sigma: float):
        image_count, text_count = inputs["clean"].shape[0], inputs["text"].shape[0]
        return reference.Packed(
            data={
                "image": noisy,
                "image_cond": noisy.new_empty((0, 8)),
                "text": torch.from_numpy(inputs["text"]).to("mps"),
            },
            ids={
                "image": torch.from_numpy(inputs["image_ids"]).to("mps"),
                "image_cond": noisy.new_empty((0, 4)),
                "text": torch.from_numpy(inputs["text_ids"]).to("mps"),
            },
            timesteps={
                "image": noisy.new_full((image_count,), sigma),
                "image_cond": noisy.new_empty((0,)),
                "text": noisy.new_zeros((text_count,)),
            },
            mode_indices={"image": [(0, image_count)], "image_cond": [(0, 0)], "text": [(0, text_count)]},
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export tiny FLUX 3 Base training loss and gradients from pinned BFL source"
    )
    parser.add_argument("--bfl-dit", type=Path, required=True, help="External, unmodified pinned src/flux3/dit.py")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    TrainingParityExporter.export(args.bfl_dit, args.output)


if __name__ == "__main__":
    main()
