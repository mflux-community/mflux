import mlx.core as mx
import pytest
from mlx import nn
from mlx.utils import tree_flatten

from mflux.models.common.training.trainer import TrainingTrainer
from tests.training.helpers.flux3_tiny import Flux3Tiny


class _CheckpointRun:
    @staticmethod
    def model(*, num_layers: int, num_single_layers: int) -> nn.Module:
        transformer = Flux3Tiny.transformer(
            num_layers=num_layers, num_single_layers=num_single_layers, heads=4, head_dim=32
        )
        Flux3Tiny.inject(
            transformer, Flux3Tiny.targets(num_layers=num_layers, num_single_layers=num_single_layers), b_seed=10
        )
        model = nn.Module()
        model.transformer = transformer
        model.freeze()
        for lora in Flux3Tiny.loras(transformer):
            lora.unfreeze(keys=["lora_A", "lora_B"], recurse=False)
        return model

    @staticmethod
    def run(model: nn.Module, inputs: dict, *, checkpointing: bool, ordered: bool) -> tuple[float, dict, int]:
        # Same peak-measurement recipe as tests/training/test_gradient_checkpointing.py: wait for earlier
        # releases, then measure under a memory limit that is always exceeded, so the peak is what this
        # step keeps alive at once.
        model.transformer.gradient_checkpointing = checkpointing
        mx.synchronize()
        previous_limit = mx.set_memory_limit(1)
        try:
            mx.reset_peak_memory()
            value_and_grad = nn.value_and_grad(model, lambda m, i: m.transformer(**i).square().mean())
            loss, grads = value_and_grad(model, inputs)
            if ordered:
                TrainingTrainer._evaluate_backward_in_block_order(loss, grads)
            else:
                mx.eval(loss, grads)
            return float(loss), dict(tree_flatten(grads)), mx.get_peak_memory()
        finally:
            mx.set_memory_limit(previous_limit)


@pytest.mark.fast
def test_flux3_checkpointing_matches_stock_loss_and_gradients(monkeypatch):
    Flux3Tiny.use_float32(monkeypatch)
    model = _CheckpointRun.model(num_layers=2, num_single_layers=4)
    inputs = Flux3Tiny.inputs(height=8, width=8, text_tokens=8)

    stock_loss, stock_grads, _ = _CheckpointRun.run(model, inputs, checkpointing=False, ordered=False)
    ckpt_loss, ckpt_grads, _ = _CheckpointRun.run(model, inputs, checkpointing=True, ordered=True)

    assert ckpt_loss == pytest.approx(stock_loss, rel=1e-5)
    assert ckpt_grads.keys() == stock_grads.keys()
    # 3 block groups x 2 or 4 blocks x 6 linears x (lora_A, lora_B)
    assert len(stock_grads) == (2 + 2 + 4) * 6 * 2
    for path, stock_grad in stock_grads.items():
        assert mx.allclose(ckpt_grads[path], stock_grad, rtol=1e-3, atol=1e-6).item(), path


@pytest.mark.fast
def test_flux3_checkpointing_with_ordered_backward_cuts_peak_memory():
    model = _CheckpointRun.model(num_layers=2, num_single_layers=12)
    inputs = Flux3Tiny.inputs(height=16, width=32, text_tokens=16)

    stock_peak = _CheckpointRun.run(model, inputs, checkpointing=False, ordered=False)[2]
    ckpt_peak = _CheckpointRun.run(model, inputs, checkpointing=True, ordered=False)[2]
    ordered_peak = _CheckpointRun.run(model, inputs, checkpointing=True, ordered=True)[2]

    # Unlike FLUX.2, tree-order evaluation already keeps most of the saving here (about 0.30x of the stock
    # peak at this size, against 0.58x for the FLUX.2 test model); the ordered walk brings it to about 0.25x.
    assert ordered_peak < 0.35 * stock_peak
    assert ordered_peak < 0.9 * ckpt_peak


@pytest.mark.fast
def test_flux3_checkpointing_flag_off_leaves_the_forward_unchanged(monkeypatch):
    Flux3Tiny.use_float32(monkeypatch)
    transformer = Flux3Tiny.transformer(num_layers=1, num_single_layers=2)
    inputs = Flux3Tiny.inputs()

    stock = transformer(**inputs)
    transformer.gradient_checkpointing = True
    checkpointed = transformer(**inputs)

    assert mx.array_equal(stock, checkpointed).item()


@pytest.mark.fast
def test_block_prefix_groups_flux3_grads_by_block():
    prefix = TrainingTrainer._BLOCK_PREFIX
    assert (
        prefix.match("transformer.mode_blocks.image.3.attn.to_q.lora_A").group(1) == "transformer.mode_blocks.image.3"
    )
    assert prefix.match("transformer.mode_blocks.image_cond.0.ff.linear_in.lora_B").group(1) == "transformer.mode_blocks.image_cond.0"  # fmt: off
    assert prefix.match("transformer.txt_mode_blocks.4.attn.to_out.lora_A").group(1) == "transformer.txt_mode_blocks.4"
    assert prefix.match("transformer.single_transformer_blocks.27.ff.linear_out.lora_B").group(1) == "transformer.single_transformer_blocks.27"  # fmt: off
    assert prefix.match("transformer.context_embedder.lora_A") is None
