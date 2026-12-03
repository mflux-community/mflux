import ast
import gc
import importlib
import logging
import os
import select
import signal
import subprocess
import sys
import threading
import time
import tomllib
import weakref
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import pytest

from mflux.callbacks.callback_manager import CallbackManager
from mflux.callbacks.callback_registry import CallbackRegistry
from mflux.callbacks.instances.battery_saver import BatterySaver
from mflux.callbacks.instances.memory_saver import MemorySaver
from mflux.callbacks.shutdown_state import ShutdownState
from mflux.cli.graceful_shutdown import GracefulShutdown
from mflux.models.common.config.config import Config
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.tokenizer.tokenizer_loader import TokenizerLoader
from mflux.models.common.weights.loading.weight_definition import ComponentDefinition, TokenizerDefinition
from mflux.models.common.weights.loading.weight_loader import WeightLoader
from mflux.utils.exceptions import StopImageGenerationException
from mflux.utils.prompt_util import PromptUtil

REPO_ROOT = Path(__file__).resolve().parents[2]
NON_GENERATION_SCRIPTS = {
    "mflux-capabilities",
    "mflux-check",
    "mflux-completions",
    "mflux-info",
    "mflux-inspire-fibo",
    "mflux-lora-library",
    "mflux-refine-fibo",
    "mflux-save",
    "mflux-save-depth",
    "mflux-train",
}


class _DummyModel:
    def __init__(self) -> None:
        self.callbacks = CallbackRegistry()
        self.text_encoder = object()
        self.transformer = object()
        self.vae = object()
        self.tiling_config = None
        self.prompt_cache = {"hello": object()}
        self.tokenizers = {"default": object()}


class _RecordingCallback:
    def __init__(self) -> None:
        self.events: list[str] = []
        self.interrupt_steps: list[int] = []

    def call_before_loop(self, **kwargs) -> None:
        self.events.append("before_loop")

    def call_in_loop(self, **kwargs) -> None:
        self.events.append("in_loop")

    def call_after_loop(self, **kwargs) -> None:
        self.events.append("after_loop")

    def call_interrupt(self, **kwargs) -> None:
        self.events.append("interrupt")
        self.interrupt_steps.append(kwargs["t"])


def _config(steps: int = 4) -> Config:
    return Config(
        width=256,
        height=256,
        guidance=1.0,
        scheduler="linear",
        model_config=ModelConfig.z_image_turbo(),
        num_inference_steps=steps,
    )


def _cli_args(*, prompt: str = "a fox", seeds: list[int] | None = None) -> Namespace:
    return Namespace(
        battery_percentage_stop_limit=0,
        stepwise_image_output_dir=None,
        low_ram=False,
        mlx_cache_limit_gb=None,
        seed=seeds or [1],
        prompt=prompt,
        prompt_file=None,
    )


def _read_line_with_deadline(proc: subprocess.Popen[str], deadline: float) -> str:
    assert proc.stdout is not None
    fd = proc.stdout.fileno()
    buf = bytearray()
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise AssertionError("Timed out waiting for subprocess stdout line")
        ready, _, _ = select.select([fd], [], [], remaining)
        if not ready:
            raise AssertionError("Timed out waiting for subprocess stdout line")
        ch = os.read(fd, 1)
        if not ch:
            return buf.decode("utf-8", errors="replace")
        buf.extend(ch)
        if ch == b"\n":
            return buf.decode("utf-8", errors="replace")


def _reap_subprocess(proc: subprocess.Popen[str] | subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None and not stream.closed:
            stream.close()


@pytest.mark.fast
def test_sigterm_sets_flag_exits_143_and_restores_previous_handler():
    original = signal.getsignal(signal.SIGTERM)
    with (
        patch("mflux.cli.graceful_shutdown.mx.synchronize"),
        patch("mflux.cli.graceful_shutdown.mx.clear_cache"),
        pytest.raises(SystemExit) as exc_info,
    ):
        with GracefulShutdown() as shutdown:
            assert ShutdownState.is_active() is True
            assert ShutdownState.is_requested() is False
            assert signal.getsignal(signal.SIGTERM) != original

            os.kill(os.getpid(), signal.SIGTERM)

            assert shutdown.cancelled is True
            assert shutdown.exit_code == 128 + signal.SIGTERM
            assert ShutdownState.is_requested() is True

    assert exc_info.value.code == 128 + signal.SIGTERM
    assert signal.getsignal(signal.SIGTERM) == original
    assert ShutdownState.is_active() is False
    assert ShutdownState.is_requested() is False


@pytest.mark.fast
def test_cleanup_execution_order_and_model_collection():
    events: list[str] = []
    real_gc_collect = gc.collect
    real_signal = signal.signal
    model_ref: list[weakref.ReferenceType[_DummyModel]] = []

    def fake_sync() -> None:
        events.append("sync")

    def fake_gc(*args, **kwargs):
        events.append("gc")
        return real_gc_collect(*args, **kwargs)

    def fake_clear() -> None:
        events.append("clear_cache")

    def tracking_signal(sig, handler):
        if sig == signal.SIGTERM and events and events[0] == "sync":
            events.append("restore_signal")
        return real_signal(sig, handler)

    @GracefulShutdown.cli_entrypoint
    def fake_main() -> None:
        model = _DummyModel()
        model_ref.append(weakref.ref(model))
        CallbackManager.register_callbacks(args=_cli_args(), model=model, latent_creator=None)

    orig_release = GracefulShutdown._release_references

    def tracking_release(self: GracefulShutdown) -> None:
        saver = self._memory_saver
        orig_release(self)
        assert saver is not None and saver.model is None
        assert self._model is None and self._memory_saver is None
        events.append("release_refs")

    with (
        patch("mflux.cli.graceful_shutdown.mx.synchronize", side_effect=fake_sync),
        patch("mflux.cli.graceful_shutdown.gc.collect", side_effect=fake_gc),
        patch("mflux.cli.graceful_shutdown.mx.clear_cache", side_effect=fake_clear),
        patch("mflux.cli.graceful_shutdown.signal.signal", side_effect=tracking_signal),
        patch.object(GracefulShutdown, "_release_references", tracking_release),
    ):
        fake_main()

    assert events == ["sync", "release_refs", "gc", "clear_cache", "restore_signal"]
    assert model_ref[0]() is None


@pytest.mark.fast
def test_first_sigterm_during_normal_exit_cleanup_exits_143():
    original_handler = signal.getsignal(signal.SIGTERM)

    def sigterm_during_sync() -> None:
        os.kill(os.getpid(), signal.SIGTERM)

    @GracefulShutdown.cli_entrypoint
    def fake_main() -> None:
        model = _DummyModel()
        CallbackManager.register_callbacks(args=_cli_args(), model=model, latent_creator=None)

    with (
        patch("mflux.cli.graceful_shutdown.mx.synchronize", side_effect=sigterm_during_sync),
        patch("mflux.cli.graceful_shutdown.mx.clear_cache"),
        pytest.raises(SystemExit) as exc_info,
    ):
        fake_main()

    assert exc_info.value.code == 128 + signal.SIGTERM
    assert signal.getsignal(signal.SIGTERM) == original_handler


@pytest.mark.fast
def test_cleanup_continues_after_failures_logs_warnings_and_preserves_original_exception(caplog):
    original_handler = signal.getsignal(signal.SIGTERM)
    events: list[str] = []
    model = _DummyModel()
    saver = MemorySaver(model=model, cache_limit_bytes=None)

    def failing_sync() -> None:
        events.append("sync")
        raise RuntimeError("sync boom")

    def tracking_gc(*args, **kwargs):
        events.append("gc")
        return 0

    def failing_clear() -> None:
        events.append("clear_cache")
        raise RuntimeError("clear boom")

    with (
        caplog.at_level(logging.WARNING, logger="mflux.cli.graceful_shutdown"),
        patch("mflux.cli.graceful_shutdown.mx.synchronize", side_effect=failing_sync),
        patch("mflux.cli.graceful_shutdown.gc.collect", side_effect=tracking_gc),
        patch("mflux.cli.graceful_shutdown.mx.clear_cache", side_effect=failing_clear),
        pytest.raises(ValueError, match="original failure"),
    ):
        with GracefulShutdown() as shutdown:
            shutdown.track(model=model, memory_saver=saver)
            raise ValueError("original failure")

    assert events == ["sync", "gc", "clear_cache"]
    assert saver.model is None
    assert signal.getsignal(signal.SIGTERM) == original_handler
    assert "MLX synchronize failed during shutdown: sync boom" in caplog.text
    assert "MLX clear_cache failed during shutdown: clear boom" in caplog.text


@pytest.mark.fast
def test_uncaught_stop_generation_exception_on_sigterm_exits_143(capsys):
    @GracefulShutdown.cli_entrypoint
    def fake_main() -> None:
        os.kill(os.getpid(), signal.SIGTERM)
        ShutdownState.raise_if_requested()

    with (
        patch("mflux.cli.graceful_shutdown.mx.synchronize"),
        patch("mflux.cli.graceful_shutdown.mx.clear_cache"),
        pytest.raises(SystemExit) as exc_info,
    ):
        fake_main()

    assert exc_info.value.code == 128 + signal.SIGTERM
    assert "Stopping image generation (SIGTERM)" in capsys.readouterr().out


@pytest.mark.fast
def test_unrelated_exception_is_not_masked_by_sigterm():
    original_handler = signal.getsignal(signal.SIGTERM)

    @GracefulShutdown.cli_entrypoint
    def fake_main() -> None:
        os.kill(os.getpid(), signal.SIGTERM)
        raise RuntimeError("unrelated failure")

    with (
        patch("mflux.cli.graceful_shutdown.mx.synchronize"),
        patch("mflux.cli.graceful_shutdown.mx.clear_cache"),
        pytest.raises(RuntimeError, match="unrelated failure"),
    ):
        fake_main()

    assert signal.getsignal(signal.SIGTERM) == original_handler


@pytest.mark.fast
def test_sigint_outside_loop_propagates_and_cleans_up():
    events: list[str] = []

    @GracefulShutdown.cli_entrypoint
    def fake_main() -> None:
        raise KeyboardInterrupt

    with (
        patch("mflux.cli.graceful_shutdown.mx.synchronize", side_effect=lambda: events.append("sync")),
        patch("mflux.cli.graceful_shutdown.mx.clear_cache", side_effect=lambda: events.append("clear")),
        pytest.raises(KeyboardInterrupt),
    ):
        fake_main()

    assert events == ["sync", "clear"]


@pytest.mark.fast
def test_sigterm_during_model_load_cancels_at_register_callbacks_and_frees_model(capsys):
    model_ref: list[weakref.ReferenceType[_DummyModel]] = []

    @GracefulShutdown.cli_entrypoint
    def fake_main() -> None:
        model = _DummyModel()
        model_ref.append(weakref.ref(model))
        os.kill(os.getpid(), signal.SIGTERM)
        CallbackManager.register_callbacks(args=_cli_args(), model=model, latent_creator=None)
        pytest.fail("Generation should not start after SIGTERM during model load")

    with (
        patch("mflux.cli.graceful_shutdown.mx.synchronize"),
        patch("mflux.cli.graceful_shutdown.mx.clear_cache"),
        pytest.raises(SystemExit) as exc_info,
    ):
        fake_main()

    assert exc_info.value.code == 128 + signal.SIGTERM
    assert "Stopping image generation (SIGTERM)" in capsys.readouterr().out
    assert model_ref[0]() is None


@pytest.mark.fast
def test_weight_loader_stops_between_components_on_sigterm(tmp_path):
    loaded_components: list[str] = []

    class _FakeWeightDef:
        @staticmethod
        def get_components() -> list[ComponentDefinition]:
            return [
                ComponentDefinition(name="vae", hf_subdir="vae"),
                ComponentDefinition(name="transformer", hf_subdir="transformer"),
            ]

        @staticmethod
        def get_download_patterns() -> list[str]:
            return ["*.safetensors"]

    def fake_load_component(root_path, component, raw_weights_cache, save_subdir):
        loaded_components.append(component.name)
        if component.name == "vae":
            os.kill(os.getpid(), signal.SIGTERM)
        return {}, None, None

    with (
        patch("mflux.cli.graceful_shutdown.mx.synchronize"),
        patch("mflux.cli.graceful_shutdown.mx.clear_cache"),
        patch("mflux.models.common.weights.loading.weight_loader.PathResolution.resolve", return_value=tmp_path),
        patch.object(WeightLoader, "_load_component", side_effect=fake_load_component),
        pytest.raises(SystemExit) as exc_info,
    ):
        with GracefulShutdown():
            WeightLoader.load(weight_definition=_FakeWeightDef, model_path=str(tmp_path))

    assert exc_info.value.code == 128 + signal.SIGTERM
    assert loaded_components == ["vae"]


@pytest.mark.fast
def test_tokenizer_loader_stops_after_download_without_being_swallowed(tmp_path):
    definition = TokenizerDefinition(
        name="tok",
        hf_subdir="tokenizer",
        tokenizer_class="AutoTokenizer",
        encoder_class=object,
    )

    def fake_snapshot_download(**kwargs):
        os.kill(os.getpid(), signal.SIGTERM)
        return str(tmp_path)

    with (
        patch("mflux.cli.graceful_shutdown.mx.synchronize"),
        patch("mflux.cli.graceful_shutdown.mx.clear_cache"),
        patch("mflux.models.common.tokenizer.tokenizer_loader.snapshot_download", side_effect=fake_snapshot_download),
        patch.object(
            TokenizerLoader, "_inspect_primary_path", side_effect=AssertionError("should stop before inspect")
        ),
        pytest.raises(SystemExit) as exc_info,
    ):
        with GracefulShutdown():
            TokenizerLoader.load(definition=definition, model_path="org/repo")

    assert exc_info.value.code == 128 + signal.SIGTERM


@pytest.mark.fast
def test_fibo2_skips_model_load_when_sigterm_arrives_during_expand_prompt(monkeypatch):
    from mflux.models.fibo2.cli import fibo2_generate as fibo2_cli

    def expand_then_sigterm(prompt: str, quantize: int | None) -> str:
        os.kill(os.getpid(), signal.SIGTERM)
        return '{"short_description": "a fox"}'

    def fail_load(args):
        pytest.fail("Fibo2Command.load should not run after SIGTERM during --expand-prompt")

    monkeypatch.setattr(
        sys,
        "argv",
        ["mflux-generate-fibo2", "--expand-prompt", "--prompt", "a fox"],
    )
    monkeypatch.setattr(fibo2_cli.Fibo2Command, "expand_prompt", staticmethod(expand_then_sigterm))
    monkeypatch.setattr(fibo2_cli.Fibo2Command, "load", staticmethod(fail_load))

    with (
        patch("mflux.cli.graceful_shutdown.mx.synchronize"),
        patch("mflux.cli.graceful_shutdown.mx.clear_cache"),
        pytest.raises(SystemExit) as exc_info,
    ):
        fibo2_cli.main()

    assert exc_info.value.code == 128 + signal.SIGTERM


@pytest.mark.fast
def test_generation_context_in_loop_runs_interrupt_callbacks_and_skips_in_loop_on_sigterm():
    registry = CallbackRegistry()
    recorder = _RecordingCallback()
    registry.register(recorder)
    ctx = registry.start(seed=1, prompt="fox", config=_config(steps=6))

    with (
        patch("mflux.cli.graceful_shutdown.mx.synchronize"),
        patch("mflux.cli.graceful_shutdown.mx.clear_cache"),
        pytest.raises(SystemExit) as exc_info,
    ):
        with GracefulShutdown():
            os.kill(os.getpid(), signal.SIGTERM)
            with pytest.raises(StopImageGenerationException, match=r"step 2/6 \(SIGTERM\)"):
                ctx.in_loop(t=1, latents=None)

    assert exc_info.value.code == 128 + signal.SIGTERM
    assert recorder.events == ["interrupt"]
    assert recorder.interrupt_steps == [1]


@pytest.mark.fast
def test_generation_context_after_loop_dispatches_interruption_for_final_step_sigterm():
    registry = CallbackRegistry()
    recorder = _RecordingCallback()
    registry.register(recorder)
    ctx = registry.start(seed=1, prompt="fox", config=_config(steps=4))

    with (
        patch("mflux.cli.graceful_shutdown.mx.synchronize"),
        patch("mflux.cli.graceful_shutdown.mx.clear_cache"),
        pytest.raises(SystemExit) as exc_info,
    ):
        with GracefulShutdown():
            ctx.before_loop(latents=None)
            ctx.in_loop(t=3, latents=None)
            os.kill(os.getpid(), signal.SIGTERM)
            with pytest.raises(StopImageGenerationException, match=r"step 4/4 \(SIGTERM\)"):
                ctx.after_loop(latents=None)

    assert exc_info.value.code == 128 + signal.SIGTERM
    assert recorder.events == ["before_loop", "in_loop", "interrupt"]
    assert recorder.interrupt_steps == [3]


@pytest.mark.fast
def test_generation_context_before_and_after_loop_without_steps_cancel_on_sigterm():
    registry = CallbackRegistry()
    recorder = _RecordingCallback()
    registry.register(recorder)
    ctx = registry.start(seed=1, prompt="fox", config=_config(steps=4))

    with (
        patch("mflux.cli.graceful_shutdown.mx.synchronize"),
        patch("mflux.cli.graceful_shutdown.mx.clear_cache"),
        pytest.raises(SystemExit) as exc_info,
    ):
        with GracefulShutdown():
            os.kill(os.getpid(), signal.SIGTERM)
            with pytest.raises(StopImageGenerationException, match=r"Stopping image generation \(SIGTERM\)"):
                ctx.before_loop(latents=None)
            with pytest.raises(StopImageGenerationException, match=r"Stopping image generation \(SIGTERM\)"):
                ctx.after_loop(latents=None)

    assert exc_info.value.code == 128 + signal.SIGTERM
    assert recorder.events == []


@pytest.mark.fast
def test_cli_entrypoint_skips_mlx_teardown_on_pre_load_system_exit():
    events: list[str] = []

    @GracefulShutdown.cli_entrypoint
    def fake_main() -> None:
        raise SystemExit(0)

    with (
        patch("mflux.cli.graceful_shutdown.mx.synchronize", side_effect=lambda: events.append("sync")),
        patch("mflux.cli.graceful_shutdown.mx.clear_cache", side_effect=lambda: events.append("clear")),
        pytest.raises(SystemExit) as exc_info,
    ):
        fake_main()

    assert exc_info.value.code == 0
    assert events == []


@pytest.mark.fast
def test_outside_cli_callback_manager_memory_saver_and_worker_thread_isolation():
    original = signal.getsignal(signal.SIGTERM)
    model = _DummyModel()
    saver = CallbackManager.register_callbacks(args=_cli_args(), model=model, latent_creator=None)
    assert isinstance(saver, MemorySaver)
    assert [type(cb) for cb in model.callbacks.before_loop] == [BatterySaver, MemorySaver]
    assert model.callbacks.interrupt == []
    assert signal.getsignal(signal.SIGTERM) == original

    worker_results: dict[str, bool] = {}

    def worker() -> None:
        worker_results["active"] = ShutdownState.is_active()
        worker_results["requested"] = ShutdownState.is_requested()

    with (
        patch("mflux.cli.graceful_shutdown.mx.synchronize"),
        patch("mflux.cli.graceful_shutdown.mx.clear_cache"),
        pytest.raises(SystemExit),
    ):
        with GracefulShutdown():
            os.kill(os.getpid(), signal.SIGTERM)
            assert ShutdownState.is_requested() is True
            t = threading.Thread(target=worker)
            t.start()
            t.join(timeout=5)

    assert worker_results == {"active": False, "requested": False}
    assert PromptUtil.read_prompt(_cli_args(prompt="fox")) == "fox"


@pytest.mark.fast
def test_library_layers_do_not_import_graceful_shutdown_from_cli():
    offenders: list[str] = []
    for folder in ("callbacks", "utils", "models/common"):
        for path in sorted((REPO_ROOT / "src" / "mflux" / folder).rglob("*.py")):
            tree = ast.parse(path.read_text())
            forbidden = "mflux.cli" if folder == "callbacks" else "mflux.cli.graceful_shutdown"
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(forbidden):
                    offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.module}")
                elif isinstance(node, ast.Import):
                    offenders.extend(
                        f"{path.relative_to(REPO_ROOT)}:{alias.name}"
                        for alias in node.names
                        if alias.name.startswith(forbidden)
                    )
    assert offenders == []


@pytest.mark.fast
def test_subprocess_sigterm_exits_143_and_runs_interrupt_and_cleanup():
    script = """
import time
from argparse import Namespace
from mflux.callbacks.callback_manager import CallbackManager
from mflux.callbacks.callback_registry import CallbackRegistry
from mflux.cli.graceful_shutdown import GracefulShutdown
from mflux.models.common.config.config import Config
from mflux.models.common.config.model_config import ModelConfig
from mflux.utils.exceptions import StopImageGenerationException

class Recorder:
    def call_interrupt(self, **kwargs):
        print("INTERRUPT_CALLBACK_RAN", flush=True)

class Model:
    def __init__(self):
        self.callbacks = CallbackRegistry()
        self.tiling_config = None
        self.text_encoder = object()
        self.transformer = object()

@GracefulShutdown.cli_entrypoint
def main():
    model = Model()
    model.callbacks.register(Recorder())
    args = Namespace(
        battery_percentage_stop_limit=0,
        stepwise_image_output_dir=None,
        low_ram=False,
        mlx_cache_limit_gb=None,
        seed=[1],
    )
    saver = CallbackManager.register_callbacks(args=args, model=model, latent_creator=None)
    cfg = Config(width=256, height=256, guidance=1.0, scheduler="linear",
                 model_config=ModelConfig.z_image_turbo(), num_inference_steps=100)
    ctx = model.callbacks.start(seed=1, prompt="fox", config=cfg)
    try:
        ctx.before_loop(latents=None)
        print("READY", flush=True)
        t = 0
        while True:
            time.sleep(0.05)
            ctx.in_loop(t=t, latents=None)
            t += 1
    except StopImageGenerationException as exc:
        print(exc, flush=True)
    finally:
        if saver:
            print(saver.memory_stats(), flush=True)

main()
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        line = _read_line_with_deadline(proc, time.monotonic() + 10.0).strip()
        assert line == "READY"
        os.kill(proc.pid, signal.SIGTERM)
        out, err = proc.communicate(timeout=15)
        assert proc.returncode == 128 + signal.SIGTERM, err
        assert "INTERRUPT_CALLBACK_RAN" in out
        assert "Stopping image generation at step" in out
        assert "(SIGTERM)" in out
        assert "Peak MLX memory: " in out
    finally:
        _reap_subprocess(proc)


@pytest.mark.fast
def test_subprocess_second_sigterm_forces_immediate_exit_during_slow_step():
    script = """
import time
from argparse import Namespace
from mflux.callbacks.callback_manager import CallbackManager
from mflux.callbacks.callback_registry import CallbackRegistry
from mflux.cli.graceful_shutdown import GracefulShutdown

class Model:
    def __init__(self):
        self.callbacks = CallbackRegistry()
        self.tiling_config = None
        self.text_encoder = object()
        self.transformer = object()

@GracefulShutdown.cli_entrypoint
def main():
    model = Model()
    args = Namespace(
        battery_percentage_stop_limit=0,
        stepwise_image_output_dir=None,
        low_ram=False,
        mlx_cache_limit_gb=None,
        seed=[1],
    )
    CallbackManager.register_callbacks(args=args, model=model, latent_creator=None)
    print("IN_SLOW_STEP", flush=True)
    time.sleep(30)

main()
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert _read_line_with_deadline(proc, time.monotonic() + 10.0).strip() == "IN_SLOW_STEP"
        os.kill(proc.pid, signal.SIGTERM)
        time.sleep(0.15)
        assert proc.poll() is None  # First SIGTERM only sets flag while in the slow step.
        t0 = time.monotonic()
        os.kill(proc.pid, signal.SIGTERM)
        rc = proc.wait(timeout=10)
        elapsed = time.monotonic() - t0
        assert rc == -signal.SIGTERM
        assert elapsed < 3.0
    finally:
        _reap_subprocess(proc)


@pytest.mark.fast
def test_subprocess_second_sigterm_forces_immediate_exit_during_stalled_cleanup():
    script = """
import time
from unittest.mock import patch
from mflux.callbacks.shutdown_state import ShutdownState
from mflux.cli.graceful_shutdown import GracefulShutdown
from mflux.utils.exceptions import StopImageGenerationException

def stalled_sync():
    print("CLEANUP_SYNC_START", flush=True)
    time.sleep(30)

@GracefulShutdown.cli_entrypoint
def main():
    try:
        print("READY", flush=True)
        while True:
            time.sleep(0.05)
            ShutdownState.raise_if_requested()
    except StopImageGenerationException as exc:
        print(exc, flush=True)

with patch("mflux.cli.graceful_shutdown.mx.synchronize", side_effect=stalled_sync):
    main()
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 15.0
        assert _read_line_with_deadline(proc, deadline).strip() == "READY"
        os.kill(proc.pid, signal.SIGTERM)

        while True:
            line = _read_line_with_deadline(proc, deadline)
            assert line != "", "subprocess exited before entering cleanup"
            if line.strip() == "CLEANUP_SYNC_START":
                break

        t0 = time.monotonic()
        os.kill(proc.pid, signal.SIGTERM)
        rc = proc.wait(timeout=10)
        elapsed = time.monotonic() - t0
        assert rc == -signal.SIGTERM
        assert elapsed < 3.0
    finally:
        _reap_subprocess(proc)


@pytest.mark.fast
def test_subprocess_sigterm_cancels_blocking_stdin_read():
    script = """
from argparse import Namespace
from mflux.cli.graceful_shutdown import GracefulShutdown
from mflux.utils.prompt_util import PromptUtil

@GracefulShutdown.cli_entrypoint
def main():
    print("WAITING_STDIN", flush=True)
    PromptUtil.read_prompt(Namespace(prompt="-", prompt_file=None))

main()
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert _read_line_with_deadline(proc, time.monotonic() + 10.0).strip() == "WAITING_STDIN"
        time.sleep(0.15)
        t0 = time.monotonic()
        os.kill(proc.pid, signal.SIGTERM)
        # Wait while stdin remains open so cancellation must come from SIGTERM, not pipe EOF.
        returncode = proc.wait(timeout=10)
        elapsed = time.monotonic() - t0
        out = proc.stdout.read() if proc.stdout is not None else ""
        err = proc.stderr.read() if proc.stderr is not None else ""

        assert returncode == 128 + signal.SIGTERM, err
        assert "Stopping image generation (SIGTERM)" in out
        assert elapsed < 3.0
    finally:
        _reap_subprocess(proc)


@pytest.mark.fast
def test_subprocess_piped_stdin_reads_prompt_normally_under_graceful_shutdown():
    script = """
from argparse import Namespace
from mflux.cli.graceful_shutdown import GracefulShutdown
from mflux.utils.prompt_util import PromptUtil

@GracefulShutdown.cli_entrypoint
def main():
    print(PromptUtil.read_prompt(Namespace(prompt="-", prompt_file=None)), flush=True)

main()
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        out, err = proc.communicate(input="a red fox in snow\n", timeout=10)
        assert proc.returncode == 0, err
        assert out.strip() == "a red fox in snow"
    finally:
        _reap_subprocess(proc)


@pytest.mark.fast
def test_subprocess_piped_stdin_normalizes_crlf_and_cr_newlines():
    script = """
import json
from argparse import Namespace
from mflux.cli.graceful_shutdown import GracefulShutdown
from mflux.utils.prompt_util import PromptUtil

@GracefulShutdown.cli_entrypoint
def main():
    print(json.dumps(PromptUtil.read_prompt(Namespace(prompt="-", prompt_file=None))), flush=True)

main()
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        out, err = proc.communicate(input=b"line1\r\nline2\rline3\n", timeout=10)
        assert proc.returncode == 0, err
        assert out.decode("utf-8").strip() == '"line1\\nline2\\nline3"'
    finally:
        _reap_subprocess(proc)


@pytest.mark.fast
def test_subprocess_invalid_utf8_stdin_raises_unicode_decode_error():
    script = """
import sys
from argparse import Namespace
from mflux.cli.graceful_shutdown import GracefulShutdown
from mflux.utils.prompt_util import PromptUtil

sys.stdin.reconfigure(encoding="utf-8", errors="strict")

@GracefulShutdown.cli_entrypoint
def main():
    PromptUtil.read_prompt(Namespace(prompt="-", prompt_file=None))

main()
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        _, err = proc.communicate(input=b"\xff\xfe", timeout=10)
        assert proc.returncode != 0
        assert b"UnicodeDecodeError" in err
    finally:
        _reap_subprocess(proc)


@pytest.mark.fast
def test_subprocess_sigint_outside_loop_matches_native_python_exit_code():
    raw_script = "import time; print('READY', flush=True); time.sleep(10)"
    wrapped_script = """
import time
from mflux.cli.graceful_shutdown import GracefulShutdown

@GracefulShutdown.cli_entrypoint
def main():
    print("READY", flush=True)
    time.sleep(10)

main()
"""

    def run_and_sigint(script: str) -> int:
        proc = subprocess.Popen(
            [sys.executable, "-c", script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert _read_line_with_deadline(proc, time.monotonic() + 10.0).strip() == "READY"
            os.kill(proc.pid, signal.SIGINT)
            proc.communicate(timeout=10)
            return proc.returncode
        finally:
            _reap_subprocess(proc)

    expected_rc = run_and_sigint(raw_script)
    actual_rc = run_and_sigint(wrapped_script)
    assert actual_rc == expected_rc
    assert actual_rc != 0


@pytest.mark.fast
def test_all_generation_project_scripts_are_wrapped_with_graceful_shutdown():
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    scripts: dict[str, str] = pyproject["project"]["scripts"]
    assert NON_GENERATION_SCRIPTS <= set(scripts)

    missing: list[str] = []
    checked = 0
    for name, target in sorted(scripts.items()):
        if name in NON_GENERATION_SCRIPTS:
            continue
        module_name, attr_name = target.split(":", 1)
        module = importlib.import_module(module_name)
        entry_fn = getattr(module, attr_name)
        checked += 1
        if not (hasattr(entry_fn, "__wrapped__") and getattr(entry_fn, "_graceful_shutdown_wrapped", False)):
            missing.append(f"{name} ({target})")

    assert checked > 0
    assert missing == []
