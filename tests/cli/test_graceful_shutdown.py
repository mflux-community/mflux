import ast
import importlib
import os
import select
import signal
import subprocess
import sys
import threading
import time
import tomllib
from argparse import Namespace
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest

from mflux.callbacks.callback_manager import CallbackManager
from mflux.callbacks.callback_registry import CallbackRegistry
from mflux.callbacks.shutdown_state import ShutdownState
from mflux.cli.graceful_shutdown import GracefulShutdown
from mflux.models.common.config.config import Config
from mflux.models.common.config.model_config import ModelConfig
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

# A wrapped CLI `main` that loads a stand-in model and registers callbacks, as every generation
# CLI does. Each subprocess test appends the body of the run after `# RUN`.
SUBPROCESS_PREAMBLE = """
import hashlib
import time
from argparse import Namespace
from mflux.callbacks.callback_manager import CallbackManager
from mflux.callbacks.callback_registry import CallbackRegistry
from mflux.cli.graceful_shutdown import GracefulShutdown
from mflux.models.common.config.config import Config
from mflux.models.common.config.model_config import ModelConfig
from mflux.utils.exceptions import StopImageGenerationException

class Model:
    def __init__(self):
        self.callbacks = CallbackRegistry()
        self.tiling_config = None

ARGS = Namespace(
    battery_percentage_stop_limit=0,
    stepwise_image_output_dir=None,
    low_ram=False,
    mlx_cache_limit_gb=None,
    seed=[1],
)
CONFIG = Config(width=256, height=256, guidance=1.0, scheduler="linear",
                model_config=ModelConfig.z_image_turbo(), num_inference_steps=1000)
"""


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


def _cli_args() -> Namespace:
    return Namespace(
        battery_percentage_stop_limit=0,
        stepwise_image_output_dir=None,
        low_ram=False,
        mlx_cache_limit_gb=None,
        seed=[1],
    )


@contextmanager
def _armed_shutdown():
    """A GracefulShutdown that records the signal it would end by instead of raising it.

    Send SIGTERM to the test process only inside this block, after `arm()`: before it, SIGTERM
    keeps its default action and ends pytest.
    """
    ended_by: list[int] = []
    with patch.object(GracefulShutdown, "_end_by_signal", side_effect=ended_by.append):
        with GracefulShutdown() as shutdown:
            shutdown.arm()
            # arm() does nothing off the main thread; an unarmed SIGTERM would end pytest.
            assert signal.getsignal(signal.SIGTERM) == shutdown._handle_signal
            yield shutdown, ended_by


def _wakeup_fd() -> int:
    current = signal.set_wakeup_fd(-1)
    signal.set_wakeup_fd(current)
    return current


def _start(script: str, stdin: int | None = None) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-c", SUBPROCESS_PREAMBLE + script],
        stdin=stdin,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _wait_for_line(proc: subprocess.Popen[str], expected: str, timeout: float = 15.0) -> None:
    assert proc.stdout is not None
    fd = proc.stdout.fileno()
    deadline = time.monotonic() + timeout
    buf = bytearray()
    while True:
        remaining = deadline - time.monotonic()
        ready, _, _ = select.select([fd], [], [], max(remaining, 0))
        if not ready:
            raise AssertionError(f"Timed out waiting for {expected!r}; got {buf.decode(errors='replace')!r}")
        ch = os.read(fd, 1)
        if not ch:
            raise AssertionError(f"Subprocess closed stdout before {expected!r}; got {buf.decode(errors='replace')!r}")
        if ch == b"\n":
            if buf.decode(errors="replace").strip() == expected:
                return
            buf.clear()
        else:
            buf.extend(ch)


def _reap(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        proc.kill()
        proc.wait(timeout=5)
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None and not stream.closed:
            stream.close()


@pytest.mark.fast
def test_sigterm_keeps_its_default_action_until_armed_and_is_restored_after():
    original_handler = signal.getsignal(signal.SIGTERM)
    original_wakeup_fd = _wakeup_fd()

    with patch.object(GracefulShutdown, "_end_by_signal") as end_by_signal:
        with GracefulShutdown() as shutdown:
            assert signal.getsignal(signal.SIGTERM) == original_handler
            shutdown.arm()
            assert signal.getsignal(signal.SIGTERM) != original_handler
            assert _wakeup_fd() != original_wakeup_fd
            shutdown.arm()  # A second arm is a no-op.

    assert signal.getsignal(signal.SIGTERM) == original_handler
    assert _wakeup_fd() == original_wakeup_fd
    assert not any(t.name == "mflux-sigterm-watcher" for t in threading.enumerate())
    end_by_signal.assert_not_called()


@pytest.mark.fast
def test_a_failed_arm_closes_its_pipe_and_restores_the_wakeup_fd():
    original_handler = signal.getsignal(signal.SIGTERM)
    original_wakeup_fd = _wakeup_fd()
    pipes: list[tuple[int, int]] = []
    real_pipe = os.pipe

    def recording_pipe() -> tuple[int, int]:
        pipes.append(real_pipe())
        return pipes[-1]

    with GracefulShutdown() as shutdown:
        with (
            patch.object(os, "pipe", side_effect=recording_pipe),
            patch.object(signal, "signal", side_effect=OSError("refused")),
        ):
            with pytest.raises(OSError, match="refused"):
                shutdown.arm()
        assert not shutdown._armed

    assert len(pipes) == 1
    for fd in pipes[0]:
        with pytest.raises(OSError):
            os.fstat(fd)
    assert signal.getsignal(signal.SIGTERM) == original_handler
    assert _wakeup_fd() == original_wakeup_fd
    assert not any(t.name == "mflux-sigterm-watcher" for t in threading.enumerate())


@pytest.mark.fast
def test_register_callbacks_arms_only_inside_a_cli():
    original_handler = signal.getsignal(signal.SIGTERM)
    model = Namespace(callbacks=CallbackRegistry(), tiling_config=None)

    CallbackManager.register_callbacks(args=_cli_args(), model=model, latent_creator=None)
    assert signal.getsignal(signal.SIGTERM) == original_handler

    with GracefulShutdown():
        CallbackManager.register_callbacks(args=_cli_args(), model=model, latent_creator=None)
        assert signal.getsignal(signal.SIGTERM) != original_handler

    assert signal.getsignal(signal.SIGTERM) == original_handler


@pytest.mark.fast
def test_uncaught_stop_prints_message_and_ends_by_sigterm(capsys):
    with _armed_shutdown() as (_, ended_by):
        os.kill(os.getpid(), signal.SIGTERM)
        ShutdownState.raise_if_requested(step=2, total_steps=8)

    assert ended_by == [signal.SIGTERM]
    assert "Stopping image generation at step 3/8 (SIGTERM)" in capsys.readouterr().out


@pytest.mark.fast
def test_sigterm_after_the_last_step_ends_by_sigterm_once_the_cli_returns():
    with _armed_shutdown() as (_, ended_by):
        os.kill(os.getpid(), signal.SIGTERM)

    assert ended_by == [signal.SIGTERM]


@pytest.mark.fast
def test_unrelated_exception_is_not_masked_by_sigterm():
    with pytest.raises(RuntimeError, match="decode failed"):
        with _armed_shutdown() as (_, ended_by):
            os.kill(os.getpid(), signal.SIGTERM)
            raise RuntimeError("decode failed")

    assert ended_by == []


@pytest.mark.fast
def test_generation_context_in_loop_runs_interrupt_callbacks_and_skips_in_loop_on_sigterm():
    registry = CallbackRegistry()
    recorder = _RecordingCallback()
    registry.register(recorder)
    ctx = registry.start(seed=1, prompt="fox", config=_config(steps=6))

    with _armed_shutdown() as (_, ended_by):
        os.kill(os.getpid(), signal.SIGTERM)
        with pytest.raises(StopImageGenerationException, match=r"step 2/6 \(SIGTERM\)"):
            ctx.in_loop(t=1, latents=None)

    assert ended_by == [signal.SIGTERM]
    assert recorder.events == ["interrupt"]
    assert recorder.interrupt_steps == [1]


@pytest.mark.fast
def test_generation_context_after_loop_dispatches_interruption_for_final_step_sigterm():
    registry = CallbackRegistry()
    recorder = _RecordingCallback()
    registry.register(recorder)
    ctx = registry.start(seed=1, prompt="fox", config=_config(steps=4))

    with _armed_shutdown() as (_, ended_by):
        ctx.before_loop(latents=None)
        ctx.in_loop(t=3, latents=None)
        os.kill(os.getpid(), signal.SIGTERM)
        with pytest.raises(StopImageGenerationException, match=r"step 4/4 \(SIGTERM\)"):
            ctx.after_loop(latents=None)

    assert ended_by == [signal.SIGTERM]
    assert recorder.events == ["before_loop", "in_loop", "interrupt"]
    assert recorder.interrupt_steps == [3]


@pytest.mark.fast
def test_generation_context_before_and_after_loop_without_steps_cancel_on_sigterm():
    registry = CallbackRegistry()
    recorder = _RecordingCallback()
    registry.register(recorder)
    ctx = registry.start(seed=1, prompt="fox", config=_config(steps=4))

    with _armed_shutdown() as (_, ended_by):
        os.kill(os.getpid(), signal.SIGTERM)
        with pytest.raises(StopImageGenerationException, match=r"Stopping image generation \(SIGTERM\)"):
            ctx.before_loop(latents=None)
        with pytest.raises(StopImageGenerationException, match=r"Stopping image generation \(SIGTERM\)"):
            ctx.after_loop(latents=None)

    assert ended_by == [signal.SIGTERM]
    assert recorder.events == []


@pytest.mark.fast
def test_sigterm_inside_an_interruptible_region_raises_at_once():
    with _armed_shutdown() as (shutdown, ended_by):
        with pytest.raises(StopImageGenerationException, match=r"Stopping image generation \(SIGTERM\)"):
            with ShutdownState.interruptible():
                os.kill(os.getpid(), signal.SIGTERM)
                time.sleep(5)  # Stands in for a blocking read; the handler raises out of it.
        assert shutdown._interruptible_depth == 0
        # A region entered after the stop raises before its body runs.
        entered = []
        with pytest.raises(StopImageGenerationException):
            with ShutdownState.interruptible():
                entered.append(True)
        assert entered == []
        assert shutdown._interruptible_depth == 0

    assert ended_by == [signal.SIGTERM]


@pytest.mark.fast
def test_read_prompt_stops_a_new_seed_when_a_stop_is_pending():
    with _armed_shutdown() as (_, ended_by):
        assert PromptUtil.read_prompt(Namespace(prompt="a fox", prompt_file=None)) == "a fox"
        os.kill(os.getpid(), signal.SIGTERM)
        with pytest.raises(StopImageGenerationException):
            PromptUtil.read_prompt(Namespace(prompt="a fox", prompt_file=None))

    assert ended_by == [signal.SIGTERM]


@pytest.mark.fast
def test_other_threads_do_not_see_the_cli_shutdown_state():
    seen: dict[str, bool] = {}

    def worker() -> None:
        seen["requested"] = ShutdownState.is_requested()
        ShutdownState.arm()  # No-op off the CLI's thread.

    with _armed_shutdown():
        os.kill(os.getpid(), signal.SIGTERM)
        assert ShutdownState.is_requested() is True
        thread = threading.Thread(target=worker)
        thread.start()
        thread.join(timeout=5)

    assert seen == {"requested": False}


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
def test_subprocess_sigterm_stops_at_the_next_step_and_ends_by_sigterm():
    proc = _start("""
class Recorder:
    def call_interrupt(self, **kwargs):
        print("INTERRUPT_CALLBACK_RAN", flush=True)

@GracefulShutdown.cli_entrypoint
def main():
    model = Model()
    model.callbacks.register(Recorder())
    CallbackManager.register_callbacks(args=ARGS, model=model, latent_creator=None)
    ctx = model.callbacks.start(seed=1, prompt="fox", config=CONFIG)
    try:
        ctx.before_loop(latents=None)
        print("READY", flush=True)
        for t in range(1000):
            time.sleep(0.05)
            ctx.in_loop(t=t, latents=None)
    except StopImageGenerationException as exc:
        print(exc, flush=True)
    print("CLI_RETURNED", flush=True)

main()
print("UNREACHABLE", flush=True)
""")
    try:
        _wait_for_line(proc, "READY")
        os.kill(proc.pid, signal.SIGTERM)
        out, err = proc.communicate(timeout=15)
        assert proc.returncode == -signal.SIGTERM, err
        assert "INTERRUPT_CALLBACK_RAN" in out
        assert "Stopping image generation at step" in out
        assert "(SIGTERM)" in out
        assert "CLI_RETURNED" in out
        assert "UNREACHABLE" not in out
    finally:
        _reap(proc)


@pytest.mark.fast
def test_subprocess_sigterm_before_the_model_is_loaded_ends_at_once():
    proc = _start("""
@GracefulShutdown.cli_entrypoint
def main():
    print("LOADING", flush=True)
    time.sleep(30)  # A download or weight load.
    print("LOADED", flush=True)

main()
""")
    try:
        _wait_for_line(proc, "LOADING")
        started = time.monotonic()
        os.kill(proc.pid, signal.SIGTERM)
        out, _ = proc.communicate(timeout=10)
        assert proc.returncode == -signal.SIGTERM
        assert time.monotonic() - started < 3.0
        assert out == ""
    finally:
        _reap(proc)


@pytest.mark.fast
def test_subprocess_second_sigterm_ends_the_run_inside_a_native_call():
    # pbkdf2_hmac, like mx.eval, holds the main thread in C until it finishes, so the Python
    # handler for the first SIGTERM cannot run. time.sleep would return early on a signal and
    # hide the problem.
    proc = _start("""
@GracefulShutdown.cli_entrypoint
def main():
    CallbackManager.register_callbacks(args=ARGS, model=Model(), latent_creator=None)
    print("IN_NATIVE_CALL", flush=True)
    hashlib.pbkdf2_hmac("sha256", b"step", b"salt", 500_000_000)
    print("NATIVE_CALL_RETURNED", flush=True)

main()
""")
    try:
        _wait_for_line(proc, "IN_NATIVE_CALL")
        os.kill(proc.pid, signal.SIGTERM)
        time.sleep(0.5)
        assert proc.poll() is None  # The first SIGTERM waits for the step.
        started = time.monotonic()
        os.kill(proc.pid, signal.SIGTERM)
        out, err = proc.communicate(timeout=10)
        assert proc.returncode == -signal.SIGTERM, err
        assert time.monotonic() - started < 3.0
        assert "NATIVE_CALL_RETURNED" not in out
    finally:
        _reap(proc)


@pytest.mark.fast
def test_subprocess_second_sigterm_ends_a_stalled_interrupt_callback():
    proc = _start("""
class StalledRecorder:
    def call_interrupt(self, **kwargs):
        print("INTERRUPT_STARTED", flush=True)
        time.sleep(30)

@GracefulShutdown.cli_entrypoint
def main():
    model = Model()
    model.callbacks.register(StalledRecorder())
    CallbackManager.register_callbacks(args=ARGS, model=model, latent_creator=None)
    ctx = model.callbacks.start(seed=1, prompt="fox", config=CONFIG)
    print("READY", flush=True)
    for t in range(1000):
        time.sleep(0.05)
        ctx.in_loop(t=t, latents=None)

main()
""")
    try:
        _wait_for_line(proc, "READY")
        os.kill(proc.pid, signal.SIGTERM)
        _wait_for_line(proc, "INTERRUPT_STARTED")
        started = time.monotonic()
        os.kill(proc.pid, signal.SIGTERM)
        proc.communicate(timeout=10)
        assert proc.returncode == -signal.SIGTERM
        assert time.monotonic() - started < 3.0
    finally:
        _reap(proc)


@pytest.mark.fast
def test_subprocess_sigterm_ends_a_wait_on_prompt_stdin_after_arming():
    # Most CLIs read `--prompt -` inside the seed loop, after the model is loaded.
    proc = _start(
        """
from mflux.utils.exceptions import PromptFileReadError
from mflux.utils.prompt_util import PromptUtil

@GracefulShutdown.cli_entrypoint
def main():
    CallbackManager.register_callbacks(args=ARGS, model=Model(), latent_creator=None)
    print("READING_STDIN", flush=True)
    try:
        PromptUtil.read_prompt(Namespace(prompt="-", prompt_file=None))
    except (StopImageGenerationException, PromptFileReadError) as exc:
        print(exc, flush=True)
    print("CLI_RETURNED", flush=True)

main()
""",
        stdin=subprocess.PIPE,  # Left open, as a stalled producer leaves it.
    )
    try:
        _wait_for_line(proc, "READING_STDIN")
        time.sleep(0.2)
        started = time.monotonic()
        os.kill(proc.pid, signal.SIGTERM)
        assert proc.stdout is not None
        proc.wait(timeout=10)
        out = proc.stdout.read()
        assert proc.returncode == -signal.SIGTERM
        assert time.monotonic() - started < 3.0
        assert "Stopping image generation (SIGTERM)" in out
        assert "CLI_RETURNED" in out
    finally:
        _reap(proc)


@pytest.mark.fast
def test_subprocess_piped_prompt_stdin_still_reads_normally():
    script = (
        SUBPROCESS_PREAMBLE
        + """
from mflux.utils.prompt_util import PromptUtil

@GracefulShutdown.cli_entrypoint
def main():
    CallbackManager.register_callbacks(args=ARGS, model=Model(), latent_creator=None)
    print(repr(PromptUtil.read_prompt(Namespace(prompt="-", prompt_file=None))), flush=True)

main()
"""
    )
    result = subprocess.run(
        [sys.executable, "-c", script], input="a fox\nin snow\n", capture_output=True, text=True, timeout=30
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == repr("a fox\nin snow")


@pytest.mark.fast
def test_subprocess_inherited_ignored_sigterm_stays_ignored():
    proc = _start("""
import signal
signal.signal(signal.SIGTERM, signal.SIG_IGN)  # As `trap '' TERM` in a parent shell leaves it.

@GracefulShutdown.cli_entrypoint
def main():
    model = Model()
    CallbackManager.register_callbacks(args=ARGS, model=model, latent_creator=None)
    ctx = model.callbacks.start(seed=1, prompt="fox", config=CONFIG)
    print("READY", flush=True)
    for t in range(20):
        time.sleep(0.05)
        ctx.in_loop(t=t, latents=None)
    print("FINISHED", flush=True)

main()
""")
    try:
        _wait_for_line(proc, "READY")
        os.kill(proc.pid, signal.SIGTERM)
        out, err = proc.communicate(timeout=15)
        assert proc.returncode == 0, err
        assert "FINISHED" in out
    finally:
        _reap(proc)


@pytest.mark.fast
def test_subprocess_sigint_matches_native_python_exit_code():
    def run_and_sigint(script: str) -> int:
        proc = _start(script)
        try:
            _wait_for_line(proc, "READY")
            os.kill(proc.pid, signal.SIGINT)
            proc.communicate(timeout=10)
            return proc.returncode
        finally:
            _reap(proc)

    expected_rc = run_and_sigint("print('READY', flush=True); time.sleep(10)")
    actual_rc = run_and_sigint("""
@GracefulShutdown.cli_entrypoint
def main():
    CallbackManager.register_callbacks(args=ARGS, model=Model(), latent_creator=None)
    print("READY", flush=True)
    time.sleep(10)

main()
""")
    assert actual_rc == expected_rc
    assert actual_rc != 0


# The seed-loop guard below. PromptUtil.read_prompt checks for a stop; a loop that reads no prompt
# calls ShutdownState.raise_if_requested itself. A model's generate_image, or a CLI's
# <Model>Command.generate, starts the seed's work.
_STOP_CHECKS = {"read_prompt", "raise_if_requested"}
_GENERATION_CALLS = {"generate_image", "generate"}
_COMPOUND_STATEMENTS = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith, ast.Match)


def _method_call(node: ast.AST, names: set[str]) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in names


def _may_generate(node: ast.AST) -> bool:
    return any(_method_call(child, _GENERATION_CALLS) for child in ast.walk(node))


def _stop_check_runs_first(node: ast.AST) -> bool | None:
    """Walks `node` in evaluation order.

    True: a stop check always runs before any generation call. False: a generation call may run
    first. None: neither runs. A check counts only where it always runs: in `a or b()` and in
    `b() if c else d`, b() may be skipped.
    """
    if isinstance(node, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef)):
        return None  # The body runs only when called.
    if isinstance(node, ast.BoolOp):
        always, maybe = node.values[:1], node.values[1:]
    elif isinstance(node, ast.IfExp):
        always, maybe = [node.test], [node.body, node.orelse]
    elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        always, maybe = [node.generators[0].iter], [node]
    elif isinstance(node, ast.Assign):
        always, maybe = [node.value, *node.targets], []  # The value runs before the targets.
    else:
        always, maybe = list(ast.iter_child_nodes(node)), []
    for child in always:
        result = _stop_check_runs_first(child)
        if result is not None:
            return result
    if any(_may_generate(part) for part in maybe):
        return False
    if _method_call(node, _STOP_CHECKS):
        return True
    if _method_call(node, _GENERATION_CALLS):
        return False
    return None


def _seed_loop_checks_before_generation(loop: ast.For) -> bool:
    # The check must run on every pass, so one under an if, try, with or nested loop does not count.
    for statement in loop.body:
        if isinstance(statement, _COMPOUND_STATEMENTS):
            if _may_generate(statement):
                return False
            continue
        result = _stop_check_runs_first(statement)
        if result is not None:
            return result
    return False


@pytest.mark.fast
@pytest.mark.parametrize(
    ("body", "checks_first"),
    [
        ("prompt = PromptUtil.read_prompt(args)\nimage = model.generate_image(seed=seed, prompt=prompt)", True),
        ("image = Command.generate(model, args, seed, PromptUtil.read_prompt(args))", True),
        (
            "ShutdownState.raise_if_requested()\n"
            "prompt = expanded or PromptUtil.read_prompt(args)\n"
            "image = Command.generate(model, args, seed, prompt)",
            True,
        ),
        # read_prompt is skipped whenever `expanded` is truthy.
        (
            "prompt = expanded or PromptUtil.read_prompt(args)\nimage = Command.generate(model, args, seed, prompt)",
            False,
        ),
        (
            'prompt = PromptUtil.read_prompt(args) if False else "fox"\nimage = model.generate_image(prompt=prompt)',
            False,
        ),
        ("image = Command.generate(model, args, seed, expanded or PromptUtil.read_prompt(args))", False),
        # In one statement, the generation call runs before the check.
        ("image, _ = model.generate_image(seed=seed), ShutdownState.raise_if_requested()", False),
        ("image = Command.generate(model, args, seed, prompt)\nShutdownState.raise_if_requested()", False),
        ("if seed:\n    ShutdownState.raise_if_requested()\nimage = model.generate_image(seed=seed)", False),
        ("check = lambda: ShutdownState.raise_if_requested()\nimage = model.generate_image(seed=seed)", False),
    ],
)
def test_seed_loop_guard_counts_only_a_check_that_runs_before_generation(body: str, checks_first: bool):
    source = "for seed in seeds:\n" + "".join(f"    {line}\n" for line in body.splitlines())
    loop = ast.parse(source).body[0]
    assert isinstance(loop, ast.For)
    assert _seed_loop_checks_before_generation(loop) is checks_first


@pytest.mark.fast
def test_every_wrapped_cli_checks_for_a_stop_at_the_top_of_each_seed():
    # A stop that arrives during one seed's decode or save must end before the next seed's encoding.
    seed_loops = 0
    missing: list[str] = []
    for path in sorted((REPO_ROOT / "src" / "mflux" / "models").glob("*/cli/*.py")):
        tree = ast.parse(path.read_text())
        for loop in ast.walk(tree):
            if not (isinstance(loop, ast.For) and isinstance(loop.target, ast.Name) and loop.target.id == "seed"):
                continue
            seed_loops += 1
            if not _seed_loop_checks_before_generation(loop):
                missing.append(f"{path.relative_to(REPO_ROOT)}:{loop.lineno}")
    assert seed_loops > 0
    assert missing == []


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
