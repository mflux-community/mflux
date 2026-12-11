from __future__ import annotations

import ctypes
import functools
import os
import signal
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import FrameType
from typing import Any

from mflux.callbacks.shutdown_state import ShutdownState
from mflux.utils.exceptions import StopImageGenerationException


class GracefulShutdown:
    """Stops a generation CLI at the next denoising step when it receives SIGTERM.

    SIGTERM keeps its default action until `arm()` runs, which `CallbackManager.register_callbacks`
    does once the model is loaded. A stop during a download or a model load therefore ends the
    process at once, as it always did. After that, the first SIGTERM only sets a flag that
    `GenerationContext` reads at the next step: it runs the interrupt callbacks and raises
    `StopImageGenerationException`. On the way out the process re-sends itself SIGTERM with the
    default action, so every stop still ends by signal 15.

    A Python signal handler runs only when the main thread is back in Python code, and a step
    spends most of its time inside one `mx.eval`. A watcher thread reads the signal wakeup fd,
    which the C-level handler writes the moment a signal arrives, so a second SIGTERM ends the
    process at once even in the middle of a step.
    """

    def __init__(self) -> None:
        self._signal_received: int | None = None
        self._interruptible_depth = 0
        self._previous_active: Any = None
        self._armed = False
        self._previous_handler: Any = None
        self._previous_wakeup_fd = -1
        self._wakeup_read_fd = -1
        self._wakeup_write_fd = -1
        self._watcher: threading.Thread | None = None

    @classmethod
    def cli_entrypoint(cls, fn: Callable[[], None]) -> Callable[[], None]:
        @functools.wraps(fn)
        def wrapper() -> None:
            with cls():
                fn()

        setattr(wrapper, "_graceful_shutdown_wrapped", True)
        return wrapper

    @property
    def cancelled(self) -> bool:
        return self._signal_received is not None

    def check_cancelled(self, *, step: int | None = None, total_steps: int | None = None) -> None:
        if self._signal_received is None:
            return
        sig_name = signal.Signals(self._signal_received).name
        if step is not None and total_steps is not None:
            raise StopImageGenerationException(
                f"Stopping image generation at step {step + 1}/{total_steps} ({sig_name})"
            )
        raise StopImageGenerationException(f"Stopping image generation ({sig_name})")

    def arm(self) -> None:
        # signal.signal and set_wakeup_fd only work on the main thread.
        if self._armed or threading.current_thread() is not threading.main_thread():
            return
        # A parent that started us with SIGTERM ignored keeps it ignored.
        if signal.getsignal(signal.SIGTERM) is signal.SIG_IGN:
            return
        read_fd, write_fd = os.pipe()
        previous_wakeup_fd: int | None = None
        watcher: threading.Thread | None = None
        try:
            os.set_blocking(write_fd, False)
            previous_wakeup_fd = signal.set_wakeup_fd(write_fd)
            watcher = threading.Thread(
                target=self._watch_for_second_sigterm,
                args=(read_fd,),
                name="mflux-sigterm-watcher",
                daemon=True,
            )
            watcher.start()
            previous_handler = signal.signal(signal.SIGTERM, self._handle_signal)
        except BaseException:
            # Undo the steps that ran, so a failed arm leaves the wakeup fd as it was and no pipe open.
            if previous_wakeup_fd is not None:
                signal.set_wakeup_fd(previous_wakeup_fd)
            os.close(write_fd)  # Ends a started watcher's read with EOF.
            if watcher is not None and watcher.is_alive():
                watcher.join(timeout=1.0)
            os.close(read_fd)
            raise
        self._wakeup_read_fd, self._wakeup_write_fd = read_fd, write_fd
        self._previous_wakeup_fd = previous_wakeup_fd
        self._watcher = watcher
        self._previous_handler = previous_handler
        self._armed = True

    @contextmanager
    def interruptible(self) -> Iterator[None]:
        # Count the region before checking the flag, so a SIGTERM between the two still raises.
        self._interruptible_depth += 1
        try:
            self.check_cancelled()
            yield
        finally:
            self._interruptible_depth -= 1

    def __enter__(self) -> GracefulShutdown:
        self._previous_active = ShutdownState.activate(self)
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: Any) -> bool:
        ShutdownState.deactivate(self._previous_active)
        self._previous_active = None
        self._disarm()
        stopped = self._signal_received is not None and (
            exc_type is None or issubclass(exc_type, StopImageGenerationException)
        )
        if not stopped:
            return False
        if exc_val is not None:
            print(exc_val)
        assert self._signal_received is not None
        self._end_by_signal(self._signal_received)
        return True

    def _handle_signal(self, signum: int, _frame: FrameType | None) -> None:
        if self._signal_received is None:
            self._signal_received = signum
        if self._interruptible_depth > 0:
            self.check_cancelled()

    def _disarm(self) -> None:
        if not self._armed:
            return
        self._armed = False
        signal.signal(signal.SIGTERM, self._previous_handler)
        signal.set_wakeup_fd(self._previous_wakeup_fd)
        # Closing the write end ends the watcher's read with EOF.
        os.close(self._wakeup_write_fd)
        if self._watcher is not None:
            self._watcher.join(timeout=1.0)
            self._watcher = None
        os.close(self._wakeup_read_fd)
        self._previous_handler = None
        self._previous_wakeup_fd = self._wakeup_read_fd = self._wakeup_write_fd = -1

    @staticmethod
    def _watch_for_second_sigterm(read_fd: int) -> None:
        seen = 0
        while True:
            try:
                data = os.read(read_fd, 64)
            except InterruptedError:
                continue
            except OSError:
                return
            if not data:
                return
            # The wakeup fd receives one byte, the signal number, per signal delivered.
            seen += data.count(signal.SIGTERM)
            if seen >= 2:
                GracefulShutdown._kill_from_any_thread(signal.SIGTERM)

    @staticmethod
    def _kill_from_any_thread(signum: int) -> None:
        # signal.signal refuses any thread but the main one, so reset the action through libc.
        try:
            libc = ctypes.CDLL(None)
            libc.signal.argtypes = [ctypes.c_int, ctypes.c_void_p]
            libc.signal.restype = ctypes.c_void_p
            libc.signal(signum, None)  # SIG_DFL
            signal.pthread_kill(threading.get_ident(), signum)
        finally:
            os._exit(128 + signum)

    @staticmethod
    def _end_by_signal(signum: int) -> None:
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except (AttributeError, OSError, ValueError):
                pass
        signal.signal(signum, signal.SIG_DFL)
        signal.raise_signal(signum)
        # Reached only if the signal is blocked.
        raise SystemExit(128 + signum)
