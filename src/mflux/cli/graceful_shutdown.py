from __future__ import annotations

import functools
import gc
import logging
import signal
import threading
import traceback
from collections.abc import Callable
from types import FrameType
from typing import Any

import mlx.core as mx

from mflux.utils.exceptions import StopImageGenerationException

logger = logging.getLogger(__name__)


class GracefulShutdown:
    _thread_state = threading.local()

    def __init__(self, *, exit_on_signal: bool = True) -> None:
        self._exit_on_signal = exit_on_signal
        self._signal_received: int | None = None
        self._in_cleanup: bool = False
        self._previous_handler: Any = None
        self._handler_installed: bool = False
        self._previous_active: GracefulShutdown | None = None
        self._model: Any = None
        self._memory_saver: Any = None

    @classmethod
    def cli_entrypoint(cls, fn: Callable[[], None]) -> Callable[[], None]:
        @functools.wraps(fn)
        def wrapper() -> None:
            with cls():
                try:
                    fn()
                except StopImageGenerationException as exc:
                    if not cls.is_requested():
                        raise
                    print(exc)

        return wrapper

    @classmethod
    def is_active(cls) -> bool:
        return cls._get_active() is not None

    @classmethod
    def is_requested(cls) -> bool:
        active = cls._get_active()
        return active is not None and active.cancelled

    @classmethod
    def track_active(cls, *, model: Any = None, memory_saver: Any = None) -> None:
        active = cls._get_active()
        if active is not None:
            active.track(model=model, memory_saver=memory_saver)

    @classmethod
    def raise_if_requested(cls, *, step: int | None = None, total_steps: int | None = None) -> None:
        active = cls._get_active()
        if active is not None:
            active.check_cancelled(step=step, total_steps=total_steps)

    @property
    def cancelled(self) -> bool:
        return self._signal_received is not None

    @property
    def exit_code(self) -> int | None:
        if self._signal_received is None:
            return None
        return 128 + self._signal_received

    def track(self, *, model: Any = None, memory_saver: Any = None) -> None:
        if model is not None:
            self._model = model
        if memory_saver is not None:
            self._memory_saver = memory_saver

    def check_cancelled(self, *, step: int | None = None, total_steps: int | None = None) -> None:
        if self._signal_received is None:
            return
        sig_name = self._format_signal_name(self._signal_received)
        if step is not None and total_steps is not None:
            raise StopImageGenerationException(
                f"Stopping image generation at step {step + 1}/{total_steps} ({sig_name})"
            )
        raise StopImageGenerationException(f"Stopping image generation ({sig_name})")

    def __enter__(self) -> GracefulShutdown:
        self._previous_active = self._get_active()
        self._set_active(self)
        self._install_signal_handler()
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: Any) -> bool:
        exiting_on_cancel = (
            self._exit_on_signal
            and self._signal_received is not None
            and exc_type is not None
            and issubclass(exc_type, StopImageGenerationException)
        )
        try:
            self._set_active(self._previous_active)
            self._previous_active = None
            if exiting_on_cancel and exc_tb is not None:
                # Release frame locals (e.g. model weights) before GC and cache clear run.
                traceback.clear_frames(exc_tb)
            should_cleanup = (
                self._model is not None
                or self._memory_saver is not None
                or self._signal_received is not None
                or exc_type is KeyboardInterrupt
            )
            if should_cleanup:
                self._cleanup_resources()
        finally:
            # Restore SIGTERM only after cleanup completes so a repeated SIGTERM
            # during GPU sync/teardown does not abruptly terminate the process.
            self._restore_signal_handler()

        if self._exit_on_signal and self._signal_received is not None:
            if exc_type is None:
                raise SystemExit(128 + self._signal_received)
            if exiting_on_cancel:
                print(exc_val)
                raise SystemExit(128 + self._signal_received) from None
        return False

    @classmethod
    def _get_active(cls) -> GracefulShutdown | None:
        return getattr(cls._thread_state, "active", None)

    @classmethod
    def _set_active(cls, shutdown: GracefulShutdown | None) -> None:
        cls._thread_state.active = shutdown

    def _install_signal_handler(self) -> None:
        if not hasattr(signal, "SIGTERM"):
            return
        if threading.current_thread() is not threading.main_thread():
            return
        self._previous_handler = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, self._handle_signal)
        self._handler_installed = True

    def _restore_signal_handler(self) -> None:
        if not self._handler_installed:
            return
        signal.signal(signal.SIGTERM, self._previous_handler)
        self._handler_installed = False
        self._previous_handler = None

    def _handle_signal(self, signum: int, _frame: FrameType | None) -> None:
        if self._signal_received is None:
            # First signal only sets the flag; never run MLX/GPU work in a signal handler.
            self._signal_received = signum
            return
        # Explicit fallback for blocking pre-load I/O (e.g., model download): a second
        # SIGTERM interrupts when no model is tracked yet and cleanup has not started.
        if not self._in_cleanup and self._model is None and self._memory_saver is None:
            sig_name = self._format_signal_name(signum)
            raise StopImageGenerationException(f"Stopping image generation ({sig_name})")

    def _cleanup_resources(self) -> None:
        self._in_cleanup = True
        try:
            # 1. Drain in-flight GPU work before releasing Python references.
            self._sync_mlx()

            # 2. Drop owned references and break the MemorySaver <-> model cycle.
            try:
                self._release_references()
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                logger.warning("Failed to release model references during shutdown: %s", exc)

            # 3. Collect unreachable model graphs and any remaining callback cycles.
            try:
                gc.collect()
            except (RuntimeError, ValueError) as exc:
                logger.warning("Garbage collection failed during shutdown: %s", exc)

            # 4. Return freed Metal buffers to the OS cache.
            self._clear_mlx_cache()
        finally:
            self._in_cleanup = False

    def _release_references(self) -> None:
        memory_saver = self._memory_saver
        self._memory_saver = None
        self._model = None
        if memory_saver is not None and hasattr(memory_saver, "model"):
            memory_saver.model = None

    @staticmethod
    def _sync_mlx() -> None:
        try:
            mx.synchronize()
        except (IndexError, RuntimeError, OSError) as exc:
            logger.warning("MLX synchronize failed during shutdown: %s", exc)

    @staticmethod
    def _clear_mlx_cache() -> None:
        try:
            mx.clear_cache()
        except (IndexError, RuntimeError, OSError) as exc:
            logger.warning("MLX clear_cache failed during shutdown: %s", exc)

    @staticmethod
    def _format_signal_name(signum: int) -> str:
        try:
            return signal.Signals(signum).name
        except ValueError:
            return f"signal {signum}"
