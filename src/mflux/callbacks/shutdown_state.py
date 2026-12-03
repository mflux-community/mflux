from __future__ import annotations

import threading
from typing import Any


class ShutdownState:
    _thread_state = threading.local()

    @classmethod
    def activate(cls, owner: Any) -> Any:
        previous = cls._get_active()
        cls._thread_state.active = owner
        return previous

    @classmethod
    def deactivate(cls, previous: Any) -> None:
        cls._thread_state.active = previous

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

    @classmethod
    def _get_active(cls) -> Any:
        return getattr(cls._thread_state, "active", None)
