from collections import OrderedDict
from collections.abc import ItemsView, Iterator, KeysView, Mapping, MutableMapping, ValuesView
from typing import Any, TypeVar

import mlx.core as mx

K = TypeVar("K")
V = TypeVar("V")


class PromptCache(MutableMapping[K, V]):
    # MutableMapping (not dict) keeps cached tensors out of MLX nn.Module.parameters() and nn.quantize().
    # Cached arrays are returned by reference across hits; callers must treat cached embeddings as read-only.
    DEFAULT_MAX_SIZE = 32
    RELEASED_ENCODER_MESSAGE = "The text encoder was released by the memory saver; reload the model for a new prompt."

    def __init__(self, initial: Mapping[K, V] | None = None, *, max_size: int = DEFAULT_MAX_SIZE) -> None:
        if max_size < 1:
            raise ValueError(f"PromptCache max_size must be at least 1, got {max_size}.")
        self._max_size = max_size
        self._entries: OrderedDict[K, V] = OrderedDict()
        if initial is not None:
            source = initial._entries if isinstance(initial, PromptCache) else initial
            for key, value in source.items():
                self._store_with_limit(key, value, self._max_size)

    @property
    def max_size(self) -> int:
        return self._max_size

    def __getitem__(self, key: K) -> V:
        value = self._entries[key]
        self._entries.move_to_end(key)
        return value

    def __setitem__(self, key: K, value: V) -> None:
        self._store_with_limit(key, value, self._max_size)

    def __delitem__(self, key: K) -> None:
        del self._entries[key]

    def __contains__(self, key: object) -> bool:
        return key in self._entries

    def __iter__(self) -> Iterator[K]:
        return iter(tuple(self._entries))

    def __len__(self) -> int:
        return len(self._entries)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Mapping):
            return NotImplemented
        other_entries = other._entries if isinstance(other, PromptCache) else other
        return dict(self._entries) == dict(other_entries)

    def keys(self) -> KeysView[K]:
        return KeysView(self)

    def items(self) -> ItemsView[K, V]:
        return _PromptCacheItemsView(self._entries)

    def values(self) -> ValuesView[V]:
        return _PromptCacheValuesView(self._entries)

    def clear(self) -> None:
        self._entries.clear()

    def __repr__(self) -> str:
        return f"PromptCache({list(self._entries.keys())!r}, max_size={self._max_size})"

    @staticmethod
    def get_cached(cache: MutableMapping[K, V] | None, key: K) -> tuple[bool, V | None]:
        if cache is None:
            return False, None
        if isinstance(cache, PromptCache):
            if key not in cache._entries:
                return False, None
            return True, cache[key]
        if key not in cache:
            return False, None
        value = cache.pop(key)
        cache[key] = value
        return True, value

    @staticmethod
    def store(cache: MutableMapping[K, V] | None, key: K, value: V) -> V:
        if cache is None:
            return value
        if isinstance(cache, PromptCache):
            cache._store_with_limit(key, value, cache._max_size)
            return value
        if key in cache:
            del cache[key]
        while len(cache) >= PromptCache.DEFAULT_MAX_SIZE:
            del cache[next(iter(cache))]
        PromptCache._eval_arrays(value)
        cache[key] = value
        return value

    @staticmethod
    def require_encoder(*encoders: Any) -> None:
        if not encoders or any(encoder is None for encoder in encoders):
            raise RuntimeError(PromptCache.RELEASED_ENCODER_MESSAGE)

    def _store_with_limit(self, key: K, value: V, limit: int) -> None:
        # Evict before mx.eval to avoid holding old and new embeddings at peak memory; a failed eval leaves the evicted slot empty.
        if key in self._entries:
            del self._entries[key]
        while len(self._entries) >= limit:
            self._entries.popitem(last=False)
        PromptCache._eval_arrays(value)
        self._entries[key] = value

    @staticmethod
    def _eval_arrays(value: Any) -> None:
        arrays: list[mx.array] = []
        PromptCache._collect_arrays(value, arrays)
        if arrays:
            mx.eval(*arrays)

    @staticmethod
    def _collect_arrays(value: Any, out: list[mx.array]) -> None:
        if isinstance(value, mx.array):
            out.append(value)
        elif isinstance(value, (tuple, list)):
            for item in value:
                PromptCache._collect_arrays(item, out)
        elif isinstance(value, Mapping):
            for item in value.values():
                PromptCache._collect_arrays(item, out)


class _PromptCacheItemsView(ItemsView[K, V]):
    __slots__ = ()

    def __iter__(self) -> Iterator[tuple[K, V]]:
        for key in tuple(self._mapping):
            if key in self._mapping:
                yield key, self._mapping[key]


class _PromptCacheValuesView(ValuesView[V]):
    __slots__ = ()

    def __iter__(self) -> Iterator[V]:
        for key in tuple(self._mapping):
            if key in self._mapping:
                yield self._mapping[key]
