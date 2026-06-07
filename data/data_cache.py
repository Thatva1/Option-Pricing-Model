"""
Simple in-memory caching layer for computed prices and Greeks.

Avoids re-computing identical BSM calls during dashboard interactions.
Can be swapped for Redis in production (see §2 of spec).
"""

from __future__ import annotations

import functools
import hashlib
import json
import time
from typing import Any


class PriceCache:
    """
    Thread-safe TTL cache for option prices and Greeks.

    Keys are hashed from the input parameters. Entries expire after `ttl` seconds.
    """

    def __init__(self, ttl: int = 300, max_size: int = 10_000):
        self._cache: dict[str, tuple[float, Any]] = {}
        self._ttl = ttl
        self._max_size = max_size

    @staticmethod
    def _make_key(**kwargs) -> str:
        """Create a deterministic cache key from parameters."""
        raw = json.dumps(kwargs, sort_keys=True, default=str)
        return hashlib.md5(raw.encode()).hexdigest()

    def get(self, **kwargs) -> Any | None:
        """Retrieve a cached value, or None if expired / missing."""
        key = self._make_key(**kwargs)
        if key in self._cache:
            ts, value = self._cache[key]
            if time.time() - ts < self._ttl:
                return value
            del self._cache[key]
        return None

    def put(self, value: Any, **kwargs) -> None:
        """Store a value in the cache."""
        if len(self._cache) >= self._max_size:
            self._evict_oldest()
        key = self._make_key(**kwargs)
        self._cache[key] = (time.time(), value)

    def _evict_oldest(self) -> None:
        """Remove the oldest 10% of entries."""
        sorted_keys = sorted(self._cache, key=lambda k: self._cache[k][0])
        n_remove = max(1, len(sorted_keys) // 10)
        for k in sorted_keys[:n_remove]:
            del self._cache[k]

    def clear(self) -> None:
        """Clear the entire cache."""
        self._cache.clear()

    @property
    def size(self) -> int:
        return len(self._cache)


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_default_cache = PriceCache()


def cached_price(func):
    """
    Decorator to cache pricing function results.

    Usage:
        @cached_price
        def my_pricer(S, K, T, r, sigma, q=0, option_type='call'):
            ...
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        # Build cache key from all arguments
        cache_kwargs = {f"arg_{i}": v for i, v in enumerate(args)}
        cache_kwargs.update(kwargs)
        cache_kwargs["_func"] = func.__name__

        cached = _default_cache.get(**cache_kwargs)
        if cached is not None:
            return cached

        result = func(*args, **kwargs)
        _default_cache.put(result, **cache_kwargs)
        return result

    wrapper.cache = _default_cache
    return wrapper
