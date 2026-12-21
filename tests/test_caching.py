# ruff: noqa: INP001
"""Check ``ttl_cache`` expiration, capacity, and thread-safety behavior offline."""

from __future__ import annotations

import contextlib
import math
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

from nvitop.api.caching import ttl_cache


if TYPE_CHECKING:
    from collections.abc import Iterator


class _FakeClock:
    """Deterministic controllable clock for ``ttl_cache`` unit tests."""

    __slots__ = ('now',)

    def __init__(self, initial: float = 0.0) -> None:
        """Initialize the fake clock at ``initial`` seconds."""
        self.now = initial

    def __call__(self) -> float:
        """Return the current synthetic timestamp."""
        return self.now

    def advance(self, delta: float) -> float:
        """Advance the synthetic timestamp by ``delta`` seconds."""
        self.now += delta
        return self.now


@contextlib.contextmanager
def _assert_raises(expected_exception: type[BaseException]) -> Iterator[None]:
    """Assert that the enclosed block raises ``expected_exception``."""
    try:
        yield
    except expected_exception:
        return
    msg = f'Expected {expected_exception.__name__} to be raised'
    raise AssertionError(msg)


class TestTTLCache(unittest.TestCase):
    """Exercise ``ttl_cache`` across bounded, unbounded, and zero-capacity modes."""

    def test_unbounded_maxsize_none_respects_ttl_and_never_evicts_live_entries(self) -> None:
        """``maxsize=None`` keeps arbitrary live keys and expires them once ``timer() >= expires``."""
        clock = _FakeClock(100.0)
        calls = 0

        @ttl_cache(maxsize=None, ttl=10.0, timer=clock)
        def compute(key: int) -> tuple[int, int]:
            nonlocal calls
            calls += 1
            return key, calls

        assert compute.cache_parameters() == {'maxsize': None, 'typed': False}  # type: ignore[attr-defined]
        info = compute.cache_info()  # type: ignore[attr-defined]
        assert (info.hits, info.misses, info.maxsize, info.currsize) == (0, 0, None, 0)

        for idx in range(300):
            assert compute(idx) == (idx, idx + 1)

        info = compute.cache_info()  # type: ignore[attr-defined]
        assert (info.hits, info.misses, info.maxsize, info.currsize) == (0, 300, None, 300)

        clock.advance(9.5)
        for idx in range(300):
            assert compute(idx) == (idx, idx + 1)

        assert calls == 300
        info = compute.cache_info()  # type: ignore[attr-defined]
        assert (info.hits, info.misses, info.maxsize, info.currsize) == (300, 300, None, 300)

        # Advance to exact expiration boundary (now == expires -> expired).
        clock.advance(0.5)
        info = compute.cache_info()  # type: ignore[attr-defined]
        assert (info.hits, info.misses, info.maxsize, info.currsize) == (300, 300, None, 0)

        assert compute(0) == (0, 301)
        info = compute.cache_info()  # type: ignore[attr-defined]
        assert (info.hits, info.misses, info.maxsize, info.currsize) == (300, 301, None, 1)

    def test_unbounded_maxsize_none_purges_expired_entries_on_new_insertions(self) -> None:
        """Inserting new keys into ``maxsize=None`` purges already-expired entries."""
        clock = _FakeClock(0.0)
        calls: list[str] = []

        @ttl_cache(maxsize=None, ttl=5.0, timer=clock)
        def load(name: str) -> str:
            calls.append(name)
            return f'{name}:{len(calls)}'

        assert load('a') == 'a:1'
        assert load('b') == 'b:2'

        clock.advance(5.0)
        assert load('c') == 'c:3'

        info = load.cache_info()  # type: ignore[attr-defined]
        assert info.currsize == 1
        assert load('c') == 'c:3'
        assert load('a') == 'a:4'

    def test_staggered_expiration_and_expired_key_refresh(self) -> None:
        """Staggered entries expire independently and refreshed keys move to the newest expiry."""
        clock = _FakeClock(0.0)
        version = 0

        @ttl_cache(maxsize=None, ttl=10.0, timer=clock)
        def fetch(key: str) -> tuple[str, int]:
            nonlocal version
            version += 1
            return key, version

        assert fetch('a') == ('a', 1)  # expires at 10.0
        clock.advance(4.0)
        assert fetch('b') == ('b', 2)  # expires at 14.0
        clock.advance(4.0)
        assert fetch('c') == ('c', 3)  # expires at 18.0

        clock.advance(2.0)  # now == 10.0: 'a' expired, 'b' and 'c' still live
        assert fetch('b') == ('b', 2)
        assert fetch('c') == ('c', 3)
        assert fetch('a') == ('a', 4)  # refreshed, now expires at 20.0

        clock.advance(4.0)  # now == 14.0: 'b' expired, 'c' (18.0) and 'a' (20.0) still live
        info = fetch.cache_info()  # type: ignore[attr-defined]
        assert (info.hits, info.misses, info.currsize) == (2, 4, 2)
        assert fetch('c') == ('c', 3)
        assert fetch('a') == ('a', 4)
        assert fetch('b') == ('b', 5)

    def test_bounded_maxsize_eviction_and_expiration_slot_reuse(self) -> None:
        """Bounded caches evict the oldest live entry when full, or reuse expired slots first."""
        clock = _FakeClock(0.0)
        calls = 0

        @ttl_cache(maxsize=2, ttl=10.0, timer=clock)
        def square(value: int) -> tuple[int, int]:
            nonlocal calls
            calls += 1
            return value * value, calls

        assert square(2) == (4, 1)  # expires at 10.0
        clock.advance(3.0)
        assert square(3) == (9, 2)  # expires at 13.0
        clock.advance(1.0)
        assert square(4) == (16, 3)  # full with live keys -> evicts key 2

        assert square(3) == (9, 2)
        assert square(4) == (16, 3)
        assert square(2) == (4, 4)  # key 2 was evicted earlier; now evicts key 3

        # Advance so key 4 (expires at 14.0) expires while key 2 (expires at 14.0) also expires.
        square.cache_clear()  # type: ignore[attr-defined]
        assert square(10) == (100, 5)  # t=4.0, expires at 14.0
        clock.advance(5.0)
        assert square(20) == (400, 6)  # t=9.0, expires at 19.0
        clock.advance(5.0)  # t=14.0: key 10 expired, key 20 still live
        assert square(30) == (900, 7)  # reuses expired slot; key 20 must remain cached
        assert square(20) == (400, 6)
        assert square(30) == (900, 7)

    def test_zero_and_negative_maxsize_disables_caching_consistently(self) -> None:
        """``maxsize=0`` and negative ``maxsize`` disable caching while preserving metadata."""
        clock = _FakeClock(10.0)
        calls = 0

        @ttl_cache(maxsize=-5, ttl=30.0, timer=clock, typed=True)
        def passthrough(value: object) -> tuple[object, int]:
            nonlocal calls
            calls += 1
            return value, calls

        assert passthrough.cache_parameters() == {'maxsize': 0, 'typed': True}  # type: ignore[attr-defined]
        assert passthrough('x') == ('x', 1)
        assert passthrough('x') == ('x', 2)
        unhashable = ['unhashable']
        assert passthrough(unhashable) == (unhashable, 3)

        info = passthrough.cache_info()  # type: ignore[attr-defined]
        assert (info.hits, info.misses, info.maxsize, info.currsize) == (0, 3, 0, 0)

        passthrough.cache_clear()  # type: ignore[attr-defined]
        info = passthrough.cache_info()  # type: ignore[attr-defined]
        assert (info.hits, info.misses, info.maxsize, info.currsize) == (0, 0, 0, 0)

    def test_zero_ttl_misses_every_call_without_retaining_entries(self) -> None:
        """``ttl=0.0`` misses on every call and keeps ``currsize == 0``."""
        clock = _FakeClock(50.0)
        bounded_calls = 0
        unbounded_calls = 0

        @ttl_cache(maxsize=64, ttl=0.0, timer=clock)
        def bounded(key: str) -> tuple[str, int]:
            nonlocal bounded_calls
            bounded_calls += 1
            return key, bounded_calls

        @ttl_cache(maxsize=None, ttl=0.0, timer=clock)
        def unbounded(key: str) -> tuple[str, int]:
            nonlocal unbounded_calls
            unbounded_calls += 1
            return key, unbounded_calls

        assert bounded('same') == ('same', 1)
        assert bounded('same') == ('same', 2)
        bounded_info = bounded.cache_info()  # type: ignore[attr-defined]
        assert (
            bounded_info.hits,
            bounded_info.misses,
            bounded_info.maxsize,
            bounded_info.currsize,
        ) == (0, 2, 64, 0)

        assert unbounded('same') == ('same', 1)
        assert unbounded('same') == ('same', 2)
        unbounded_info = unbounded.cache_info()  # type: ignore[attr-defined]
        assert (
            unbounded_info.hits,
            unbounded_info.misses,
            unbounded_info.maxsize,
            unbounded_info.currsize,
        ) == (0, 2, None, 0)

    def test_typed_cache_keys_and_cache_clear(self) -> None:
        """``typed=True`` separates ``int`` and ``float`` keys for positional and keyword calls."""
        clock = _FakeClock(0.0)
        calls = 0

        @ttl_cache(maxsize=None, ttl=10.0, timer=clock, typed=True)
        def identity(value: float, *, scale: float = 1) -> tuple[int, str, str]:
            nonlocal calls
            calls += 1
            return calls, type(value).__name__, type(scale).__name__

        assert identity.cache_parameters() == {'maxsize': None, 'typed': True}  # type: ignore[attr-defined]
        assert identity(1, scale=2) == (1, 'int', 'int')
        assert identity(1.0, scale=2) == (2, 'float', 'int')
        assert identity(1, scale=2.0) == (3, 'int', 'float')
        assert identity(1, scale=2) == (1, 'int', 'int')

        info = identity.cache_info()  # type: ignore[attr-defined]
        assert (info.hits, info.misses, info.maxsize, info.currsize) == (1, 3, None, 3)

        identity.cache_clear()  # type: ignore[attr-defined]
        info = identity.cache_info()  # type: ignore[attr-defined]
        assert (info.hits, info.misses, info.maxsize, info.currsize) == (0, 0, None, 0)

    def test_direct_decorator_and_invalid_arguments(self) -> None:
        """Bare ``@ttl_cache`` uses defaults, while invalid parameters raise clear errors."""

        @ttl_cache
        def add_one(value: int) -> int:
            return value + 1

        assert add_one(4) == 5
        assert add_one(4) == 5
        assert add_one.cache_parameters() == {'maxsize': 128, 'typed': False}  # type: ignore[attr-defined]
        info = add_one.cache_info()  # type: ignore[attr-defined]
        assert (info.hits, info.misses, info.maxsize, info.currsize) == (1, 1, 128, 1)

        with _assert_raises(TypeError):
            ttl_cache('invalid')  # type: ignore[call-overload]
        with _assert_raises(ValueError):
            ttl_cache(maxsize=8, ttl=-0.1)
        with _assert_raises(ValueError):
            ttl_cache(maxsize=8, ttl=math.nan)
        with _assert_raises(TypeError):
            ttl_cache(maxsize=8, timer=None)  # type: ignore[call-overload]

    def test_expired_lookup_removes_stale_entry_even_on_out_of_order_or_error(self) -> None:
        """Accessing an expired key removes its stale entry even if refresh fails or clock stepped."""
        clock = _FakeClock(100.0)
        should_fail = False
        calls = 0

        @ttl_cache(maxsize=None, ttl=10.0, timer=clock)
        def unstable(key: str) -> tuple[str, int]:
            nonlocal calls
            calls += 1
            if should_fail:
                raise RuntimeError('refresh failed')
            return key, calls

        assert unstable('first') == ('first', 1)  # expires at 110.0
        clock.now = 90.0  # Simulate non-monotonic wall-clock step backward.
        assert unstable('second') == ('second', 2)  # expires at 100.0 (earlier than 'first')

        clock.now = 105.0  # 'second' is expired, 'first' is still live.
        should_fail = True
        with _assert_raises(RuntimeError):
            unstable('second')

        # Stale 'second' must already be evicted even though 'first' at queue front is still live.
        info = unstable.cache_info()  # type: ignore[attr-defined]
        assert info.currsize == 1
        should_fail = False
        assert unstable('first') == ('first', 1)
        assert unstable('second') == ('second', 4)

    def test_concurrent_misses_and_expired_refreshes_are_thread_safe(self) -> None:
        """Concurrent misses and post-expiry refreshes maintain accurate thread-safe statistics."""
        clock = _FakeClock(0.0)
        num_threads = 8
        keys_per_thread = 16
        barrier = threading.Barrier(num_threads)
        call_lock = threading.Lock()
        evaluations = 0

        @ttl_cache(maxsize=None, ttl=10.0, timer=clock)
        def work(key: int) -> tuple[int, int]:
            nonlocal evaluations
            with call_lock:
                evaluations += 1
                generation = round(clock.now)
            return key, generation

        def worker() -> list[tuple[int, int]]:
            barrier.wait()
            return [work(idx) for idx in range(keys_per_thread)]

        with ThreadPoolExecutor(max_workers=num_threads) as pool:
            first_wave = [
                future.result() for future in [pool.submit(worker) for _ in range(num_threads)]
            ]

        for results in first_wave:
            assert results == [(idx, 0) for idx in range(keys_per_thread)]

        total_first_calls = num_threads * keys_per_thread
        info = work.cache_info()  # type: ignore[attr-defined]
        assert info.hits + info.misses == total_first_calls
        assert info.misses == evaluations
        assert info.currsize == keys_per_thread

        # Expire all entries and trigger another synchronized concurrent wave.
        clock.advance(10.0)
        barrier.reset()
        with ThreadPoolExecutor(max_workers=num_threads) as pool:
            second_wave = [
                future.result() for future in [pool.submit(worker) for _ in range(num_threads)]
            ]

        for results in second_wave:
            assert results == [(idx, 10) for idx in range(keys_per_thread)]

        info = work.cache_info()  # type: ignore[attr-defined]
        assert info.hits + info.misses == 2 * total_first_calls
        assert info.misses == evaluations
        assert info.currsize == keys_per_thread
