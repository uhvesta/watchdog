from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from watchdog.utils import delayed_queue
from watchdog.utils.delayed_queue import DelayedQueue


@pytest.mark.flaky(max_runs=5, min_passes=1)
def test_delayed_get():
    delay = 2
    q = DelayedQueue[str](delay)
    q.put("", delay=True)
    inserted = time.monotonic()
    q.get()
    elapsed = time.monotonic() - inserted
    # The lower bound is what proves the delay was honoured. The upper bound
    # only has to catch a doubled delay or a blocking get(), so leave it
    # generous: CI runs with `pytest -n auto`, and a worker can be descheduled
    # for a moment right after `sleep()` returns. Wall-clock time is not
    # suitable here, the queue itself relies on the monotonic clock.
    assert delay - 0.01 < elapsed < delay * 1.5


@pytest.mark.flaky(max_runs=5, min_passes=1)
def test_nondelayed_get():
    q = DelayedQueue[str](2)
    q.put("")
    inserted = time.monotonic()
    q.get()
    elapsed = time.monotonic() - inserted
    # Far less than 1 second
    assert elapsed < 1


@pytest.mark.parametrize("clock_adjustment", [-3600, 0, 3600])
def test_delay_ignores_wall_clock_adjustments(monkeypatch, clock_adjustment):
    elapsed = 0.0
    wall_time = 10000.0
    sleeps = []

    def sleep(seconds):
        nonlocal elapsed, wall_time
        sleeps.append(seconds)
        elapsed += seconds
        wall_time += seconds

    clock = SimpleNamespace(monotonic=lambda: elapsed, time=lambda: wall_time, sleep=sleep)
    monkeypatch.setattr(delayed_queue, "time", clock)

    queue = DelayedQueue[str](1)
    queue.put("event", delay=True)
    elapsed += 0.25
    wall_time += 0.25 + clock_adjustment

    assert queue.get() == "event"
    assert sleeps == [0.75]


def test_delay_attribute():
    queue = DelayedQueue[str](2)
    assert queue.delay == 2


def test_deprecated_delay_sec_attribute():
    queue = DelayedQueue[str](2)

    with pytest.warns(
        DeprecationWarning,
        match=r"'delay_sec' is deprecated and will be removed in 9\.0\.0, use 'delay' instead",
    ) as record:
        assert queue.delay_sec == 2
    # The warning points at the caller, not at watchdog.
    assert record[0].filename == __file__

    with pytest.warns(DeprecationWarning, match="'delay_sec' is deprecated"):
        queue.delay_sec = 3
    assert queue.delay == 3


@pytest.mark.parametrize("remove_while_sleeping", [False, True])
def test_mixed_delays(monkeypatch, remove_while_sleeping):
    q = DelayedQueue[str](0.25)
    q.put("a", delay=False)
    q.put("b", delay=True)
    q.put("c", delay=False)

    if remove_while_sleeping:
        entered_wait = threading.Event()
        allow_wakeup = threading.Event()
        orig_sleep = delayed_queue.time.sleep

        def synchronized_sleep(secs: float) -> None:
            entered_wait.set()
            assert allow_wakeup.wait(timeout=2.0)
            orig_sleep(secs)

        monkeypatch.setattr(delayed_queue.time, "sleep", synchronized_sleep)

        def _consumer(results: list[str | None]) -> None:
            results.append(q.get())  # "a"
            results.append(q.get())  # enters sleep on "b", then returns "c" after "b" is removed

        results: list[str | None] = []
        t = threading.Thread(target=_consumer, args=(results,), daemon=True)
        t.start()
        assert entered_wait.wait(timeout=2.0)
        assert q.remove(lambda x: x == "b") == "b"
        allow_wakeup.set()
        t.join(timeout=2.0)
        assert not t.is_alive()
        assert results == ["a", "c"]
    else:
        q.delay = 0.01
        assert [q.get() for _ in range(3)] == ["a", "b", "c"]

    q.close()
    assert q.get() is None


def test_close_wakes_all_waiting_consumers():
    q = DelayedQueue[str](0.1)
    results: list[str | None] = []
    results_lock = threading.Lock()
    ready = threading.Barrier(3)

    def _consumer() -> None:
        ready.wait(timeout=2.0)
        res = q.get()
        with results_lock:
            results.append(res)

    threads = [threading.Thread(target=_consumer, daemon=True) for _ in range(2)]
    for t in threads:
        t.start()

    ready.wait(timeout=2.0)
    time.sleep(0.01)
    q.close()

    for t in threads:
        t.join(timeout=2.0)
        assert not t.is_alive()
    assert results == [None, None]


def test_close_during_delayed_get_returns_none(monkeypatch):
    q = DelayedQueue[str](0.25)
    q.put("item", delay=True)

    entered_sleep = threading.Event()
    allow_wakeup = threading.Event()
    orig_sleep = delayed_queue.time.sleep

    def synchronized_sleep(secs: float) -> None:
        entered_sleep.set()
        assert allow_wakeup.wait(timeout=2.0)
        orig_sleep(secs)

    monkeypatch.setattr(delayed_queue.time, "sleep", synchronized_sleep)

    results: list[str | None] = []

    def _consumer() -> None:
        results.append(q.get())

    t = threading.Thread(target=_consumer, daemon=True)
    t.start()
    assert entered_sleep.wait(timeout=2.0)
    q.close()
    allow_wakeup.set()
    t.join(timeout=2.0)
    assert not t.is_alive()
    assert results == [None]


def test_requeued_same_object_honors_new_delay(monkeypatch):
    now = 0.0
    sleeps: list[float] = []
    entered_first_sleep = threading.Event()
    allow_first_wakeup = threading.Event()

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        start = now
        sleeps.append(seconds)
        if len(sleeps) == 1:
            entered_first_sleep.set()
            assert allow_first_wakeup.wait(timeout=2.0)
        now = max(now, start + seconds)

    clock = SimpleNamespace(monotonic=lambda: now, sleep=fake_sleep)
    monkeypatch.setattr(delayed_queue, "time", clock)

    q = DelayedQueue[object](1.0)
    item = object()
    q.put(item, delay=True)

    results: list[object | None] = []

    def _consumer() -> None:
        results.append(q.get())

    t = threading.Thread(target=_consumer, daemon=True)
    t.start()

    assert entered_first_sleep.wait(timeout=2.0)
    now = 0.5
    assert q.remove(lambda x: x is item) is item
    q.put(item, delay=True)
    allow_first_wakeup.set()

    t.join(timeout=2.0)
    assert not t.is_alive()
    assert results == [item]
    assert sleeps == [1.0, 0.5]
