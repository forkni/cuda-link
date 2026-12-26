# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""When a closed Exporter frees what its consumers can still have open.

close() waits for the grace period and then frees. close(wait=False) returns at once and
leaves the ring to free_retired_rings(): the .tox Sender closes on TouchDesigner's main thread.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Generator
from multiprocessing.shared_memory import SharedMemory

import pytest

from cuda_link import ExportPolicy, FrameSpec, shm_protocol
from cuda_link import exporter as exporter_mod
from cuda_link._cuda_adapters import FakeCUDAAdapter
from cuda_link.exporter import Exporter, free_retired_rings, has_retired_ring

_SLOTS = 2
_GRACE = exporter_mod._IPC_CLOSE_GRACE_S


class _Time:
    """The time module of the exporter, with a clock that only sleep() and the test move."""

    def __init__(self, order: list[str]) -> None:
        self.now = 1000.0
        self._order = order

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self._order.append(f"sleep {seconds:.3f}")
        self.now += seconds

    def __getattr__(self, name: str) -> object:
        return getattr(time, name)


class _Cuda(FakeCUDAAdapter):
    """Logs each destroyed IPC event and each freed buffer."""

    def __init__(self, order: list[str], tag: str = "") -> None:
        super().__init__(device=0)
        self._order = order
        self._tag = tag
        self._ipc_events: list[object] = []

    def create_ipc_event(self) -> object:
        event = super().create_ipc_event()
        self._ipc_events.append(event)
        return event

    def destroy_event(self, event: object) -> None:
        if any(event is known for known in self._ipc_events):
            self._order.append(f"event{self._tag}")
        super().destroy_event(event)

    def free(self, dev_ptr: object) -> None:
        self._order.append(f"free{self._tag}")
        super().free(dev_ptr)


@pytest.fixture
def order() -> list[str]:
    return []


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch, order: list[str]) -> Generator[_Time, None, None]:
    fake = _Time(order)
    monkeypatch.setattr(exporter_mod, "time", fake)
    exporter_mod._RETIRED_RINGS.clear()
    yield fake
    exporter_mod._RETIRED_RINGS.clear()


def _open(cuda: FakeCUDAAdapter, name: str | None = None) -> Exporter:
    spec = FrameSpec(
        shm_name=name or f"test_retired_{uuid.uuid4().hex[:8]}",
        height=4,
        width=4,
        channels=4,
        dtype="uint8",
        num_slots=_SLOTS,
    )
    return Exporter.open(spec, policy=ExportPolicy.for_testing(), cuda=cuda)


def test_close_keeps_events_and_buffers_until_the_grace_period_is_over(clock: _Time, order: list[str]) -> None:
    """A consumer can still wait for an event: it must not go before the buffers may go."""
    exp = _open(_Cuda(order))

    exp.close()

    assert order == [f"sleep {_GRACE:.3f}"] + ["event"] * _SLOTS + ["free"] * _SLOTS
    assert not has_retired_ring(exp._spec.shm_name)


def test_close_without_wait_leaves_the_ring_and_tells_the_consumers(clock: _Time, order: list[str]) -> None:
    exp = _open(_Cuda(order))
    name = exp._spec.shm_name
    consumer = SharedMemory(name=name)
    try:
        exp.close(wait=False)

        assert order == []
        assert has_retired_ring(name)
        assert consumer.buf[shm_protocol.SHMLayout(_SLOTS).shutdown_offset] == 1
        assert exp.dev_ptrs == []
    finally:
        consumer.close()


def test_a_ring_is_freed_once_and_not_before_its_time(clock: _Time, order: list[str]) -> None:
    exp = _open(_Cuda(order))
    exp.close(wait=False)

    clock.now += _GRACE - 0.001
    free_retired_rings()
    assert order == []

    clock.now += 0.002
    free_retired_rings()
    free_retired_rings()
    assert order == ["event"] * _SLOTS + ["free"] * _SLOTS
    assert not has_retired_ring(exp._spec.shm_name)


def test_a_caller_that_does_not_come_back_waits_only_for_the_time_that_is_left(clock: _Time, order: list[str]) -> None:
    _open(_Cuda(order, "1")).close(wait=False)
    clock.now += 0.075
    _open(_Cuda(order, "2")).close(wait=False)

    free_retired_rings(wait=True)

    assert order == (
        ["sleep 0.025"]
        + ["event1"] * _SLOTS
        + ["free1"] * _SLOTS
        + ["sleep 0.075"]
        + ["event2"] * _SLOTS
        + ["free2"] * _SLOTS
    )
    free_retired_rings(wait=True)
    assert len(order) == 2 + 4 * _SLOTS, "With no ring left there is nothing to wait for."


def test_the_name_is_free_while_its_old_ring_waits(clock: _Time, order: list[str]) -> None:
    """The .tox Sender opens the new size at once: a waiting ring is no second sender."""
    first = _open(_Cuda(order))
    name = first._spec.shm_name
    first.close(wait=False)

    second = _open(_Cuda(order, "2"), name)

    assert second.is_ready()
    assert has_retired_ring(name)
    second.close()


def test_a_dead_cuda_context_leaves_no_ring(clock: _Time, order: list[str]) -> None:
    """Nothing can be freed then, so nobody may wait for it."""
    cuda = _Cuda(order)
    exp = _open(cuda)
    cuda._sticky_error = 999

    exp.close(wait=False)

    assert order == []
    assert not has_retired_ring(exp._spec.shm_name)
