"""
Injected-fake tests for the real ``wait_slot_impl`` C++ state machine.

Unlike ``test_wait_backend_fake.py`` (which drives the independent, pure-Python
``FakeWaitBackend`` double) and ``test_native_smoke.py`` (which requires a real
Windows box with a loaded CUDA runtime), these tests drive the *actual* compiled
state machine in ``native_waiter.cpp`` through its test-only ``wait_slot_test()``
pybind entry point, with Python-injected fake polling functions standing in for
``cudaEventQuery`` / ``write_idx`` / the block-phase nap / the clock.

Requires only that the ``_native_waiter`` extension is compiled (Windows) — no
GPU or loaded cudart needed, since ``set_cuda_event_query()`` is never called
here and the fakes never touch real CUDA state. This is a lighter bar than
``test_native_smoke.py``'s ``_native_module_present()`` (which also requires a
real cudart), so this file can run on any Windows box with `pip install .`
done, GPU or not.

In CI, native-build.yml, wheels.yml and release.yml run this file against the
installed native wheel. They pass `-o pythonpath=tests`, because the `pythonpath` of
pyproject.toml puts `src` first, which has no compiled extension there and hides the
wheel. They also set CUDALINK_TESTS_REQUIRE_NATIVE=1, so that a missing extension
fails these tests and does not skip them. ci.yml deselects `requires_native`.

Run:
    pytest tests/core/test_native_state_machine.py -m requires_native -v
"""

from __future__ import annotations

import os

import pytest


def _native_waiter_present() -> bool:
    """Return True if the compiled _native_waiter extension is importable.

    Deliberately does NOT require a loaded cudart / real GPU (contrast with
    test_native_smoke.py's _native_module_present()) -- these tests never call
    set_cuda_event_query() or touch real CUDA state.
    """
    try:
        import cuda_link._native_waiter  # noqa: F401, PLC0415
    except ImportError:
        return False
    return True


_skip_no_native_waiter = pytest.mark.skipif(
    os.environ.get("CUDALINK_TESTS_REQUIRE_NATIVE") != "1" and not _native_waiter_present(),
    reason="native _native_waiter not built -- see README.md",
)

pytestmark = [pytest.mark.requires_native, _skip_no_native_waiter]


# ---------------------------------------------------------------------------
# Fake clock / polling primitives shared across tests.
# ---------------------------------------------------------------------------


class _FakeClock:
    """Monotonically-advancing fake microsecond clock, advanced explicitly by tests.

    Passed as wait_slot_test's now_us callable. Every call to nap() (the
    block-phase's bounded pacing primitive) also advances the clock by the
    requested duration, mimicking a real timer wait elapsing, so deadline math
    behaves realistically without any real sleeping.
    """

    def __init__(self, start_us: float = 0.0) -> None:
        self.t = start_us

    def now_us(self) -> float:
        return self.t

    def advance(self, delta_us: float) -> None:
        self.t += delta_us


def _wait_slot_test(**kwargs):
    from cuda_link._native_waiter import wait_slot_test  # noqa: PLC0415

    from cuda_link._wait_backend import WaitResult, WaitStatus  # noqa: PLC0415

    status_int, waited_us, method = wait_slot_test(**kwargs)
    status = {
        0: WaitStatus.READY_SPIN,
        1: WaitStatus.READY_DOORBELL,
        2: WaitStatus.READY_LATE,
        3: WaitStatus.TIMEOUT,
        4: WaitStatus.READY_POLL,
        5: WaitStatus.CUDA_ERROR,
    }[status_int]
    return WaitResult(status=status, waited_us=waited_us, method=method)


# ---------------------------------------------------------------------------
# Baseline behaviors
# ---------------------------------------------------------------------------


def test_ready_spin_when_event_already_signaled():
    """An event that's ready from the very first spin-phase check returns READY_SPIN."""
    clock = _FakeClock()
    result = _wait_slot_test(
        event_query=lambda ptr: True,
        read_write_idx=lambda addr: 0,
        nap=lambda nap_us: pytest.fail("nap must not run when the spin phase catches the event"),
        now_us=clock.now_us,
        event_ptr=0x1000,
        doorbell_handle=0x2000,
        write_idx_addr=0x3000,
        last_write_idx=5,
        spin_us=200,
        timeout_ms=1000,
    )
    assert result.status.name == "READY_SPIN"


def test_default_spin_budget_catches_an_event_that_completes_at_300us():
    """Regression (2026-11-18): a C++ Out TOP's slot event completes 0.11-0.28 ms after publish.

    With the default ``ImportPolicy.wait_spin_us`` the spin phase must catch an event that
    becomes ready 300 us into the wait. A budget below that (the former 200 us) falls into the
    block phase, whose nap takes about 0.5 ms on Windows: get_frame() p50 went to 0.75 ms.
    """
    from cuda_link._importer_port import ImportPolicy  # noqa: PLC0415

    clock = _FakeClock()

    def event_query(ptr):
        clock.advance(10.0)  # one poll costs 10 us of fake time
        return clock.t >= 300.0

    result = _wait_slot_test(
        event_query=event_query,
        read_write_idx=lambda addr: 0,
        nap=lambda nap_us: pytest.fail("the default spin budget must cover a 300 us completion"),
        now_us=clock.now_us,
        event_ptr=0x1000,
        doorbell_handle=0x2000,
        write_idx_addr=0x3000,
        last_write_idx=5,
        spin_us=ImportPolicy().wait_spin_us,
        timeout_ms=1000,
    )
    assert result.status.name == "READY_SPIN"
    assert result.waited_us < 400.0


def test_timeout_when_nothing_ever_ready():
    """Event never ready -- must hit the deadline, not hang."""
    clock = _FakeClock()

    def nap(nap_us):
        clock.advance(float(nap_us))  # simulate a real bounded wait consuming time

    result = _wait_slot_test(
        event_query=lambda ptr: False,
        read_write_idx=lambda addr: 0,
        nap=nap,
        now_us=clock.now_us,
        event_ptr=0x1000,
        doorbell_handle=0x2000,
        write_idx_addr=0x3000,
        last_write_idx=5,
        spin_us=0,
        timeout_ms=10,  # 10ms deadline
    )
    assert result.status.name == "TIMEOUT"


def test_block_phase_catch_with_doorbell_present_reports_ready_doorbell():
    """A block-phase catch (event ready after one nap) with a doorbell channel
    present reports READY_DOORBELL -- the status name is attribution only; the
    doorbell itself is never waited on (2026-07-06 timer-nap fix)."""
    clock = _FakeClock()
    calls = {"event": 0, "naps": 0}

    def event_query(ptr):
        calls["event"] += 1
        return calls["event"] >= 2  # not ready first check, ready after one nap

    def nap(nap_us):
        calls["naps"] += 1
        clock.advance(float(nap_us))

    result = _wait_slot_test(
        event_query=event_query,
        read_write_idx=lambda addr: 0,
        nap=nap,
        now_us=clock.now_us,
        event_ptr=0x1000,
        doorbell_handle=0x2000,
        write_idx_addr=0x3000,
        last_write_idx=5,
        spin_us=0,
        timeout_ms=1000,
    )
    assert result.status.name == "READY_DOORBELL"
    assert calls["naps"] == 1
    assert result.method == 4  # kMethodTimerNap -- distinguishes fixed builds in telemetry


def test_ready_poll_when_no_doorbell_available():
    """doorbell_handle=0 -- the same timer-nap loop runs, but the status must be
    READY_POLL, never claiming a doorbell that was not there."""
    clock = _FakeClock()
    calls = {"n": 0}

    def event_query(ptr):
        calls["n"] += 1
        return calls["n"] >= 3

    def nap(nap_us):
        clock.advance(float(nap_us))

    result = _wait_slot_test(
        event_query=event_query,
        read_write_idx=lambda addr: 0,
        nap=nap,
        now_us=clock.now_us,
        event_ptr=0x1000,
        doorbell_handle=0,  # no doorbell
        write_idx_addr=0x3000,
        last_write_idx=5,
        spin_us=0,
        timeout_ms=1000,
    )
    assert result.status.name == "READY_POLL"
    assert result.method == 4


def test_nap_is_clamped_to_remaining_deadline():
    """The block phase must never nap past the deadline: once the remaining
    budget drops below the standard nap, the nap request shrinks to fit (and is
    never zero, so forward progress is guaranteed)."""
    clock = _FakeClock()
    naps: list[int] = []

    def event_query(ptr):
        clock.advance(150.0)  # each re-check itself consumes time
        return False

    def nap(nap_us):
        naps.append(nap_us)
        clock.advance(float(nap_us))

    result = _wait_slot_test(
        event_query=event_query,
        read_write_idx=lambda addr: 0,
        nap=nap,
        now_us=clock.now_us,
        event_ptr=0x1000,
        doorbell_handle=0x2000,
        write_idx_addr=0x3000,
        last_write_idx=5,
        spin_us=0,
        timeout_ms=1,  # 1000us deadline
    )
    assert result.status.name == "TIMEOUT"
    assert naps, "block phase must have napped at least once"
    assert all(0 < n <= 200 for n in naps), f"naps must be bounded by kBlockNapUs: {naps}"
    assert naps[-1] < 200, f"final nap must be clamped below the standard 200us: {naps}"


# ---------------------------------------------------------------------------
# Hard CUDA errors and zero-timeout polls (2026-10-19 review item 2)
# ---------------------------------------------------------------------------

_CUDA_ERROR_ILLEGAL_ADDRESS = 700


def test_hard_error_in_spin_phase_reports_cuda_error_with_code():
    """A non-600 cudaEventQuery code is a hard error, not "not ready" -- it must
    surface immediately as CUDA_ERROR carrying the code, never as a TIMEOUT."""
    clock = _FakeClock()
    result = _wait_slot_test(
        event_query=lambda ptr: _CUDA_ERROR_ILLEGAL_ADDRESS,
        read_write_idx=lambda addr: 0,
        nap=lambda nap_us: pytest.fail("a hard error must not fall through to the block phase"),
        now_us=clock.now_us,
        event_ptr=0x1000,
        doorbell_handle=0x2000,
        write_idx_addr=0x3000,
        last_write_idx=5,
        spin_us=200,
        timeout_ms=1000,
    )
    assert result.status.name == "CUDA_ERROR"
    assert result.method == _CUDA_ERROR_ILLEGAL_ADDRESS


def test_hard_error_in_block_phase_reports_cuda_error_with_code():
    clock = _FakeClock()
    calls = {"n": 0}

    def event_query(ptr):
        calls["n"] += 1
        return 600 if calls["n"] < 3 else _CUDA_ERROR_ILLEGAL_ADDRESS  # pending, then a fault

    def nap(nap_us):
        clock.advance(float(nap_us))

    result = _wait_slot_test(
        event_query=event_query,
        read_write_idx=lambda addr: 0,
        nap=nap,
        now_us=clock.now_us,
        event_ptr=0x1000,
        doorbell_handle=0x2000,
        write_idx_addr=0x3000,
        last_write_idx=5,
        spin_us=0,
        timeout_ms=1000,
    )
    assert result.status.name == "CUDA_ERROR"
    assert result.method == _CUDA_ERROR_ILLEGAL_ADDRESS
    assert calls["n"] == 3


def test_int_codes_zero_and_600_behave_like_bools():
    """Int fakes: 0 is ready, 600 (cudaErrorNotReady) is pending."""
    clock = _FakeClock()
    calls = {"n": 0}

    def event_query(ptr):
        calls["n"] += 1
        return 0 if calls["n"] >= 2 else 600

    def nap(nap_us):
        clock.advance(float(nap_us))

    result = _wait_slot_test(
        event_query=event_query,
        read_write_idx=lambda addr: 0,
        nap=nap,
        now_us=clock.now_us,
        event_ptr=0x1000,
        doorbell_handle=0,
        write_idx_addr=0x3000,
        last_write_idx=5,
        spin_us=0,
        timeout_ms=1000,
    )
    assert result.status.name == "READY_POLL"


def test_zero_timeout_polls_once_and_reports_ready():
    """timeout_ms=0 with an already-signaled event must poll and report ready,
    not return TIMEOUT before ever querying the event."""
    clock = _FakeClock()
    calls = {"n": 0}

    def event_query(ptr):
        calls["n"] += 1
        return True

    result = _wait_slot_test(
        event_query=event_query,
        read_write_idx=lambda addr: 0,
        nap=lambda nap_us: pytest.fail("a ready zero-timeout poll must not nap"),
        now_us=clock.now_us,
        event_ptr=0x1000,
        doorbell_handle=0,
        write_idx_addr=0x3000,
        last_write_idx=5,
        spin_us=0,
        timeout_ms=0,
    )
    assert result.status.name == "READY_POLL"
    assert calls["n"] == 1


def test_zero_timeout_with_pending_event_times_out_after_one_poll():
    clock = _FakeClock()
    calls = {"n": 0}

    def event_query(ptr):
        calls["n"] += 1
        return False

    result = _wait_slot_test(
        event_query=event_query,
        read_write_idx=lambda addr: 0,
        nap=lambda nap_us: pytest.fail("a zero-timeout poll must not nap"),
        now_us=clock.now_us,
        event_ptr=0x1000,
        doorbell_handle=0x2000,
        write_idx_addr=0x3000,
        last_write_idx=5,
        spin_us=0,
        timeout_ms=0,
    )
    assert result.status.name == "TIMEOUT"
    assert calls["n"] == 1


def test_hr_nap_supported_on_this_host():
    """The load-time capability gate: any host these tests run on (Windows 10
    1803+, a floor every cuda-link deployment clears) must report support.

    The one test here that touches real Win32 state -- it creates and closes a
    single unnamed waitable timer, nothing shared or persistent.
    """
    from cuda_link._native_waiter import hr_nap_supported  # noqa: PLC0415

    assert hr_nap_supported() is True


# ---------------------------------------------------------------------------
# The regression test: the actual torn-frame race this fix closes.
# ---------------------------------------------------------------------------


def test_write_idx_advancing_does_not_short_circuit_a_pending_event():
    """The core regression test for the 2026-07-04 torn-frame fix.

    Before the fix, the block phase pre-checked write_idx and returned
    READY_LATE as soon as it advanced past last_write_idx -- even if THIS
    slot's own event was still not ready (simulating a producer that has
    raced ahead under async export while this slot's D2D copy is still in
    flight). That is exactly the scenario constructed here: write_idx reports
    a newer value than last_write_idx on every check, but event_query never
    returns True until well after several such checks.

    Assert: the call does NOT return early on the write_idx mismatch alone.
    It must keep waiting (and, per this test, correctly resolve once the
    event genuinely becomes ready) -- proving cudaEventQuery is the only exit
    condition, not write_idx.
    """
    clock = _FakeClock()
    calls = {"event": 0, "write_idx": 0}

    def read_write_idx(addr):
        calls["write_idx"] += 1
        # Always report a NEWER write_idx than what the caller observed --
        # the exact condition that used to trigger the unsafe READY_LATE
        # early-return.
        return 999

    def event_query(ptr):
        calls["event"] += 1
        # Not ready for the first several checks (simulating an in-flight
        # async D2D copy for THIS slot), then genuinely ready.
        return calls["event"] >= 5

    def nap(nap_us):
        clock.advance(float(nap_us))  # never a readiness signal -- forces repeated re-checks

    result = _wait_slot_test(
        event_query=event_query,
        read_write_idx=read_write_idx,
        nap=nap,
        now_us=clock.now_us,
        event_ptr=0x1000,
        doorbell_handle=0x2000,
        write_idx_addr=0x3000,
        last_write_idx=5,  # write_idx (999) != last_write_idx (5) from the very first check
        spin_us=0,
        timeout_ms=10_000,
    )
    # Must have genuinely waited for the event, not exited on write_idx alone.
    assert result.status.name in ("READY_DOORBELL", "READY_POLL")
    assert calls["event"] >= 5, "must have re-checked the event until it was genuinely ready"


def test_write_idx_advancing_with_event_never_ready_times_out_not_ready_late():
    """Same setup as above, but the event NEVER becomes ready -- must TIMEOUT,
    never fabricate a READY_LATE (or any other "ready") result from write_idx alone."""
    clock = _FakeClock()

    def read_write_idx(addr):
        return 999  # always "newer" than last_write_idx

    def nap(nap_us):
        clock.advance(float(nap_us))

    result = _wait_slot_test(
        event_query=lambda ptr: False,  # never ready
        read_write_idx=read_write_idx,
        nap=nap,
        now_us=clock.now_us,
        event_ptr=0x1000,
        doorbell_handle=0x2000,
        write_idx_addr=0x3000,
        last_write_idx=5,
        spin_us=0,
        timeout_ms=10,
    )
    assert result.status.name == "TIMEOUT"
