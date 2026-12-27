"""
The wait of the .tox Receiver between its connect attempts, and what the Textport says about it.

import_frame() connects when no sender is there yet. The wait after each failed attempt walks
``_RetryState.backoff_intervals`` = (1, 2, 4, 8, 16, 32, 64, 120) frames and stays at 120. The log
"Waiting for sender..." comes with each of the first 20 attempts, then one last "Sender not found.
Will keep retrying silently.", then nothing.

No sender runs in these tests, so each attempt fails at the missing segment.
request_immediate_reconnect() takes the place of the frames of the wait.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fakes.receiver_rig import ToxRig, tox_rig
from TDReceiver import TDReceiverEngine


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch) -> Iterator[ToxRig]:
    yield from tox_rig(monkeypatch)


def _force_attempt(engine: TDReceiverEngine, log_calls: list[str]) -> None:
    """Force the next import_frame() call to attempt reconnection immediately."""
    engine.request_immediate_reconnect()
    log_calls.clear()
    assert engine.import_frame(handle=None) is False


def test_backoff_walks_table_then_clamps(rig: ToxRig) -> None:
    engine, log_calls = rig.engine, rig.logs

    backoff_intervals = (1, 2, 4, 8, 16, 32, 64, 120)
    # After attempt N, retry_interval_frames == backoff_intervals[min(N, len-1)].
    expected_after_attempt = [backoff_intervals[min(n, len(backoff_intervals) - 1)] for n in range(1, 10)]

    for attempt, expected_interval in enumerate(expected_after_attempt, start=1):
        _force_attempt(engine, log_calls)
        assert engine._retry.connect_attempts == attempt
        assert engine._retry.retry_interval_frames == expected_interval, (
            f"After attempt {attempt}, retry_interval_frames must be {expected_interval} "
            f"(backoff_intervals[min({attempt}, 7)])."
        )

    # Once clamped at the table's last entry (120), further attempts must stay there.
    assert engine._retry.retry_interval_frames == backoff_intervals[-1]


def test_wait_gate_blocks_reattempt_before_interval_elapses(rig: ToxRig) -> None:
    """A frame before the end of the wait makes no attempt."""
    engine = rig.engine
    assert rig.cook() is False  # attempt 1 -> retry_interval_frames becomes 2
    assert engine._retry.connect_attempts == 1
    assert engine._retry.retry_interval_frames == 2

    assert rig.cook() is False
    assert engine._retry.connect_attempts == 1

    assert rig.cook() is False
    assert engine._retry.connect_attempts == 2


def test_logging_stops_silently_past_max_connect_attempts(rig: ToxRig) -> None:
    """Attempts 1..20 log 'Waiting for sender...' every time; attempt 21 logs exactly the
    'Sender not found... retrying silently' message once; attempts 22+ log neither."""
    engine, log_calls = rig.engine, rig.logs

    for attempt in range(1, 21):
        _force_attempt(engine, log_calls)
        assert engine._retry.connect_attempts == attempt
        assert any("Waiting for sender" in m for m in log_calls), f"Attempt {attempt} must log a waiting message."

    # Attempt 21: exceeds max_connect_attempts (20) -> the one-time "silent from now on" log.
    _force_attempt(engine, log_calls)
    assert engine._retry.connect_attempts == 21
    assert not any("Waiting for sender" in m for m in log_calls)
    assert any("keep retrying silently" in m for m in log_calls)

    # Attempt 22: neither of the two. (The reason of each failure is a Debug message, not forced.)
    _force_attempt(engine, log_calls)
    assert engine._retry.connect_attempts == 22
    assert not any("Waiting for sender" in m or "silently" in m for m in log_calls)
