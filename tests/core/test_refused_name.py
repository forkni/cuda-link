# SPDX-FileCopyrightText: 2026 Alexander Korneev
# SPDX-License-Identifier: MIT
"""RefusedName: when a refused sender may take a name that was held.

The vectors are the ones of test_refused_name in cpp_top/tests/topcore_tests.cpp, so the .tox
Sender and the C++ Out TOP wait by one rule. Pure: no clock, no segment, no GPU.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from cuda_link.sender_directory import REFUSED_NAME_FREE_MS, REFUSED_NAME_MAX_STEP_MS, RefusedName

_CPP_HEADER = Path(__file__).parents[2] / "cpp_top" / "src" / "core" / "sender_liveness.h"


def _refused(at_ms: int = 0) -> RefusedName:
    name = RefusedName()
    assert name.may_take(held=True, now_ms=at_ms) is False
    assert name.refused
    return name


def test_a_sender_that_was_never_refused_has_no_delay() -> None:
    name = RefusedName()

    assert name.may_take(held=False, now_ms=5) is True
    assert not name.refused


def test_a_refused_sender_takes_the_name_after_the_whole_free_time() -> None:
    name = _refused()

    start = 10_000  # the free time starts at the first free check, not at the refusal
    for now_ms in [*range(start, start + REFUSED_NAME_FREE_MS, 100), start + REFUSED_NAME_FREE_MS - 1]:
        assert name.may_take(held=False, now_ms=now_ms) is False

    assert name.may_take(held=False, now_ms=start + REFUSED_NAME_FREE_MS) is True
    assert name.may_take(held=False, now_ms=start + REFUSED_NAME_FREE_MS + 1) is True


def test_it_stays_refused_until_the_sender_says_that_it_started() -> None:
    """Unlike C++: the .tox Sender still has to read its source, and another sender can be first."""
    name = _refused()
    for now_ms in range(0, REFUSED_NAME_FREE_MS + 1, REFUSED_NAME_MAX_STEP_MS):
        free = name.may_take(held=False, now_ms=now_ms)
    assert free is True
    assert name.refused

    assert name.may_take(held=True, now_ms=REFUSED_NAME_FREE_MS + 16) is False
    assert name.may_take(held=False, now_ms=REFUSED_NAME_FREE_MS + 32) is False


def test_a_holder_that_closes_and_opens_again_starts_the_time_over() -> None:
    name = _refused()
    assert name.may_take(held=False, now_ms=100) is False
    assert name.may_take(held=False, now_ms=200) is False
    assert name.may_take(held=True, now_ms=216) is False

    for now_ms in range(1_200, 2_200, 200):
        assert name.may_take(held=False, now_ms=now_ms) is False
    assert name.may_take(held=False, now_ms=2_200) is True


def test_time_that_nobody_checked_counts_as_one_step() -> None:
    name = _refused()
    assert name.may_take(held=False, now_ms=100) is False
    assert name.may_take(held=False, now_ms=60_000) is False
    assert name.may_take(held=True, now_ms=60_016) is False  # it was a gap of a holder that still runs
    assert name.refused


def test_checks_that_are_always_slow_still_get_the_name() -> None:
    name = _refused()

    answers = [name.may_take(held=False, now_ms=5_000 * check) for check in range(1, 10)]

    assert answers.index(True) == REFUSED_NAME_FREE_MS / REFUSED_NAME_MAX_STEP_MS


def test_a_new_name_or_an_active_toggle_ends_the_refused_state() -> None:
    name = _refused()

    name.reset()

    assert not name.refused
    assert name.may_take(held=False, now_ms=1) is True


@pytest.mark.parametrize(
    ("cpp_name", "value"),
    [("kRefusedNameFreeMs", REFUSED_NAME_FREE_MS), ("kRefusedNameMaxStepMs", REFUSED_NAME_MAX_STEP_MS)],
)
def test_the_times_are_the_ones_of_the_cpp_out_top(cpp_name: str, value: int) -> None:
    if not _CPP_HEADER.is_file():
        pytest.skip(f"cpp_top C++ tree not present in this checkout: {_CPP_HEADER}")
    found = re.search(rf"constexpr\s+int64_t\s+{cpp_name}\s*=\s*(\d+)\s*;", _CPP_HEADER.read_text(encoding="utf-8"))

    assert found is not None, f"{cpp_name} not found in {_CPP_HEADER.name}"
    assert int(found.group(1)) == value
