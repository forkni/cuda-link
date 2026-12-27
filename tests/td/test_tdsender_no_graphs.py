"""The policy that the .tox Sender gives its Exporter: no graphs, and no activation barrier check.

CUDALINK_TD_USE_GRAPHS was removed in 2.0.0: graphs on vs off measured +0.1 % at 1920x1080
on TD 2025.32820 (docs/BENCHMARKS.md, 2026-11-21). The variable must have no effect.

The Sender holds the activation barrier while it starts, so that other producers wait. Its own
Exporter must not wait for it.
"""

from __future__ import annotations

import contextlib
import dataclasses
import uuid
from collections.abc import Generator
from typing import Callable

import ActivationBarrier
import pytest
from fakes.sender_rig import SenderRig, sender_rigs
from TDConfig import TDSenderConfig


@pytest.fixture
def make_rig(monkeypatch: pytest.MonkeyPatch) -> Generator[Callable[..., SenderRig], None, None]:
    yield from sender_rigs(monkeypatch)


@pytest.mark.parametrize("env_value", [None, "0", "1"], ids=["unset", "off", "on"])
def test_sender_builds_and_launches_no_graph(
    monkeypatch: pytest.MonkeyPatch, make_rig: Callable[..., SenderRig], env_value: str | None
) -> None:
    if env_value is None:
        monkeypatch.delenv("CUDALINK_TD_USE_GRAPHS", raising=False)
    else:
        monkeypatch.setenv("CUDALINK_TD_USE_GRAPHS", env_value)
    rig = make_rig(config=dataclasses.replace(TDSenderConfig.from_env(), activation_barrier=False))
    graph_calls: list[str] = []
    for call in ("stream_begin_capture", "graph_instantiate", "graph_launch"):
        monkeypatch.setattr(rig.cuda, call, lambda *_, name=call, **__: graph_calls.append(name))

    rig.open()
    assert rig.cook() is True
    rig.source.show(width=128)
    assert rig.cook() is True

    assert rig.rings_made == 2, "The size change must open a second Exporter."
    assert graph_calls == []


def test_the_sender_publishes_while_it_holds_the_activation_barrier(
    monkeypatch: pytest.MonkeyPatch, make_rig: Callable[..., SenderRig]
) -> None:
    monkeypatch.setattr(ActivationBarrier, "SHM_NAME", f"test_barrier_{uuid.uuid4().hex[:8]}")
    with contextlib.closing(ActivationBarrier.open_or_create(create=True)) as barrier:
        rig = make_rig(config=TDSenderConfig(activation_barrier=True, barrier_settle_frames=3))
        rig.open()

        published_and_holders = [(rig.cook(), ActivationBarrier.read_state(barrier)[0]) for _ in range(4)]
        barrier.unlink()

    assert published_and_holders == [(True, 1), (True, 1), (True, 0), (True, 0)]
