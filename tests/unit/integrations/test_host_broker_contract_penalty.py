"""Penalty invariants for the vendored host broker contract copy."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.integrations import host_broker_contract as hbc


class _Clock:
    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def test_penalty_extends_idle_ledger(tmp_path: Path) -> None:
    state = tmp_path / "tps.state"
    applied = hbc.penalize_admission_state(state, 0.3, _Clock(1000.0))
    assert applied == pytest.approx(0.3)
    assert float(state.read_text()) == pytest.approx(1000.3)


def test_penalty_noop_when_queue_deeper(tmp_path: Path) -> None:
    state = tmp_path / "tps.state"
    state.write_text(repr(1001.0))
    before = state.read_bytes()
    assert hbc.penalize_admission_state(state, 0.3, _Clock(1000.0)) == 0.0
    assert state.read_bytes() == before


def test_penalty_partial_extension(tmp_path: Path) -> None:
    state = tmp_path / "tps.state"
    state.write_text(repr(1000.1))
    applied = hbc.penalize_admission_state(state, 0.3, _Clock(1000.0))
    assert applied == pytest.approx(0.2)
    assert float(state.read_text()) == pytest.approx(1000.3)


def test_penalty_zero_is_noop(tmp_path: Path) -> None:
    state = tmp_path / "tps.state"
    assert hbc.penalize_admission_state(state, 0.0, _Clock(1000.0)) == 0.0
    assert not state.exists()


@pytest.mark.parametrize("seconds", [-0.1, float("nan"), float("inf")])
def test_penalty_rejects_bad_seconds(tmp_path: Path, seconds: float) -> None:
    with pytest.raises(ValueError, match="penalty seconds must be finite and non-negative"):
        hbc.penalize_admission_state(tmp_path / "tps.state", seconds, _Clock(1000.0))


@pytest.mark.parametrize(
    ("seconds", "budget_seconds", "budget_window_seconds"),
    [(2.5, 3.0, 10.0), (0.3, 0.2, 10.0), (0.3, 10.0, 10.0), (0.0, 2.0, 10.0), (float("nan"), 2.0, 10.0)],
)
def test_policy_validation(seconds: float, budget_seconds: float, budget_window_seconds: float) -> None:
    with pytest.raises(ValueError, match=r"finite|must be in|must not exceed"):
        hbc.RejectPenalty(seconds, budget_seconds, budget_window_seconds)


def test_default_policy_constructs() -> None:
    policy = hbc.DEFAULT_REJECT_PENALTY
    assert policy.seconds == 0.3
    assert policy.budget_seconds == 2.0
    assert policy.budget_window_seconds == 10.0


def test_budget_caps_cumulative_push(tmp_path: Path) -> None:
    clock = _Clock(1000.0)
    pacer = hbc.HostPacer(
        tmp_path / "tps.state",
        18.0,
        clock=clock,
        sleep=lambda _s: None,
        reject_penalty=hbc.RejectPenalty(0.5, 1.0, 10.0),
    )
    applied: list[float] = []
    for _ in range(4):
        applied.append(pacer.penalize())
        clock.now += 0.6
    assert sum(applied) <= 1.0 + 1e-9
    assert applied[3] == 0.0


def test_budget_recovers_after_window(tmp_path: Path) -> None:
    clock = _Clock(1000.0)
    pacer = hbc.HostPacer(
        tmp_path / "tps.state",
        18.0,
        clock=clock,
        sleep=lambda _s: None,
        reject_penalty=hbc.RejectPenalty(0.5, 1.0, 10.0),
    )
    for _ in range(4):
        pacer.penalize()
        clock.now += 0.6
    assert pacer.penalize() == 0.0
    clock.now += 12.0
    assert pacer.penalize() > 0.0


def test_booking_honors_penalty(tmp_path: Path) -> None:
    sleeps: list[float] = []
    pacer = hbc.HostPacer(tmp_path / "tps.state", 18.0, clock=_Clock(1000.0), sleep=sleeps.append)
    applied = pacer.penalize()
    pacer.acquire()
    assert sleeps == [pytest.approx(applied)]


def test_async_and_sync_identical_bytes(tmp_path: Path) -> None:
    async_state = tmp_path / "async" / "tps.state"
    sync_state = tmp_path / "sync" / "tps.state"
    hbc.AsyncHostPacer(async_state, 18.0, clock=_Clock(1000.0)).penalize()
    hbc.HostPacer(sync_state, 18.0, clock=_Clock(1000.0)).penalize()
    assert async_state.read_bytes() == sync_state.read_bytes()


def test_state_format_float_parseable(tmp_path: Path) -> None:
    state = tmp_path / "tps.state"
    hbc.penalize_admission_state(state, 0.3, _Clock(1000.0))
    text = state.read_text()
    assert "\n" not in text
    assert float(text) == pytest.approx(1000.3)


def test_penalty_zero_applied_when_queue_already_deep(tmp_path: Path) -> None:
    clock = _Clock(1000.0)
    state = tmp_path / "tps.state"
    state.write_text(repr(1005.0))
    pacer = hbc.HostPacer(state, 18.0, clock=clock, sleep=lambda _s: None)
    assert pacer.penalize() == 0.0
    assert state.read_text() == repr(1005.0)


def test_async_budget_exhaustion_returns_zero(tmp_path: Path) -> None:
    clock = _Clock(1000.0)
    pacer = hbc.AsyncHostPacer(
        tmp_path / "tps.state",
        18.0,
        clock=clock,
        reject_penalty=hbc.RejectPenalty(0.5, 1.0, 10.0),
    )
    applied: list[float] = []
    for _ in range(4):
        applied.append(pacer.penalize())
        clock.now += 0.6
    assert sum(applied) <= 1.0 + 1e-9
    assert applied[3] == 0.0
