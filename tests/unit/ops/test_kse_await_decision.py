"""kse-auction-open ExecCondition: run only with today's sealed decision, skip when nothing is left to wait for."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
from datetime import datetime, timedelta
from pathlib import Path
from types import ModuleType
from zoneinfo import ZoneInfo

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "deploy" / "kse-await-decision"
KST = ZoneInfo("Asia/Seoul")
START = datetime(2026, 12, 11, 8, 39, 30, tzinfo=KST)


def _load() -> ModuleType:
    loader = importlib.machinery.SourceFileLoader("kse_await_decision", str(SCRIPT))
    spec = importlib.util.spec_from_loader("kse_await_decision", loader)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


MOD = _load()


class _Clock:
    def __init__(self, start: datetime) -> None:
        self.at = start
        self.sleeps = 0

    def now(self) -> datetime:
        return self.at

    def sleep(self, seconds: float) -> None:
        self.sleeps += 1
        self.at += timedelta(seconds=seconds)


def _chain(path: Path, *sessions: str) -> Path:
    path.write_text("".join(json.dumps({"execution_session": day}) + "\n" for day in sessions), encoding="utf-8")
    return path


def _run(chain: Path, clock: _Clock, running: object) -> tuple[int, str]:
    return MOD.await_decision(chain, until=(8, 59), poll_s=15.0, now=clock.now, sleep=clock.sleep,
                              running=running)


def test_sealed_today_runs_at_once(tmp_path: Path) -> None:
    clock = _Clock(START)
    chain = _chain(tmp_path / "chain.jsonl", "2026-12-10", "2026-12-11")
    assert _run(chain, clock, lambda: True) == (MOD.RUN, "decision_sealed")
    assert clock.sleeps == 0


def test_yesterday_only_and_seal_idle_skips(tmp_path: Path) -> None:
    clock = _Clock(START)
    chain = _chain(tmp_path / "chain.jsonl", "2026-12-10")
    assert _run(chain, clock, lambda: False) == (MOD.SKIP, "no_decision_seal_idle")
    assert clock.sleeps == 1


def test_waits_while_seal_runs_then_runs(tmp_path: Path) -> None:
    clock = _Clock(START)
    chain = _chain(tmp_path / "chain.jsonl", "2026-12-10")
    polls = {"n": 0}

    def running() -> bool:
        polls["n"] += 1
        if polls["n"] == 4:
            _chain(chain, "2026-12-10", "2026-12-11")
        return True

    assert _run(chain, clock, running) == (MOD.RUN, "decision_sealed")


def test_seal_finishing_between_reads_still_runs(tmp_path: Path) -> None:
    clock = _Clock(START)
    chain = _chain(tmp_path / "chain.jsonl", "2026-12-10")
    states = iter([True, False])

    def running() -> bool:
        state = next(states, False)
        if not state:
            _chain(chain, "2026-12-10", "2026-12-11")
        return state

    assert _run(chain, clock, running) == (MOD.RUN, "decision_sealed")


def test_until_passed_skips(tmp_path: Path) -> None:
    clock = _Clock(START.replace(hour=8, minute=59, second=0))
    assert _run(tmp_path / "missing.jsonl", clock, lambda: True) == (MOD.SKIP, "wait_until_passed")


def test_missing_and_empty_chain_are_not_sealed(tmp_path: Path) -> None:
    assert MOD.decision_sealed(tmp_path / "absent.jsonl", START.date()) is False
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    assert MOD.decision_sealed(empty, START.date()) is False


def test_internal_error_fails_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                   capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "chain.jsonl"
    bad.write_text("{not json\n", encoding="utf-8")
    assert MOD.main(["--chain", str(bad), "--until", "23:59"]) == MOD.RUN
    assert "status=ERROR" in capsys.readouterr().err


def test_main_reports_skip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(MOD, "seal_running", lambda: False)
    monkeypatch.setattr(MOD.time, "sleep", lambda _s: None)
    assert MOD.main(["--chain", str(tmp_path / "none.jsonl"), "--until", "23:59"]) == MOD.SKIP
    assert "status=SKIP" in capsys.readouterr().err


def test_bad_until_is_rejected() -> None:
    with pytest.raises(SystemExit):
        MOD.main(["--chain", "x", "--until", "25:00"])
