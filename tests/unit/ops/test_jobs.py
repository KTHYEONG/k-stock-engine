"""Operations job entrypoint invariants."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import json
import os
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

import src.ops.jobs as jobs
from src.config.errors import ConfigError
from src.core.pit import PITDataError
from src.integrations.host_broker_contract import HostBrokerDirNotSharedError
from src.ops.guards import GuardRefused
from src.ops.jobs import (
    DBSEC_COLLECT_STEPS,
    EVENING_COLLECT_STEPS,
    KRX_COLLECT_STEPS,
    MORNING_RELAY_JOBS,
    audit,
    backup,
    backup_gc,
    collect_eve,
    main,
    morning,
    morning_late,
    weekly_report,
)
from src.ops.run_outcome import load_run_outcomes

KRX_TZ = ZoneInfo("Asia/Seoul")
DAY = date(2026, 10, 8)


_REAL_COLLECT_KIS_MASTER = jobs._collect_kis_master


@pytest.fixture(autouse=True)
def _no_live_kis_master(monkeypatch: pytest.MonkeyPatch) -> None:
    """Seal phases never reach the public KIS master URL from unit tests."""
    monkeypatch.setattr(jobs, "_collect_kis_master", lambda root, *, now: {"status": "complete", "done": 0})


def _morning_now() -> datetime:
    return datetime(2026, 10, 8, 7, 30, tzinfo=KRX_TZ)


class _Clock:
    def __init__(self, start: datetime) -> None:
        self.current = start
        self.sleeps: list[float] = []

    def now(self) -> datetime:
        return self.current

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.current += timedelta(seconds=seconds)


def _trading(monkeypatch: pytest.MonkeyPatch, value: bool) -> None:
    monkeypatch.setattr(jobs, "trading_day", lambda day: value)


def _healthy_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jobs, "require_headroom", lambda **kwargs: None)


@pytest.fixture(autouse=True)
def _research_context_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    """Seal runs resolve the research cube once; unit tests never reach real datasets."""
    import src.research.cli as research_cli

    monkeypatch.setattr(research_cli, "_decide_context", lambda args, tail: SimpleNamespace(stub=True))


_REAL_ISOLATED_KRX_POLL = jobs._isolated_krx_poll


@pytest.fixture(autouse=True)
def _krx_child_boundary_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    def poll(root, session, decision_time, _deadline, *, timeout, failures):
        assert timeout > 0
        return jobs._poll_krx_once(root, session, decision_time, failures=failures)

    monkeypatch.setattr(jobs, "_isolated_krx_poll", poll)


def test_holiday_is_clean_skip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _trading(monkeypatch, False)
    calls: list[str] = []
    monkeypatch.setattr(jobs, "_run_refresh", lambda *a, **k: calls.append("refresh"))
    monkeypatch.setattr(jobs, "_wait_for_krx", lambda *a, **k: calls.append("wait") or jobs.KrxWait(True, 1, 0, None, False))
    assert collect_eve(tmp_path, today=DAY, now=_morning_now()) == 0
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 0
    assert calls == []
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {
        "collect_eve": "SKIPPED",
        "morning": "SKIPPED",
    }


def test_low_memory_refuses_to_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _trading(monkeypatch, True)

    def _refuse(**kwargs: object) -> None:
        raise GuardRefused("insufficient headroom: MemAvailable 100 MB (need 3500)")

    monkeypatch.setattr(jobs, "require_headroom", _refuse)
    assert collect_eve(tmp_path, today=DAY, now=_morning_now()) == 1
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 1
    assert backup(tmp_path, now=_morning_now()) == 1
    outcomes = load_run_outcomes(tmp_path / "ops" / "events", DAY)
    assert outcomes == {"collect_eve": "DEGRADED", "morning": "DEGRADED", "backup": "DEGRADED"}
    line = (tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text(encoding="utf-8")
    assert "100 MB" in line


def test_collect_eve_outcomes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    assert {"kis_investor_flow", "ls_investor_flow", "dart_facts"} <= EVENING_COLLECT_STEPS
    monkeypatch.setattr(
        jobs, "_run_refresh",
        lambda root, **kwargs: SimpleNamespace(blocking_job=None, planned=["a"], built=["a"]),
    )
    assert collect_eve(tmp_path, today=DAY, now=_morning_now()) == 0
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"collect_eve": "OK"}

    def _blocked(root: Path, **kwargs: object) -> SimpleNamespace:
        assert kwargs["collect_steps"] == EVENING_COLLECT_STEPS
        return SimpleNamespace(blocking_job="kis_investor_flow", planned=[], built=[])

    monkeypatch.setattr(jobs, "_run_refresh", _blocked)
    assert collect_eve(tmp_path, today=date(2026, 10, 12), now=_morning_now()) == 1

    def _boom(root: Path, **kwargs: object) -> SimpleNamespace:
        raise PITDataError("catalog unreadable")

    monkeypatch.setattr(jobs, "_run_refresh", _boom)
    assert collect_eve(tmp_path, today=date(2026, 10, 13), now=_morning_now()) == 1


def _refresh_recorder(
    monkeypatch: pytest.MonkeyPatch, *, fail_catchup: BaseException | None = None
) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []

    def _run(root: Path, **kwargs: object) -> SimpleNamespace:
        calls.append(kwargs)
        if fail_catchup is not None and kwargs["collect"] is False:
            raise fail_catchup
        return SimpleNamespace(blocking_job=None, planned=["a"], built=["a"], degraded_jobs=())

    monkeypatch.setattr(jobs, "_run_refresh", _run)
    return calls


def _capture_records(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []

    def _record(root: Path, job: str, outcome: str, run_date: date, moment: datetime, reason: str = "",
                metrics: dict[str, object] | None = None) -> None:
        records.append({"job": job, "outcome": outcome, "reason": reason, "metrics": dict(metrics or {})})

    monkeypatch.setattr(jobs, "_record", _record)
    return records


def _lagging_silver(monkeypatch: pytest.MonkeyPatch, *, bronze: bool, last: date) -> None:
    import src.data.dataset_registry as registry_module
    import src.data.datasets as datasets_module
    import src.data.runtime as runtime_module

    runtime = SimpleNamespace(workspace=SimpleNamespace(state_root=Path("state"), silver_root=Path("silver")))
    monkeypatch.setattr(runtime_module, "resolve_data_runtime", lambda data_root: runtime)

    class _Registry:
        def __init__(self, root: Path) -> None:
            self.root = root

        def require(self, kind: str) -> str:
            return f"{kind}-id"

    monkeypatch.setattr(registry_module, "DatasetRegistry", _Registry)
    monkeypatch.setattr(
        datasets_module, "universe_sessions",
        lambda silver_root, universe_id: (universe_id, (last,)),
    )
    monkeypatch.setattr(jobs, "_data_session_present", lambda root, session: bronze)


def _lag_stubs(
    monkeypatch: pytest.MonkeyPatch, *, lag: bool = True, bronze: bool = True,
    poll: bool | BaseException = True,
) -> list[date]:
    polls: list[date] = []
    monkeypatch.setattr(
        jobs, "_silver_lag_session", lambda root, today: jobs._previous_session(today) if lag else None
    )
    monkeypatch.setattr(jobs, "_data_session_present", lambda root, session: bronze)

    def _poll(root: Path, session: date, decision_time: datetime, **_kwargs: object) -> bool:
        polls.append(session)
        if isinstance(poll, BaseException):
            raise poll
        return poll

    monkeypatch.setattr(jobs, "_poll_krx_once", _poll)
    return polls


def test_catchup_runs_once_before_collection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.data.pipeline_graph import SCOPE_GRAPH

    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    polls = _lag_stubs(monkeypatch, bronze=True)
    calls = _refresh_recorder(monkeypatch)
    records = _capture_records(monkeypatch)
    assert collect_eve(tmp_path, today=DAY, now=_morning_now()) == 0
    assert polls == []
    assert [call["collect"] for call in calls] == [False, True]
    catchup, collection = calls
    assert catchup["collect_steps"] == frozenset()
    assert collection["collect_steps"] == EVENING_COLLECT_STEPS
    deferred = catchup["deferred_build_kinds"]
    assert {node.kind for node in SCOPE_GRAPH} - deferred == {"ordinary_universe", "daily_market"}
    assert {"hedge_series", "trend_series", "cash_series", "market_panel", "market_actions"} <= deferred
    assert records[-1]["outcome"] == "OK"
    assert records[-1]["metrics"]["catchup_build"] == "OK"
    assert "krx_collect" not in records[-1]["metrics"]
    assert records[-1]["metrics"]["lag_session"] == jobs._previous_session(DAY).isoformat()


def test_catchup_skipped_on_normal_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    polls = _lag_stubs(monkeypatch, lag=False, bronze=False)
    calls = _refresh_recorder(monkeypatch)
    records = _capture_records(monkeypatch)
    assert collect_eve(tmp_path, today=DAY, now=_morning_now()) == 0
    assert polls == []
    assert [call["collect"] for call in calls] == [True]
    assert records[-1]["outcome"] == "OK"
    assert not any(key.startswith(("catchup", "krx_collect")) or key == "lag_session" for key in records[-1]["metrics"])


def test_lag_session_detected_without_bronze(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _lagging_silver(monkeypatch, bronze=False, last=date(2026, 10, 1))
    assert jobs._silver_lag_session(tmp_path, DAY) == jobs._previous_session(DAY)


def test_lag_session_none_when_current_or_unreadable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.data.datasets as datasets_module

    _lagging_silver(monkeypatch, bronze=True, last=jobs._previous_session(DAY))
    assert jobs._silver_lag_session(tmp_path, DAY) is None
    _lagging_silver(monkeypatch, bronze=True, last=date(2026, 10, 1))
    assert jobs._silver_lag_session(tmp_path, DAY) == jobs._previous_session(DAY)

    for error in (OSError("universe catalog unreadable"), PITDataError("bad universe")):
        def _unreadable(silver_root: Path, universe_id: str, _error: BaseException = error) -> None:
            raise _error

        monkeypatch.setattr(datasets_module, "universe_sessions", _unreadable)
        assert jobs._silver_lag_session(tmp_path, DAY) is None


def test_catchup_collects_missing_krx_then_builds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    polls = _lag_stubs(monkeypatch, bronze=False, poll=True)
    calls = _refresh_recorder(monkeypatch)
    records = _capture_records(monkeypatch)
    assert collect_eve(tmp_path, today=DAY, now=_morning_now()) == 0
    assert polls == [jobs._previous_session(DAY)]
    assert [call["collect"] for call in calls] == [False, True]
    assert records[-1]["outcome"] == "OK"
    assert records[-1]["metrics"]["krx_collect"] == "OK"
    assert records[-1]["metrics"]["catchup_build"] == "OK"
    assert records[-1]["metrics"]["lag_session"] == jobs._previous_session(DAY).isoformat()


def test_catchup_krx_absent_degrades_but_collects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    _lag_stubs(monkeypatch, bronze=False, poll=False)
    calls = _refresh_recorder(monkeypatch)
    records = _capture_records(monkeypatch)
    assert collect_eve(tmp_path, today=DAY, now=_morning_now()) == 1
    assert [call["collect"] for call in calls] == [True]
    assert records[-1]["outcome"] == "DEGRADED"
    assert records[-1]["reason"] == "catchup_unresolved:ABSENT"
    assert records[-1]["metrics"]["krx_collect"] == "ABSENT"


def test_catchup_krx_poll_raises_degrades_but_collects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    _lag_stubs(monkeypatch, bronze=False, poll=RuntimeError("provider down"))
    calls = _refresh_recorder(monkeypatch)
    records = _capture_records(monkeypatch)
    assert collect_eve(tmp_path, today=DAY, now=_morning_now()) == 1
    assert [call["collect"] for call in calls] == [True]
    assert records[-1]["outcome"] == "DEGRADED"
    assert records[-1]["reason"] == "catchup_unresolved:RuntimeError"
    assert records[-1]["metrics"]["krx_collect_error"] == "RuntimeError"


def test_catchup_build_failure_degrades(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    _lag_stubs(monkeypatch, bronze=True)
    calls = _refresh_recorder(monkeypatch, fail_catchup=PITDataError("kind mismatch"))
    records = _capture_records(monkeypatch)
    assert collect_eve(tmp_path, today=DAY, now=_morning_now()) == 1
    assert [call["collect"] for call in calls] == [False, True]
    assert records[-1]["outcome"] == "DEGRADED"
    assert records[-1]["reason"] == "catchup_unresolved:PITDataError"
    assert records[-1]["metrics"]["catchup_build_error"] == "PITDataError"


def test_blocked_takes_precedence_over_catchup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    _lag_stubs(monkeypatch, bronze=False, poll=False)

    def _run(root: Path, **kwargs: object) -> SimpleNamespace:
        blocking = "ls_investor_flow" if kwargs["collect"] else None
        return SimpleNamespace(blocking_job=blocking, planned=[], built=[], degraded_jobs=())

    monkeypatch.setattr(jobs, "_run_refresh", _run)
    records = _capture_records(monkeypatch)
    assert collect_eve(tmp_path, today=DAY, now=_morning_now()) == 1
    assert records[-1]["outcome"] == "DEGRADED"
    assert records[-1]["reason"].startswith("blocked on ")


def test_cascade_regression_2026_12_03(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    today = date(2026, 12, 3)
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    _lagging_silver(monkeypatch, bronze=False, last=date(2026, 12, 1))
    present = {"krx_0202": False}
    monkeypatch.setattr(jobs, "_data_session_present", lambda root, session: present["krx_0202"])
    order: list[str] = []

    def _poll(root: Path, session: date, decision_time: datetime, **_kwargs: object) -> bool:
        order.append("poll")
        present["krx_0202"] = True
        return True

    def _run(root: Path, **kwargs: object) -> SimpleNamespace:
        order.append("catchup" if kwargs["collect"] is False else "collect")
        return SimpleNamespace(blocking_job=None, planned=["a"], built=["a"], degraded_jobs=())

    import src.data.pipeline_graph as pipeline_graph

    monkeypatch.setattr(jobs, "_poll_krx_once", _poll)
    monkeypatch.setattr(jobs, "_run_refresh", _run)
    monkeypatch.setattr(pipeline_graph, "build_refresh_context", lambda runtime, **kwargs: None)
    monkeypatch.setattr(pipeline_graph, "warm_daily_flag_cache", lambda ctx: (0, ()))
    records = _capture_records(monkeypatch)
    assert collect_eve(tmp_path, today=today, now=datetime(2026, 12, 3, 18, 30, tzinfo=KRX_TZ)) == 0
    assert order == ["poll", "catchup", "collect"]
    assert records[-1]["outcome"] == "OK", records[-1]
    assert records[-1]["metrics"]["lag_session"] == "2026-12-02"


def _morning_stubs(
    monkeypatch: pytest.MonkeyPatch, calls: list[str], sealed_at: datetime
) -> None:
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    monkeypatch.setattr(jobs, "_previous_session", lambda day: date(2026, 10, 7))
    monkeypatch.setattr(jobs, "_build_all", lambda root, **kwargs: calls.append("build"))
    monkeypatch.setattr(
        jobs, "_decide_phase", lambda root, **kwargs: calls.append("decide") or ["2026-10-07"]
    )
    monkeypatch.setattr(jobs, "_shadow_phase", lambda root, **kwargs: calls.append("shadow"))
    monkeypatch.setattr(jobs, "_sealed_at_for", lambda decisions, execution: sealed_at)


def test_morning_waits_for_krx_then_seals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert {"krx_daily_market", "krx_cash_series"} <= KRX_COLLECT_STEPS
    calls: list[str] = []
    _morning_stubs(monkeypatch, calls, datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))
    polls = iter([False, False, True])
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: (calls.append("poll"), next(polls))[1])
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 0
    assert calls == ["poll", "poll", "poll", "build", "decide", "shadow"]
    assert clock.sleeps == [60.0, 60.0]
    outcomes = load_run_outcomes(tmp_path / "ops" / "events", DAY)
    assert outcomes == {"morning": "OK"}


def test_morning_refuses_without_strategy_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    _morning_stubs(monkeypatch, calls, datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))
    monkeypatch.delenv("KSE_STRATEGY_STORE")
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 1
    assert calls == []
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"morning": "DEGRADED"}


def test_morning_late_refuses_without_strategy_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _trading(monkeypatch, True)
    monkeypatch.delenv("KSE_STRATEGY_STORE")
    assert morning_late(tmp_path, today=DAY, now=_morning_now) == 1
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"morning_late": "DEGRADED"}


def test_krx_never_arrives(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    _morning_stubs(monkeypatch, calls, datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: calls.append("poll") or False)
    clock = _Clock(datetime(2026, 10, 8, 8, 38, tzinfo=KRX_TZ))
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == jobs.DEFERRED_EXIT
    assert "decide" not in calls
    assert "shadow" not in calls
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"morning": "NO_DECISION"}
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text())
    assert event["reason"] == "krx_absent_at_deadline"
    assert event["metrics"]["polls"] >= 1
    assert event["metrics"]["poll_errors"] == 0
    assert event["metrics"]["last_poll_error"] is None


def test_late_seal_is_degraded_not_hidden(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    _morning_stubs(monkeypatch, calls, datetime(2026, 10, 8, 9, 4, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 1
    assert "decide" in calls
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"morning": "DEGRADED"}


def test_morning_failure_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    _morning_stubs(monkeypatch, calls, datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)

    def _pit(root: Path, **kwargs: object) -> None:
        raise PITDataError("cash return is missing")

    monkeypatch.setattr(jobs, "_build_all", _pit)
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 1
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"morning": "NO_DECISION"}

    def _boom(root: Path, **kwargs: object) -> None:
        raise RuntimeError("scorer missing")

    monkeypatch.setattr(jobs, "_build_all", lambda root, **kwargs: None)
    monkeypatch.setattr(jobs, "_decide_phase", _boom)
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=date(2026, 10, 12), now=clock.now, sleep=clock.sleep) == 1

    def _no_prev(day: date) -> date:
        raise PITDataError("no session before")

    monkeypatch.setattr(jobs, "_previous_session", _no_prev)
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=date(2026, 10, 13), now=clock.now, sleep=clock.sleep) == 1


def test_poll_and_build_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.data.pipeline_graph as graph

    seen: dict[str, object] = {}

    def _refresh(root: Path, **kwargs: object) -> SimpleNamespace:
        seen.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(jobs, "_run_refresh", _refresh)
    monkeypatch.setattr(graph, "run_collection_jobs", lambda *a, **k: seen.update(k))
    monkeypatch.setattr(graph, "_default_collection_steps", lambda: (("krx_daily_market", lambda: None),))
    monkeypatch.setattr(jobs, "_data_session_present", lambda root, session: session == DAY)
    assert jobs._poll_krx_once(tmp_path, DAY, _morning_now()) is True
    assert seen["steps"][0][0] == "krx_daily_market"
    assert jobs._poll_krx_once(tmp_path, date(2026, 10, 7), _morning_now()) is False
    jobs._build_all(tmp_path, decision_time=_morning_now())
    assert seen["collect"] is False
    assert seen["collect_steps"] is None


def test_wait_for_krx_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _Clock(_morning_now())
    deadline = datetime(2026, 10, 8, 8, 55, tzinfo=KRX_TZ)
    answers = iter([False, True])
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: next(answers))
    assert jobs._wait_for_krx(tmp_path, DAY, now=clock.now, sleep=clock.sleep, deadline=deadline).present is True
    assert clock.sleeps == [60.0]
    clock = _Clock(deadline + timedelta(seconds=1))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: False)
    assert jobs._wait_for_krx(tmp_path, DAY, now=clock.now, sleep=clock.sleep, deadline=deadline).present is False


def test_backup_failure_removes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _healthy_guard(monkeypatch)
    pruned: list[str] = []
    monkeypatch.setattr(jobs, "_prune_bronze", lambda *a, **k: pruned.append("prune") or {})

    def _fail(**kwargs: object) -> dict[str, object]:
        raise PITDataError("lake backup push failed rc=1")

    monkeypatch.setattr(jobs, "_push_backup_sources", _fail)
    assert backup(tmp_path, now=_morning_now()) == 1
    assert pruned == []
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"backup": "DEGRADED"}

    monkeypatch.setattr(jobs, "_push_backup_sources", lambda **kwargs: {"bronze": {}})

    def _prune_fail(root: Path, **kwargs: object) -> dict[str, object]:
        raise PITDataError("pack failed")

    monkeypatch.setattr(jobs, "_prune_bronze", _prune_fail)
    assert backup(tmp_path, now=datetime(2026, 10, 8, 2, 30, tzinfo=KRX_TZ)) == 1

    monkeypatch.setattr(jobs, "_prune_bronze", lambda *a, **k: {"removed": 3})
    assert backup(tmp_path, now=datetime(2026, 10, 8, 2, 30, tzinfo=KRX_TZ)) == 0


def test_backup_failure_records_redacted_detail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _healthy_guard(monkeypatch)
    monkeypatch.setenv("DRIVE_API_TOKEN", "s3cr3t-token-value")

    def _fail(**kwargs: object) -> dict[str, object]:
        raise PITDataError("lake backup push failed rc=1: auth s3cr3t-token-value rejected" + "x" * 500)

    monkeypatch.setattr(jobs, "_push_backup_sources", _fail)
    assert backup(tmp_path, now=_morning_now()) == 1
    records = [
        json.loads(line)
        for path in (tmp_path / "ops" / "events").rglob("*.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    detail = next(item for item in records if item["job"] == "backup")["metrics"]["detail"]
    assert "rc=1" in detail
    assert "s3cr3t-token-value" not in detail
    assert len(detail) <= 300


def test_pruning_is_gated_by_offsite_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.data.runtime import resolve_data_runtime

    bronze = resolve_data_runtime(data_root=tmp_path).workspace.bronze_root
    (bronze / "catalog").mkdir(parents=True, exist_ok=True)
    kind = bronze / "daily_market"
    kind.mkdir(parents=True, exist_ok=True)
    confirmed = kind / "confirmed.bin"
    unconfirmed = kind / "unconfirmed.bin"
    confirmed.write_bytes(b"a" * 64)
    unconfirmed.write_bytes(b"b" * 64)
    old = (_morning_now() - timedelta(days=20)).timestamp()
    os.utime(confirmed, (old, old))
    os.utime(unconfirmed, (old, old))
    report = jobs._prune_bronze(tmp_path, now=_morning_now(), confirmed={"daily_market/confirmed.bin"})
    assert report["removed"] == 1
    assert not confirmed.exists()
    assert unconfirmed.exists()

    flaky = kind / "flaky.bin"
    flaky.write_bytes(b"c" * 64)
    os.utime(flaky, (old, old))
    real_older = jobs._is_older_than

    def _flaky_older(path: Path, cutoff_ts: float) -> bool:
        if path.name == "flaky.bin":
            raise OSError("gone")
        return real_older(path, cutoff_ts)

    monkeypatch.setattr(jobs, "_is_older_than", _flaky_older)
    report = jobs._prune_bronze(
        tmp_path, now=_morning_now(), confirmed={"daily_market/confirmed.bin", "daily_market/flaky.bin"}
    )
    assert flaky.exists()


def test_push_backup_sources_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    status = tmp_path / "status.json"

    def _ok(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        assert "--no-lock" in command
        assert "--status" in command
        pushed = [command[i + 1] for i, arg in enumerate(command) if arg == "--source"]
        assert pushed == list(jobs.daily_push_sources(jobs._backup_config_path()))
        assert str(jobs._tool_path()) in command[1]
        payload = json.dumps({"bronze": {"scanned": 1}})
        return subprocess.CompletedProcess(command, 0, stdout=payload + "\n", stderr="")

    monkeypatch.setattr(jobs.subprocess, "run", _ok)
    assert jobs._push_backup_sources(status_path=status, no_lock=True) == {"bronze": {"scanned": 1}}

    def _timeout(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(command, 1.0)

    monkeypatch.setattr(jobs.subprocess, "run", _timeout)
    with pytest.raises(PITDataError, match="timed out"):
        jobs._push_backup_sources(status_path=status, no_lock=False)

    def _rc1(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="boom")

    monkeypatch.setattr(jobs.subprocess, "run", _rc1)
    with pytest.raises(PITDataError, match="rc=1"):
        jobs._push_backup_sources(status_path=status, no_lock=True)

    def _bad(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(command, 0, stdout="not json\n", stderr="")

    monkeypatch.setattr(jobs.subprocess, "run", _bad)
    with pytest.raises(PITDataError, match="no report"):
        jobs._push_backup_sources(status_path=status, no_lock=True)


def _gc_report(name: str = "bronze", **fields: object) -> str:
    row: dict[str, object] = {"applied": True, "delete": 2, "delete_mib": 1.5, "orphans": 1, "keep": 4,
                              "retained": [[1, None, 3], [2, None, 5]]}
    row.update(fields)
    return json.dumps({name: row}) + "\n"


def test_backup_gc_runs_apply_with_host_lock_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[list[str], dict[str, object]]] = []

    def _gc(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, stdout=_gc_report(), stderr="")

    monkeypatch.setattr(jobs.subprocess, "run", _gc)
    assert backup_gc(tmp_path, now=_morning_now()) == 0
    command, kwargs = seen[0]
    assert command[2:10] == ["gc", "--apply", "--lock-file", "/run/quant-gdrive.lock",
                            "--keep-daily", "14", "--keep-monthly", "120"]
    assert "--no-lock" not in command
    assert [command[i + 1] for i, arg in enumerate(command) if arg == "--source"] == list(
        jobs.daily_push_sources(jobs._backup_config_path()))
    assert "stderr" not in kwargs
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"backup-gc": "OK"}


def test_backup_gc_records_per_source_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    records = _capture_records(monkeypatch)
    payload = json.dumps({
        "bronze": {"applied": True, "delete": 2, "delete_mib": 1.5, "orphans": 1, "keep": 4,
                   "retained": [[1, None, 3], [2, None, 5]]},
        "state": {"applied": True, "delete": 0, "delete_mib": 0.0, "orphans": 0, "keep": 9, "retained": []},
    }) + "\n"
    monkeypatch.setattr(jobs.subprocess, "run",
                        lambda command, **kwargs: subprocess.CompletedProcess(command, 0, stdout=payload, stderr=""))
    assert backup_gc(tmp_path, now=_morning_now()) == 0
    record = next(item for item in records if item["job"] == "backup-gc")
    assert record["outcome"] == "OK"
    sources = record["metrics"]["sources"]
    assert sources["bronze"] == {"delete": 2, "delete_mib": 1.5, "orphans": 1, "keep": 4, "retained": 2,
                                 "applied": True, "error": None}
    assert sources["state"]["keep"] == 9
    assert sources["state"]["retained"] == 0


def test_backup_gc_lock_timeout_is_degraded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reasons: list[str] = []

    def _record(root: Path, job: str, outcome: str, run_date: date, moment: datetime, reason: str = "",
                metrics: dict[str, object] | None = None) -> None:
        reasons.append(f"{job}:{outcome}:{reason}")

    monkeypatch.setattr(jobs, "_record", _record)
    timeout_payload = json.dumps({"error": "lock timeout", "lock": "/run/quant-gdrive.lock"}) + "\n"
    monkeypatch.setattr(jobs.subprocess, "run",
                        lambda command, **kwargs: subprocess.CompletedProcess(command, 75, stdout=timeout_payload))
    assert backup_gc(tmp_path, now=_morning_now()) == jobs.DEFERRED_EXIT
    assert reasons == ["backup-gc:DEGRADED:lock_timeout"]


def test_backup_gc_source_error_is_degraded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reasons: list[str] = []

    def _record(root: Path, job: str, outcome: str, run_date: date, moment: datetime, reason: str = "",
                metrics: dict[str, object] | None = None) -> None:
        reasons.append(f"{job}:{outcome}:{reason}")

    monkeypatch.setattr(jobs, "_record", _record)
    monkeypatch.setattr(jobs.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(
        command, 1, stdout=json.dumps({"bronze": {"error": "BackupError"}}) + "\n"))
    assert backup_gc(tmp_path, now=_morning_now()) == 1
    assert reasons == ["backup-gc:DEGRADED:source_error"]


def test_backup_gc_tool_failures_are_degraded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    records = _capture_records(monkeypatch)

    def _timeout(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(command, 1)

    monkeypatch.setattr(jobs.subprocess, "run", _timeout)
    assert backup_gc(tmp_path, now=_morning_now()) == 1
    assert records[-1]["job"] == "backup-gc"
    assert records[-1]["outcome"] == "DEGRADED"

    monkeypatch.setattr(jobs.subprocess, "run", lambda command, **kwargs: subprocess.CompletedProcess(
        command, 1, stdout="not json\n", stderr=""))
    assert backup_gc(tmp_path, now=_morning_now()) == 1
    assert records[-1]["outcome"] == "DEGRADED"


def test_main_dispatches_backup_gc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    monkeypatch.setattr(jobs, "backup_gc", lambda root, **kwargs: seen.append("backup-gc") or 0)
    assert main(["--data-root", str(tmp_path), "backup-gc"]) == 0
    assert seen == ["backup-gc"]


def test_backup_push_streams_stderr_and_captures_only_the_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def _run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen.update(kwargs)
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps({"bronze": {"scanned": 2}}) + "\n", stderr=None)

    monkeypatch.setattr(jobs.subprocess, "run", _run)
    assert jobs._push_backup_sources(status_path=tmp_path / "status.json", no_lock=True) == {"bronze": {"scanned": 2}}
    assert "capture_output" not in seen
    assert "stderr" not in seen
    assert seen["stdout"] == subprocess.PIPE
    assert seen["timeout"] == jobs._BACKUP_PUSH_TIMEOUT_S


def test_backup_push_timeout_is_below_unit_timeout_and_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert jobs._BACKUP_PUSH_TIMEOUT_S < 3 * 3600

    def _timeout(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(command, float(kwargs["timeout"]))  # type: ignore[arg-type]

    monkeypatch.setattr(jobs.subprocess, "run", _timeout)
    with pytest.raises(PITDataError, match="lake backup push timed out"):
        jobs._push_backup_sources(status_path=tmp_path / "status.json", no_lock=True)


def test_daily_push_covers_every_required_source() -> None:
    import tomllib

    config = tomllib.loads(jobs._backup_config_path().read_text(encoding="utf-8"))
    rows = {str(row["name"]): row for row in config["source"]}
    daily = set(jobs.daily_push_sources(jobs._backup_config_path()))
    assert {"bronze", "bronze_catalog", "state", "ops", "silver", "gold"} <= daily
    required = {name for name, row in rows.items() if not row.get("optional", False)}
    assert required <= daily, f"required sources missing from the daily push: {sorted(required - daily)}"


def test_daily_push_sources_order_and_empty(tmp_path: Path) -> None:
    config = tmp_path / "lake_backup.toml"
    config.write_text(
        'remote = "x:y"\n[[source]]\nname = "b"\ndaily = true\nroot = "data/b"\n'
        '[[source]]\nname = "skip"\nroot = "data/s"\n'
        '[[source]]\nname = "a"\ndaily = true\nroot = "data/a"\n',
        encoding="utf-8",
    )
    assert jobs.daily_push_sources(config) == ("b", "a")
    config.write_text('remote = "x:y"\n[[source]]\nname = "b"\nroot = "data/b"\n', encoding="utf-8")
    with pytest.raises(PITDataError, match="no daily source"):
        jobs.daily_push_sources(config)


def test_confirmed_paths_and_session_presence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.data import lake_backup as lake

    entries = [SimpleNamespace(path="a.bin"), SimpleNamespace(path="b.bin")]
    monkeypatch.setattr(lake, "RcloneStore", lambda remote, rclone_bin: SimpleNamespace(remote=remote))
    monkeypatch.setattr(lake, "_load_index", lambda store, work: entries)
    (tmp_path / "c.toml").write_text('remote = "gdrive:x"\n', encoding="utf-8")
    paths = jobs._confirmed_bronze_paths(config_path=tmp_path / "c.toml", work_root=tmp_path)
    assert paths == {"a.bin", "b.bin"}

    assert jobs._data_session_present(tmp_path, DAY) is False

    from src.data.receipt_catalog import EvidenceStatus

    class _Catalog:
        def __init__(self, root: Path) -> None:
            self._root = root

        def latest(self, *, source: str, natural_keys: set[str]) -> dict[str, SimpleNamespace]:
            assert source == "krx_daily_market"
            return {DAY.isoformat(): SimpleNamespace(status=EvidenceStatus.SUCCESS)}

    monkeypatch.setattr("src.data.receipt_catalog.ReceiptCatalog", _Catalog)
    assert jobs._data_session_present(tmp_path, DAY) is True

    def _fail(**kwargs: object) -> object:
        raise PITDataError("catalog locked")

    monkeypatch.setattr("src.data.runtime.resolve_data_runtime", _fail)
    assert jobs._data_session_present(tmp_path, DAY) is False


def test_run_refresh_and_research_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.data.pipeline_graph as graph
    import src.research.cli as research_cli
    import src.research.pipeline as pipeline

    seen: dict[str, object] = {}
    real_ctx = graph.build_refresh_context

    def _ctx(runtime: object, **kwargs: object) -> object:
        seen["runtime"] = runtime
        return real_ctx(runtime, **kwargs)

    def _scope(ctx: object, **kwargs: object) -> object:
        seen["scope"] = kwargs
        seen["ctx"] = ctx
        return SimpleNamespace(status="ok")

    monkeypatch.setattr(graph, "build_refresh_context", _ctx)
    monkeypatch.setattr(graph, "refresh_scope", _scope)
    jobs._run_refresh(tmp_path, decision_time=_morning_now(), collect=True, collect_steps=frozenset({"a"}))
    assert seen["scope"]["collect_steps"] == frozenset({"a"})
    jobs._run_refresh(tmp_path, decision_time=_morning_now(), collect=True, collect_steps=EVENING_COLLECT_STEPS)
    assert "daily_market" in seen["ctx"].deferred_build_kinds
    assert {"market_actions", "market_panel", "hedge_series", "trend_series", "cash_series"} <= seen["ctx"].deferred_build_kinds
    jobs._run_refresh(
        tmp_path, decision_time=_morning_now(), collect=False, collect_steps=frozenset(),
        deferred_build_kinds=frozenset({"x"}),
    )
    assert seen["ctx"].deferred_build_kinds == frozenset({"x"})

    paths = jobs._research_paths(tmp_path)
    assert paths.decisions.name == "decisions"
    assert paths.shadow.name == "shadow"
    assert paths.state.name == "state.json"
    assert jobs._backup_config_path().name == "lake_backup.toml"

    monkeypatch.setattr(research_cli, "_load_spec", lambda path: SimpleNamespace(spec_hash="s"))
    monkeypatch.setattr(pipeline, "_scores_identity", lambda spec: "i" * 20)
    base = jobs._models_base(tmp_path / "spec.toml", tmp_path)
    assert base.name == "i" * 16

    monkeypatch.setattr(research_cli, "_run_decide", lambda args, **kwargs: {"sealed": ["2026-10-07"], "extra": 1})
    assert jobs._decide_phase(tmp_path) == ["2026-10-07"]
    monkeypatch.setattr(research_cli, "_run_decide", lambda args, **kwargs: {"sealed": "oops"})
    assert jobs._decide_phase(tmp_path) == []
    shadowed: list[str] = []
    monkeypatch.setattr(research_cli, "_run_shadow", lambda args, **kwargs: shadowed.append("shadow"))
    jobs._shadow_phase(tmp_path)
    assert shadowed == ["shadow"]


def test_sealed_at_and_previous_session(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.research.operate as operate

    first = SimpleNamespace(execution_session=DAY, sealed_at=datetime(2026, 10, 8, 8, 30, tzinfo=KRX_TZ))
    second = SimpleNamespace(execution_session=DAY, sealed_at=datetime(2026, 10, 8, 8, 45, tzinfo=KRX_TZ))
    other = SimpleNamespace(
        execution_session=date(2026, 10, 7), sealed_at=datetime(2026, 10, 7, 8, 30, tzinfo=KRX_TZ)
    )
    monkeypatch.setattr(operate, "read_chain", lambda path: (first, second, other))
    assert jobs._sealed_at_for(Path("/x"), DAY) == second.sealed_at
    monkeypatch.setattr(operate, "read_chain", lambda path: ())
    assert jobs._sealed_at_for(Path("/x"), DAY) is None

    from datetime import datetime as _dt

    sessions = (
        _dt(2026, 10, 7, 9, 0, tzinfo=KRX_TZ),
        _dt(2026, 10, 8, 9, 0, tzinfo=KRX_TZ),
    )
    monkeypatch.setattr(
        "src.core.krx_calendar.xkrx_calendar_through", lambda day: SimpleNamespace(sessions=sessions)
    )
    assert jobs._previous_session(DAY) == date(2026, 10, 7)
    with pytest.raises(PITDataError):
        jobs._previous_session(date(2026, 10, 9))
    lonely = SimpleNamespace(sessions=(_dt(2026, 10, 8, 9, 0, tzinfo=KRX_TZ),))
    monkeypatch.setattr("src.core.krx_calendar.xkrx_calendar_through", lambda day: lonely)
    with pytest.raises(PITDataError):
        jobs._previous_session(DAY)


def test_audit_and_weekly_report_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    _alert_sender(monkeypatch, None)
    monkeypatch.setattr(jobs, "run_daily_audit", lambda root, **kwargs: {"severity": "OK", "open_issues": []})
    assert audit(tmp_path, today=DAY, now=_morning_now()) == 0
    monkeypatch.setattr(
        jobs, "run_daily_audit", lambda root, **kwargs: {"severity": "WARNING", "open_issues": [{"key": "x"}]}
    )
    assert audit(tmp_path, today=DAY, now=_morning_now()) == 0
    monkeypatch.setattr(
        jobs, "run_daily_audit",
        lambda root, **kwargs: {"severity": "WARNING", "open_issues": [{"key": "events"}],
                                "critical_incidents": ["events_unreadable"], "day_kind": "trading"},
    )
    assert audit(tmp_path, today=DAY, now=_morning_now()) == 1
    assert weekly_report(tmp_path, today=DAY, now=_morning_now()) == 0
    target = tmp_path / "ops" / "reports" / "weekly-2026-10-08.json"
    assert target.is_file()
    assert json.loads(capsys.readouterr().out)["week_ending"] == "2026-10-08"


def test_main_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    monkeypatch.setattr(jobs, "collect_eve", lambda root, **kwargs: seen.append("collect-eve") or 0)
    assert main(["--data-root", str(tmp_path), "--date", "2026-10-08", "collect-eve"]) == 0
    clock = _Clock(_morning_now())
    monkeypatch.setattr("src.ops.jobs.time", SimpleNamespace(sleep=clock.sleep, monotonic=lambda: 0.0))
    monkeypatch.setattr(
        jobs, "morning", lambda root, **kwargs: seen.append("morning") or 3
    )
    assert main(["--data-root", str(tmp_path), "morning"]) == 3
    monkeypatch.setattr(jobs, "morning_late", lambda root, **kwargs: seen.append("morning-late") or 0)
    assert main(["--data-root", str(tmp_path), "morning-late"]) == 0
    monkeypatch.setattr(jobs, "backup", lambda root, **kwargs: seen.append("backup") or 0)
    assert main(["--data-root", str(tmp_path), "backup", "--no-lock"]) == 0
    monkeypatch.setattr(jobs, "audit", lambda root, **kwargs: seen.append("audit") or 0)
    assert main(["--data-root", str(tmp_path), "audit"]) == 0
    monkeypatch.setattr(jobs, "weekly_report", lambda root, **kwargs: seen.append("weekly-report") or 0)
    assert main(["--data-root", str(tmp_path), "weekly-report"]) == 0
    monkeypatch.setattr(jobs, "alert_drain", lambda root, **kwargs: seen.append("alert-drain") or 0)
    assert main(["--data-root", str(tmp_path), "alert-drain"]) == 0
    import src.ops.preseal as preseal_module

    monkeypatch.setattr(preseal_module, "preseal_check", lambda root, **kwargs: seen.append("preseal") or 0)
    assert main(["--data-root", str(tmp_path), "preseal"]) == 0
    assert seen == ["collect-eve", "morning", "morning-late", "backup", "audit", "weekly-report", "alert-drain", "preseal"]
    assert jobs._as_int(3) == 3
    assert jobs._as_int(True) == 0
    assert jobs._as_int("x") == 0
    assert jobs._default_data_root().name == "data"


def test_morning_poll_failure_and_missing_seal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    _morning_stubs(monkeypatch, calls, _morning_now())
    clock = _Clock(datetime(2026, 10, 8, 8, 32, tzinfo=KRX_TZ))

    def fail(*args: object, **kwargs: object) -> bool:
        raise PITDataError("token=do-not-persist")

    monkeypatch.setattr(jobs, "_poll_krx_once", fail)
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 1
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY)["morning"] == "NO_DECISION"
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text())
    assert event["reason"] == "krx_poll_error_at_deadline:PITDataError"
    assert event["metrics"]["poll_errors"] >= 2
    assert event["metrics"]["last_poll_error"] == "PITDataError"
    assert clock.sleeps
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)
    monkeypatch.setattr(jobs, "_sealed_at_for", lambda *a: None)
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 1
    assert "shadow" not in calls
    assert "do-not-persist" not in (tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text()


def test_session_presence_uses_real_keyed_receipt(tmp_path: Path) -> None:
    import hashlib

    from src.core.pit import EvidenceKind
    from src.data.receipt_catalog import BlobEntry, EvidenceStatus, ReceiptCatalog, ReceiptIndexEntry
    from src.data.runtime import resolve_data_runtime

    bronze = resolve_data_runtime(data_root=tmp_path).workspace.bronze_root
    bronze.mkdir(parents=True)
    payload = bronze / "page.json"
    payload.write_bytes(b'{"records": [1]}')
    digest = hashlib.sha256(payload.read_bytes()).hexdigest()
    catalog = ReceiptCatalog(bronze / "catalog")
    receipt = ReceiptIndexEntry("krx_daily_market", DAY.isoformat(), DAY, None,
                                EvidenceStatus.SUCCESS, digest, _morning_now(), payload)
    blob = BlobEntry(digest, EvidenceKind.DAILY_MARKET, "krx_daily_market", True, None, _morning_now(), payload)
    catalog.publish([receipt], blobs=[blob])
    assert list(catalog.ranges(source="krx_daily_market")) == []
    assert jobs._data_session_present(tmp_path, DAY)
    assert not jobs._data_session_present(tmp_path, date(2026, 10, 7))


def test_initial_seal_waits_for_realized_shadow_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.research import cli as research_cli

    monkeypatch.setattr("src.research.operate.read_chain", lambda _: (
        SimpleNamespace(data_session=date(2026, 10, 7), execution_session=DAY),
    ))
    called: list[str] = []
    monkeypatch.setattr(research_cli, "_run_shadow", lambda _: called.append("shadow"))
    jobs._shadow_phase(tmp_path)
    assert called == []


def test_shadow_failure_is_degraded_after_seal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _morning_stubs(monkeypatch, [], _morning_now())
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)

    def fail(_: Path, **kwargs: object) -> None:
        raise PITDataError("shadow changed")

    monkeypatch.setattr(jobs, "_shadow_phase", fail)
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 1
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY)["morning"] == "DEGRADED"


def test_backup_failure_retains_last_success_timestamp(tmp_path: Path) -> None:
    status = tmp_path / "status.json"
    stamp = "2026-10-07T00:00:00+00:00"
    status.write_text(json.dumps({"finished_at": stamp, "rc": 0}))
    jobs._ensure_backup_failure_status(status, _morning_now())
    failed = json.loads(status.read_text())
    assert failed["rc"] == 1
    assert failed["last_ok_at"] == stamp
    before = status.read_text()
    jobs._ensure_backup_failure_status(status, _morning_now())
    assert status.read_text() == before


class _AlertRecorder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def send(self, subject: str, body: str) -> None:
        self.calls.append((subject, body))


_REAL_ALERT_SENDER = jobs._alert_sender


def _alert_sender(monkeypatch: pytest.MonkeyPatch, sender: object | None) -> None:
    monkeypatch.setattr(jobs, "_alert_sender", lambda: (sender, frozenset()))


def _write_backup_status(root: Path, *, stale: bool = False, hours: float | None = None) -> None:
    from zoneinfo import ZoneInfo as _Zone

    target = root / "state" / "lake_backup_status.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    age = timedelta(hours=hours) if hours is not None else timedelta(hours=30.0) if stale else timedelta(hours=1.0)
    finished = (_morning_now() - age).astimezone(_Zone("UTC"))
    target.write_text(json.dumps({"finished_at": finished.isoformat(), "rc": 0,
                                  "last_ok_at": finished.isoformat(), "sources": {}}))


def _healthy_audit_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.ops.audit as audit_mod
    from src.ops.run_outcome import record_run_outcome

    monkeypatch.setattr(audit_mod, "trading_day", lambda day: True)
    monkeypatch.setattr(
        "src.research.operate.read_chain",
        lambda path: (SimpleNamespace(data_session=DAY - timedelta(days=1), execution_session=DAY,
                                      sealed_at=datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ)),),
    )
    for job_name in ("collect_eve", "collect_dbsec", "morning", "auction_open", "backup"):
        record_run_outcome(tmp_path / "ops" / "events", job_name, "OK", run_date=DAY, now=_morning_now())
    _write_backup_status(tmp_path)


def _alert(root: Path, unit: str, now: datetime | None = None, journal_tail: str = "boom") -> int:
    return jobs.alert(root, unit=unit, result="exit-code", exit_status="1", journal_tail=journal_tail,
                      now=now or _morning_now())


def _failures(root: Path) -> list[dict[str, object]]:
    from src.ops.alert_policy import FAILURE_LEDGER_RELPATH

    path = root / FAILURE_LEDGER_RELPATH
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def _outbox(root: Path) -> list[Path]:
    return sorted((root / "ops" / "alerts" / "outbox").glob("*.json"))


@pytest.mark.parametrize("unit", [
    "kse-backup.service", "kse-collect-eve.service", "kse-collect-dbsec.service", "kse-auction-open.service",
    "kse-weekly-report.service", "kse-daily-audit.service", "kse-morning.service", "kse-alert-drain.service",
])
def test_silent_unit_failure_is_recorded_not_mailed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unit: str,
) -> None:
    sender = _AlertRecorder()
    _alert_sender(monkeypatch, sender)
    assert _alert(tmp_path, unit) == 0
    _alert_sender(monkeypatch, None)
    assert _alert(tmp_path, unit) == 0
    assert sender.calls == []
    assert _outbox(tmp_path) == []
    assert [item["unit"] for item in _failures(tmp_path)] == [unit, unit]
    assert _failures(tmp_path)[0]["cause"] == "boom"


def test_morning_late_failure_pages_three_lines_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.alert_policy import IncidentKind, load_open_incidents

    sender = _AlertRecorder()
    _alert_sender(monkeypatch, sender)
    assert _alert(tmp_path, "kse-morning-late.service") == 0
    assert _alert(tmp_path, "kse-morning-late.service", now=_morning_now() + timedelta(hours=1)) == 0
    assert len(sender.calls) == 1
    subject, body = sender.calls[0]
    assert subject == "[긴급][kse] 장전 매매 결정 미봉인"
    assert [line.split(": ", 1)[0] for line in body.split("\n")] == ["무슨 일", "자동 조치", "지금 할 일"]
    assert "boom" not in body
    assert load_open_incidents(tmp_path) == {IncidentKind.NO_SEAL: DAY.isoformat()}


def test_deferred_morning_pages_no_seal_once_without_failure_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.ops.alert_policy import IncidentKind, load_open_incidents

    sender = _AlertRecorder()
    _alert_sender(monkeypatch, sender)
    deferred = str(jobs.DEFERRED_EXIT)
    assert jobs.alert(tmp_path, unit="kse-morning.service", result="success", exit_status=deferred,
                      journal_tail="krx_absent_at_deadline", now=_morning_now()) == 0
    assert jobs.alert(tmp_path, unit="kse-auction-open.service", result="success", exit_status=deferred,
                      journal_tail="", now=_morning_now()) == 0
    assert _failures(tmp_path) == []
    assert [subject for subject, _ in sender.calls] == ["[긴급][kse] 장전 매매 결정 미봉인"]
    assert load_open_incidents(tmp_path) == {IncidentKind.NO_SEAL: DAY.isoformat()}
    # The noon audit and a later late-seal failure reuse the same incident key: still one mail today.
    assert _alert(tmp_path, "kse-morning-late.service", now=_morning_now() + timedelta(hours=2)) == 0
    assert len(sender.calls) == 1


def test_only_a_queued_critical_page_fails_the_alert_unit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _alert_sender(monkeypatch, None)
    assert _alert(tmp_path, "kse-morning.service") == 0
    assert _alert(tmp_path, "kse-morning-late.service") == 1
    assert len(_outbox(tmp_path)) == 1
    sender = _AlertRecorder()
    _alert_sender(monkeypatch, sender)
    assert _alert(tmp_path, "kse-morning-late.service", now=_morning_now() + timedelta(minutes=1)) == 0
    assert len(sender.calls) == 1
    assert _outbox(tmp_path) == []


def test_third_consecutive_failure_escalates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sender = _AlertRecorder()
    _alert_sender(monkeypatch, sender)
    unit = "kse-collect-dbsec.service"
    for offset in (2, 1):
        assert _alert(tmp_path, unit, now=_morning_now() - timedelta(days=offset)) == 0
    assert sender.calls == []
    assert _alert(tmp_path, unit) == 0
    assert sender.calls[0][0] == "[긴급][kse] DB증권 수집 3거래일 연속 실패"


def test_audit_unit_failure_pages_only_today_critical(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.audit import AUDIT_HEARTBEAT_RELPATH

    sender = _AlertRecorder()
    _alert_sender(monkeypatch, sender)
    target = tmp_path / AUDIT_HEARTBEAT_RELPATH
    target.parent.mkdir(parents=True, exist_ok=True)
    stale = json.dumps({"snapshot_date": "2026-10-07", "critical_incidents": ["backup_stale"]})
    malformed = json.dumps({"snapshot_date": DAY.isoformat(), "critical_incidents": {}})
    for payload in ("[1, 2]", "{", stale, malformed):
        target.write_text(payload, encoding="utf-8")
        assert _alert(tmp_path, "kse-daily-audit.service") == 0
    assert sender.calls == []
    target.write_text(json.dumps({"snapshot_date": DAY.isoformat(), "critical_incidents": ["backup_stale"]}))
    assert _alert(tmp_path, "kse-daily-audit.service") == 0
    assert sender.calls[0][0] == "[긴급][kse] 오프사이트 백업 2일 이상 중단"


def test_alert_redacts_the_failure_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.ops.alerts as alerts_mod

    secret = "hunter22-secret-value"
    monkeypatch.setenv("ALERT_GMAIL_APP_PASSWORD", secret)
    monkeypatch.setattr(alerts_mod, "sender_from_env", lambda: _AlertRecorder())
    assert _alert(tmp_path, "kse-backup.service", journal_tail="x" * 290 + f" leak {secret}") == 0
    stored = json.dumps(_failures(tmp_path))
    assert "hunter22" not in stored


def test_audit_silent_for_noncritical_issues(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.audit import AUDIT_HEARTBEAT_RELPATH

    _healthy_audit_state(tmp_path, monkeypatch)
    _write_backup_status(tmp_path, stale=True)
    sender = _AlertRecorder()
    _alert_sender(monkeypatch, None)
    assert audit(tmp_path, today=DAY, now=_morning_now()) == 0
    _alert_sender(monkeypatch, sender)
    assert audit(tmp_path, today=DAY, now=_morning_now()) == 0
    assert sender.calls == []
    assert _outbox(tmp_path) == []
    heartbeat = json.loads((tmp_path / AUDIT_HEARTBEAT_RELPATH).read_text())
    assert [item["key"] for item in heartbeat["open_issues"]] == ["backup"]
    assert heartbeat["critical_incidents"] == []


def test_audit_pages_stale_backup_once_then_announces_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.ops.alert_policy import load_open_incidents

    _healthy_audit_state(tmp_path, monkeypatch)
    _write_backup_status(tmp_path, hours=72.0)
    sender = _AlertRecorder()
    _alert_sender(monkeypatch, sender)
    assert audit(tmp_path, today=DAY, now=_morning_now()) == 0
    assert audit(tmp_path, today=DAY, now=_morning_now()) == 0
    assert [subject for subject, _ in sender.calls] == ["[긴급][kse] 오프사이트 백업 2일 이상 중단"]
    _write_backup_status(tmp_path)
    assert audit(tmp_path, today=DAY, now=_morning_now()) == 0
    assert sender.calls[-1][0] == "[해결][kse] 오프사이트 백업 2일 이상 중단"
    assert sender.calls[-1][1].endswith("해소 근거: 일일 감사(21:40)에서 해당 위험 항목 없음")
    assert load_open_incidents(tmp_path) == {}
    assert audit(tmp_path, today=DAY, now=_morning_now()) == 0
    assert len(sender.calls) == 2


def test_audit_page_undeliverable_exits_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.audit import AUDIT_HEARTBEAT_RELPATH

    _healthy_audit_state(tmp_path, monkeypatch)
    _write_backup_status(tmp_path, hours=72.0)
    _alert_sender(monkeypatch, None)
    assert audit(tmp_path, today=DAY, now=_morning_now()) == 1
    assert len(_outbox(tmp_path)) == 1
    assert json.loads((tmp_path / AUDIT_HEARTBEAT_RELPATH).read_text())["undelivered_alerts"] == 0
    assert audit(tmp_path, today=DAY, now=_morning_now()) == 1
    assert json.loads((tmp_path / AUDIT_HEARTBEAT_RELPATH).read_text())["undelivered_alerts"] == 1
    sender = _AlertRecorder()
    _alert_sender(monkeypatch, sender)
    assert audit(tmp_path, today=DAY, now=_morning_now() + timedelta(minutes=1)) == 0
    assert len(sender.calls) == 1
    assert json.loads((tmp_path / AUDIT_HEARTBEAT_RELPATH).read_text())["undelivered_alerts"] == 0


def test_unit_and_audit_share_one_incident_per_day(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _healthy_audit_state(tmp_path, monkeypatch)
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: ())
    sender = _AlertRecorder()
    _alert_sender(monkeypatch, sender)
    assert _alert(tmp_path, "kse-morning-late.service") == 0
    assert audit(tmp_path, today=DAY, now=_morning_now() + timedelta(hours=13)) == 0
    assert [subject for subject, _ in sender.calls] == ["[긴급][kse] 장전 매매 결정 미봉인"]


def test_closed_day_audit_resolves_only_what_it_checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.ops.audit as audit_mod
    from src.ops.alert_policy import IncidentKind, load_open_incidents, save_open_incidents

    monkeypatch.setattr(audit_mod, "trading_day", lambda day: False)
    save_open_incidents(tmp_path, {IncidentKind.NO_SEAL: "2026-10-09"})
    _write_backup_status(tmp_path, hours=72.0)
    sender = _AlertRecorder()
    _alert_sender(monkeypatch, sender)
    saturday = date(2026, 10, 10)
    assert audit(tmp_path, today=saturday, now=_morning_now()) == 0
    assert [subject for subject, _ in sender.calls] == ["[긴급][kse] 오프사이트 백업 2일 이상 중단"]
    _write_backup_status(tmp_path)
    assert audit(tmp_path, today=saturday, now=_morning_now()) == 0
    assert sender.calls[-1][0] == "[해결][kse] 오프사이트 백업 2일 이상 중단"
    assert load_open_incidents(tmp_path) == {IncidentKind.NO_SEAL: "2026-10-09"}


def test_alert_drain_delivers_without_new_incident(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _alert_sender(monkeypatch, None)
    assert _alert(tmp_path, "kse-morning-late.service") == 1
    assert jobs.alert_drain(tmp_path, now=_morning_now()) == 0
    assert len(_outbox(tmp_path)) == 1
    sender = _AlertRecorder()
    _alert_sender(monkeypatch, sender)
    assert jobs.alert_drain(tmp_path, now=_morning_now() + timedelta(minutes=15)) == 0
    assert len(sender.calls) == 1
    assert _outbox(tmp_path) == []


def test_alert_cli_reads_stdin_with_byte_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import io

    seen: dict[str, object] = {}

    def _fake_alert(root: Path, **kwargs: object) -> int:
        seen.update(kwargs)
        seen["root"] = root
        return 0

    monkeypatch.setattr(jobs, "alert", _fake_alert)
    stream = io.BytesIO(b"x" * 65535 + b"\xff" + b"unread")
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=stream))
    assert main(["--data-root", str(tmp_path), "alert", "--unit", "kse-backup.service"]) == 0
    assert seen["unit"] == "kse-backup.service"
    assert seen["result"] == "unknown"
    assert seen["exit_status"] == "unknown"
    assert seen["journal_tail"] == "x" * 65535 + "\ufffd"
    assert stream.tell() == 65536
    monkeypatch.setattr(sys, "stdin", io.StringIO("한" * 65536))
    assert main(["--data-root", str(tmp_path), "alert", "--unit", "kse-backup.service"]) == 0
    assert seen["journal_tail"] == "한" * 21845 + "\ufffd"

    class _BrokenBuffer:
        def read(self, size: int) -> bytes:
            raise OSError("stdin gone")

    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=_BrokenBuffer()))
    assert main(["--data-root", str(tmp_path), "alert", "--unit", "kse-backup.service"]) == 0
    assert seen["journal_tail"] == ""


def test_alert_best_effort_never_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.ops.alerts as alerts_mod
    from src.ops.alert_policy import FAILURE_LEDGER_RELPATH, INCIDENT_STATE_RELPATH

    sender = _AlertRecorder()
    _alert_sender(monkeypatch, sender)
    (tmp_path / FAILURE_LEDGER_RELPATH).mkdir(parents=True)
    (tmp_path / INCIDENT_STATE_RELPATH).mkdir(parents=True)
    assert _alert(tmp_path, "kse-morning-late.service") == 0
    assert len(sender.calls) == 1

    def _boom_secrets(environ: object) -> frozenset[str]:
        raise RuntimeError("env gone")

    monkeypatch.setattr(jobs, "_alert_sender", _REAL_ALERT_SENDER)
    monkeypatch.setattr(alerts_mod, "sender_from_env", lambda: sender)
    monkeypatch.setattr(alerts_mod, "collect_secret_values", _boom_secrets)
    sender.calls.clear()
    with pytest.raises(RuntimeError, match="env gone"):
        _alert(tmp_path / "delegated", "kse-morning-late.service", journal_tail="sensitive journal")
    assert sender.calls == []
    assert not (tmp_path / "delegated" / "ops" / "alerts").exists()

    def _boom_drain(**kwargs: object) -> int:
        raise OSError("drain gone")

    monkeypatch.setattr(alerts_mod, "collect_secret_values", lambda environ: frozenset())
    monkeypatch.setattr(alerts_mod, "drain_outbox", _boom_drain)
    assert _alert(tmp_path / "drain-fail", "kse-morning-late.service") == 0
    assert len(sender.calls) == 1


def test_audit_resolution_state_write_failure_is_nonfatal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.ops.alert_policy as policy_mod
    from src.ops.alert_policy import IncidentKind, save_open_incidents

    _healthy_audit_state(tmp_path, monkeypatch)
    save_open_incidents(tmp_path, {IncidentKind.BACKUP_STALE: "2026-10-07"})
    sender = _AlertRecorder()
    _alert_sender(monkeypatch, sender)

    def _ro(root: Path, incidents: object) -> None:
        raise OSError("ro")

    monkeypatch.setattr(policy_mod, "save_open_incidents", _ro)
    assert audit(tmp_path, today=DAY, now=_morning_now()) == 0
    assert [subject for subject, _ in sender.calls] == ["[해결][kse] 오프사이트 백업 2일 이상 중단"]


def _collect_report(blocking: str | None, degraded: tuple[str, ...]) -> SimpleNamespace:
    return SimpleNamespace(blocking_job=blocking, degraded_jobs=degraded, planned=["a"], built=["a"])


def test_collect_eve_partial_build_block_keeps_event_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    report = SimpleNamespace(
        blocking_job="dart_facts", degraded_jobs=("kind_notice_search",),
        planned=["a", "b"], built=["a"],
    )
    monkeypatch.setattr(jobs, "_run_refresh", lambda *a, **k: report)

    def _unexpected_warm(ctx: object) -> int:
        pytest.fail("warm must not run after a blocked collection")

    monkeypatch.setattr("src.data.pipeline_graph.warm_daily_flag_cache", _unexpected_warm)
    monkeypatch.setattr(jobs, "_prune_unreferenced_datasets", _unexpected_warm)
    assert collect_eve(tmp_path, today=DAY, now=_morning_now()) == 1
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"collect_eve": "DEGRADED"}
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text(encoding="utf-8"))
    assert event["reason"] == "blocked on dart_facts"
    assert event["metrics"] == {"blocking_job": "dart_facts", "degraded_jobs": ["kind_notice_search"]}


def test_collect_eve_degraded_exit_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    monkeypatch.setattr(jobs, "_run_refresh", lambda *a, **k: _collect_report(None, ("kind_notice_search",)))
    assert collect_eve(tmp_path, today=DAY, now=_morning_now()) == 0
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"collect_eve": "DEGRADED"}
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text(encoding="utf-8"))
    assert event["reason"] == "optional:kind_notice_search"
    assert event["metrics"]["degraded_jobs"] == ["kind_notice_search"]
    assert event["metrics"]["planned"] == event["metrics"]["built"] == 1
    assert isinstance(event["metrics"]["peak_rss_mb"], float)


@pytest.mark.parametrize("degraded", [(), ("kind_notice_search",)])
def test_collect_eve_required_block_exit_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, degraded: tuple[str, ...],
) -> None:
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    monkeypatch.setattr(jobs, "_run_refresh", lambda *a, **k: _collect_report("kis_investor_flow", degraded))
    assert collect_eve(tmp_path, today=DAY, now=_morning_now()) == 1
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"collect_eve": "DEGRADED"}
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text(encoding="utf-8"))
    assert event["reason"] == "blocked on kis_investor_flow"
    assert event["metrics"] == {"blocking_job": "kis_investor_flow", "degraded_jobs": list(degraded)}

def test_collect_dbsec_includes_ls_steps() -> None:
    from src.ops.jobs import DBSEC_COLLECT_STEPS

    assert {"ls_quote_master", "ls_daily_quote", "dbsec_series_chart"} <= DBSEC_COLLECT_STEPS


class _SeriesStubCatalog:
    def __init__(self, entry: SimpleNamespace) -> None:
        self._entry = entry

    def latest(self, *, source: str, natural_keys: object) -> dict[str, SimpleNamespace]:
        from src.data.evidence_sources import DBSEC_SERIES_CHART_SOURCE

        if source != DBSEC_SERIES_CHART_SOURCE:
            return {}
        return {key: self._entry for key in natural_keys if key == self._entry.natural_key}  # type: ignore[attr-defined]


def _series_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, compare_error: bool) -> SimpleNamespace:
    from src.config import load_runtime_config as _load_real_config
    from src.data import broker_seal_eligibility as seal
    from src.data.receipt_catalog import EvidenceStatus

    entry = SimpleNamespace(natural_key=DAY.isoformat(), status=EvidenceStatus.SUCCESS, content_hash="s", payload_path=tmp_path)
    real_config = _load_real_config()
    monkeypatch.setattr("src.config.load_runtime_config", lambda: real_config)
    monkeypatch.setattr("src.data.receipt_catalog.ReceiptCatalog", lambda root: _SeriesStubCatalog(entry))

    class _Registry:
        def __init__(self, root: Path) -> None:
            self.root = root

        def require(self, kind: str) -> str:
            return "ds"

    monkeypatch.setattr("src.data.dataset_registry.DatasetRegistry", _Registry)
    monkeypatch.setattr(jobs, "_krx_series_row", lambda *args, **kwargs: {"index_level": 1.0})
    monkeypatch.setattr(jobs, "_series_payload_rows", lambda _entry: [])

    def _compare(**_kwargs: object) -> dict[str, object]:
        if compare_error:
            raise ValueError("injected series failure")
        return {"session": DAY.isoformat(), "missing": []}

    monkeypatch.setattr(seal, "compare_series_session", _compare)
    return SimpleNamespace(
        workspace=SimpleNamespace(
            bronze_root=tmp_path / "bronze", state_root=tmp_path / "state", silver_root=tmp_path / "silver",
        ),
    )


def test_broker_series_compare_writes_once_and_reports_fail_closed_eligibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _series_runtime(tmp_path, monkeypatch, compare_error=False)

    metrics = jobs._series_shadow(runtime, sessions=(DAY,), now=_morning_now())

    assert metrics == {"series_compared": [DAY.isoformat()], "eligible": False, "eligibility_reasons": ["no_evidence"]}
    assert (tmp_path / "state" / "broker_shadow" / "series_compare" / f"{DAY.isoformat()}.json").is_file()


def test_broker_series_compare_error_is_recorded_not_raised(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = _series_runtime(tmp_path, monkeypatch, compare_error=True)

    metrics = jobs._series_shadow(runtime, sessions=(DAY,), now=_morning_now())

    assert metrics["series_error"] == "ValueError"
    assert metrics["series_compared"] == []
    assert metrics["eligible"] is False


def test_collect_dbsec_degrades_on_failed_ls_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json as _json

    from src.ops.jobs import collect_dbsec

    _trading(monkeypatch, True)

    def _failed(ctx: object, *, dry_run: bool, emit: object, steps: tuple) -> SimpleNamespace:
        return SimpleNamespace(
            steps=(
                SimpleNamespace(job="dbsec_closing_bar", status="complete", done=2, pending_left=0, requests_used=2),
                SimpleNamespace(job="ls_quote_master", status="complete", done=1, pending_left=0, requests_used=1),
                SimpleNamespace(job="ls_daily_quote", status="failed", done=0, pending_left=1, requests_used=0),
            ),
        )

    monkeypatch.setattr("src.data.pipeline_graph.run_collection_jobs", _failed)

    assert collect_dbsec(tmp_path, today=DAY, now=_morning_now()) == 0

    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"collect_dbsec": "DEGRADED"}
    event = _json.loads((tmp_path / "ops/events/2026-10/2026-10-08.jsonl").read_text())
    assert "incomplete:ls_daily_quote=failed" in event["reason"]


def test_industry_snapshot_is_scheduled_in_the_evening_only() -> None:
    from src.data.pipeline_graph import OPTIONAL_COLLECTION_JOBS

    assert "kis_industry" in EVENING_COLLECT_STEPS
    assert "kis_industry" in OPTIONAL_COLLECTION_JOBS
    assert "kis_industry" not in KRX_COLLECT_STEPS | DBSEC_COLLECT_STEPS


@pytest.mark.parametrize(
    ("status", "degraded", "outcome"),
    [("complete", (), "OK"), ("failed", ("kis_industry",), "DEGRADED")],
)
def test_collect_eve_reports_industry_step_and_isolates_its_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str, degraded: tuple[str, ...], outcome: str,
) -> None:
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    step = {"job": "kis_industry", "status": status, "done": 0, "pending_left": 0, "requests_used": 0}
    report = SimpleNamespace(
        blocking_job=None, degraded_jobs=degraded, planned=["a"], built=["a"],
        collection=({"job": "ls_investor_flow", "status": "complete"}, step),
    )
    monkeypatch.setattr(jobs, "_run_refresh", lambda *a, **k: report)
    assert collect_eve(tmp_path, today=DAY, now=_morning_now()) == 0
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text(encoding="utf-8"))
    assert event["outcome"] == outcome
    assert event["reason"] == ("optional:kis_industry" if degraded else "")
    assert event["metrics"]["kis_industry"] == {key: value for key, value in step.items() if key != "job"}
    assert event["metrics"]["built"] == 1


def test_collect_eve_blocked_event_carries_industry_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    step = {"job": "kis_industry", "status": "partial", "done": 3, "pending_left": 1, "requests_used": 4}
    report = SimpleNamespace(
        blocking_job="dart_facts", degraded_jobs=("kis_industry",), planned=[], built=[], collection=(step,),
    )
    monkeypatch.setattr(jobs, "_run_refresh", lambda *a, **k: report)
    assert collect_eve(tmp_path, today=DAY, now=_morning_now()) == 1
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text(encoding="utf-8"))
    assert event["metrics"]["kis_industry"] == {"status": "partial", "done": 3, "pending_left": 1, "requests_used": 4}


def test_collect_eve_clean_ok(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    monkeypatch.setattr(jobs, "_run_refresh", lambda *a, **k: _collect_report(None, ()))
    assert collect_eve(tmp_path, today=DAY, now=_morning_now()) == 0
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"collect_eve": "OK"}


@pytest.mark.parametrize("degraded", [(), ("kind_notice_search",)])
@pytest.mark.parametrize("fails", [False, True])
def test_collect_eve_warm_cache_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, degraded: tuple[str, ...], fails: bool,
) -> None:
    from src.data import pipeline_graph as graph
    from src.data.runtime import resolve_data_runtime

    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    monkeypatch.setattr(jobs, "_run_refresh", lambda *a, **k: _collect_report(None, degraded))
    contexts: list[graph.RefreshContext] = []

    def warm(ctx: graph.RefreshContext) -> tuple[int, tuple[str, ...]]:
        contexts.append(ctx)
        if fails:
            raise PITDataError("private payload details")
        return 3, ("2026-10-07",)

    monkeypatch.setattr(graph, "warm_daily_flag_cache", warm)
    assert collect_eve(tmp_path, today=DAY, now=_morning_now()) == 0
    assert len(contexts) == 1
    assert contexts[0].runtime == resolve_data_runtime(data_root=tmp_path)
    assert contexts[0].decision_time == _morning_now()
    event = json.loads((tmp_path / "ops/events/2026-10/2026-10-08.jsonl").read_text())
    assert event["outcome"] == ("DEGRADED" if fails or degraded else "OK")
    assert event["reason"] == (
        "optional:kind_notice_search" if degraded else "flag_cache_warm_failed" if fails else ""
    )
    assert event["metrics"].get("flag_cache_error") == ("PITDataError" if fails else None)
    assert event["metrics"].get("flag_cache_sessions") == (None if fails else 3)
    assert event["metrics"].get("flag_cache_missing_sessions") == (None if fails else ["2026-10-07"])
    assert "private payload details" not in json.dumps(event)


@pytest.mark.parametrize("refused", [False, True])
def test_collect_eve_guard_or_block_skips_warm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refused: bool,
) -> None:
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    if refused:
        monkeypatch.setattr(jobs, "_guard_headroom", lambda root: GuardRefused("low memory"))
    monkeypatch.setattr(jobs, "_run_refresh", lambda *a, **k: _collect_report("dart_facts", ()))

    def unexpected(ctx: object) -> int:
        pytest.fail("warm must not run after a refused guard or blocked collection")

    monkeypatch.setattr("src.data.pipeline_graph.warm_daily_flag_cache", unexpected)
    assert collect_eve(tmp_path, today=DAY, now=_morning_now()) == 1


@pytest.mark.parametrize("mode", ["sealed", "absent", "pit", "error", "shadow", "guard", "late"])
def test_morning_records_peak_rss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    seal = datetime(2026, 10, 8, 9 if mode == "late" else 8, 31, tzinfo=KRX_TZ)
    _morning_stubs(monkeypatch, [], seal)
    monkeypatch.setattr(
        jobs, "_wait_for_krx",
        lambda *a, **k: jobs.KrxWait(mode != "absent", 1, 0, None, False),
    )
    monkeypatch.setattr(jobs, "_peak_rss_mb", lambda: 123.5)
    if mode == "guard":
        monkeypatch.setattr(jobs, "_guard_headroom", lambda root: GuardRefused("low memory"))
    if mode in ("pit", "error", "shadow"):
        def fail(*args: object, **kwargs: object) -> None:
            raise (RuntimeError if mode == "error" else PITDataError)("phase failed")

        monkeypatch.setattr(jobs, "_shadow_phase" if mode == "shadow" else "_build_all", fail)
    clock = _Clock(_morning_now())
    expected = {"sealed": 0, "absent": jobs.DEFERRED_EXIT}.get(mode, 1)
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == expected
    event = json.loads((tmp_path / "ops/events/2026-10/2026-10-08.jsonl").read_text())
    assert event["metrics"]["peak_rss_mb"] == 123.5


def test_morning_logs_one_timing_line_per_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from tests.fixtures.journal_lines import assert_timing_line_safe

    _morning_stubs(monkeypatch, [], datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_wait_for_krx", lambda *a, **k: jobs.KrxWait(True, 1, 0, None, False))
    clock = _Clock(_morning_now())
    with caplog.at_level(logging.INFO, logger=jobs.__name__):
        assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 0
    lines = [r.getMessage() for r in caplog.records if "stage=morning_phase" in r.getMessage()]
    assert [line.split(" elapsed_s=")[0] for line in lines] == [
        f"[SYS] stage=morning_phase name={name}" for name in ("relay", "build", "decide_context", "decide", "shadow")
    ]
    for line in lines:
        assert_timing_line_safe(line)


def _report_with_peaks(peaks: object) -> SimpleNamespace:
    return SimpleNamespace(blocking_job=None, degraded_jobs=(), planned=["a"], built=["a"],
                           node_peak_rss_mb=peaks)


def test_collect_eve_records_node_peaks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    monkeypatch.setattr(jobs, "_run_refresh", lambda *a, **k: _report_with_peaks({"x": 12.34, "y": 5.678}))
    assert collect_eve(tmp_path, today=DAY, now=_morning_now()) == 0
    event = json.loads((tmp_path / "ops/events/2026-10/2026-10-08.jsonl").read_text())
    assert event["metrics"]["node_peak_rss_mb"] == {"x": 12.3, "y": 5.7}


def test_morning_records_node_peaks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _morning_stubs(monkeypatch, [], datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)
    monkeypatch.setattr(jobs, "_build_all", lambda root, **k: _report_with_peaks({"x": 9.876}))
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 0
    event = json.loads((tmp_path / "ops/events/2026-10/2026-10-08.jsonl").read_text())
    assert event["metrics"]["node_peak_rss_mb"] == {"x": 9.9}


def test_report_without_peaks_records_empty_mapping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    monkeypatch.setattr(
        jobs, "_run_refresh", lambda *a, **k: SimpleNamespace(blocking_job=None, degraded_jobs=(), planned=[], built=[]),
    )
    assert collect_eve(tmp_path, today=DAY, now=_morning_now()) == 0
    event = json.loads((tmp_path / "ops/events/2026-10/2026-10-08.jsonl").read_text())
    assert event["metrics"]["node_peak_rss_mb"] == {}
    assert event["outcome"] == "OK"


def _prune_summary(**fields: object) -> dict[str, object]:
    return {"type": "summary", "candidates": 0, "unreadable": 0, "applied": True, "deleted": 0, "failed": 0, **fields}


def test_collect_eve_never_prunes_datasets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    monkeypatch.setattr(jobs, "_run_refresh", lambda *a, **k: _collect_report(None, ()))
    monkeypatch.setattr(
        jobs, "_prune_unreferenced_datasets", lambda *a, **k: pytest.fail("collect_eve must not prune datasets"),
    )
    assert collect_eve(tmp_path, today=DAY, now=_morning_now()) == 0
    event = json.loads((tmp_path / "ops/events/2026-10/2026-10-08.jsonl").read_text())
    assert event["outcome"] == "OK"
    assert not {"pruned", "prune_failed", "prune_unreadable", "prune_error"} & set(event["metrics"])


def _dataset_prune_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    from src.data import dataset_maintenance

    calls: list[dict[str, object]] = []

    def prune(runtime: object, registry: object, *, apply: bool, emit: object,
              created_before_ts: float | None = None) -> dict[str, object]:
        calls.append({"apply": apply, "created_before_ts": created_before_ts})
        return _prune_summary(deleted=4, failed=1, unreadable=2, kept_recent=3)

    monkeypatch.setattr(dataset_maintenance, "prune_datasets", prune)
    return calls


def _last_event(root: Path) -> dict[str, object]:
    lines = (root / "ops/events/2026-10/2026-10-08.jsonl").read_text(encoding="utf-8").splitlines()
    return json.loads(lines[-1])


def _backup_push_ok(monkeypatch: pytest.MonkeyPatch, sources: dict[str, object]) -> None:
    _healthy_guard(monkeypatch)
    monkeypatch.setattr(jobs, "_push_backup_sources", lambda **kwargs: sources)
    monkeypatch.setattr(jobs, "_prune_bronze", lambda *a, **k: {"removed": 0})


def test_backup_prunes_datasets_after_push(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _backup_push_ok(monkeypatch, {"silver": {}, "gold": {}, "bronze": {}})
    calls = _dataset_prune_calls(monkeypatch)
    assert backup(tmp_path, now=_morning_now()) == 0
    assert len(calls) == 1
    event = _last_event(tmp_path)
    assert event["outcome"] == "OK"
    assert event["metrics"]["pruned"] == 4
    assert event["metrics"]["prune_kept_recent"] == 3


def test_backup_passes_push_start_cutoff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _backup_push_ok(monkeypatch, {"silver": {}, "gold": {}})
    calls = _dataset_prune_calls(monkeypatch)
    assert backup(tmp_path, now=_morning_now()) == 0
    assert calls[0]["created_before_ts"] == _morning_now().timestamp()


def test_backup_skips_dataset_prune_without_silver_gold_push(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _backup_push_ok(monkeypatch, {"bronze": {}})
    calls = _dataset_prune_calls(monkeypatch)
    assert backup(tmp_path, now=_morning_now()) == 0
    assert calls == []
    assert _last_event(tmp_path)["metrics"]["dataset_prune"] == "skipped_no_push"


def test_backup_push_failure_never_prunes_datasets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _healthy_guard(monkeypatch)
    calls = _dataset_prune_calls(monkeypatch)

    def _fail(**kwargs: object) -> dict[str, object]:
        raise PITDataError("lake backup push failed rc=1")

    monkeypatch.setattr(jobs, "_push_backup_sources", _fail)
    assert backup(tmp_path, now=_morning_now()) == 1
    assert calls == []
    assert _last_event(tmp_path)["outcome"] == "DEGRADED"


def test_backup_bronze_prune_failure_skips_dataset_prune(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _healthy_guard(monkeypatch)
    monkeypatch.setattr(jobs, "_push_backup_sources", lambda **kwargs: {"silver": {}, "gold": {}})

    def _prune_fail(root: Path, **kwargs: object) -> dict[str, object]:
        raise PITDataError("pack failed")

    monkeypatch.setattr(jobs, "_prune_bronze", _prune_fail)
    calls = _dataset_prune_calls(monkeypatch)
    assert backup(tmp_path, now=_morning_now()) == 1
    assert calls == []


def test_backup_skips_dataset_prune_when_lock_held(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.guards import exclusive_run_lock

    _backup_push_ok(monkeypatch, {"silver": {}, "gold": {}})
    calls = _dataset_prune_calls(monkeypatch)
    with exclusive_run_lock(tmp_path / jobs.MORNING_LOCK_RELPATH) as held:
        assert held is True
        assert backup(tmp_path, now=_morning_now()) == 0
    assert calls == []
    assert _last_event(tmp_path)["metrics"]["dataset_prune"] == "skipped_lock_held"


def test_backup_survives_dataset_prune_fault(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.data import dataset_maintenance

    _backup_push_ok(monkeypatch, {"silver": {}, "gold": {}})

    def prune(*args: object, **kwargs: object) -> dict[str, object]:
        raise PITDataError("private manifest path")

    monkeypatch.setattr(dataset_maintenance, "prune_datasets", prune)
    assert backup(tmp_path, now=_morning_now()) == 0
    event = _last_event(tmp_path)
    assert event["outcome"] == "OK"
    assert event["metrics"]["prune_error"] == "PITDataError"
    assert "private manifest path" not in json.dumps(event)


def test_node_peak_metrics_ignores_malformed_reports() -> None:
    assert jobs._node_peak_metrics(SimpleNamespace(node_peak_rss_mb=["not-a-mapping"])) == {}
    assert jobs._node_peak_metrics(SimpleNamespace(node_peak_rss_mb={"x": "bad"})) == {}


def _dbsec_ok_report(steps: tuple) -> SimpleNamespace:
    return SimpleNamespace(
        steps=tuple(
            SimpleNamespace(job=name, status="complete", done=1, pending_left=0, requests_used=2) for name in steps
        ),
    )


def test_collect_dbsec_skips_non_trading_day(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import collect_dbsec

    _trading(monkeypatch, False)
    calls: list[str] = []
    monkeypatch.setattr(
        "src.data.pipeline_graph.run_collection_jobs", lambda *a, **k: calls.append("run"),
    )

    assert collect_dbsec(tmp_path, today=DAY, now=_morning_now()) == 0

    assert calls == []
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"collect_dbsec": "SKIPPED"}


def test_collect_dbsec_runs_only_dbsec_steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.data.pipeline_graph import _default_collection_steps
    from src.ops.jobs import DBSEC_COLLECT_STEPS, collect_dbsec

    _trading(monkeypatch, True)
    seen: list[str] = []

    def _fake(ctx: object, *, dry_run: bool, emit: object, steps: tuple) -> SimpleNamespace:
        seen.extend(name for name, _ in steps)
        return _dbsec_ok_report(tuple(name for name, _ in steps))

    monkeypatch.setattr("src.data.pipeline_graph.run_collection_jobs", _fake)

    assert collect_dbsec(tmp_path, today=DAY, now=_morning_now()) == 0

    expected = [name for name, _ in _default_collection_steps() if name in DBSEC_COLLECT_STEPS]
    assert seen == expected == [
        "dbsec_ticker_master", "dbsec_daily_chart", "dbsec_closing_bar", "ls_quote_master", "ls_daily_quote",
        "dbsec_series_chart",
    ]
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"collect_dbsec": "OK"}


def test_collect_dbsec_degrades_on_failed_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json as _json

    from src.ops.jobs import collect_dbsec

    _trading(monkeypatch, True)

    def _failed(ctx: object, *, dry_run: bool, emit: object, steps: tuple) -> SimpleNamespace:
        return SimpleNamespace(
            steps=(
                SimpleNamespace(job="dbsec_ticker_master", status="complete", done=1, pending_left=0, requests_used=1),
                SimpleNamespace(job="dbsec_daily_chart", status="complete", done=2, pending_left=0, requests_used=2),
                SimpleNamespace(job="dbsec_closing_bar", status="failed", done=0, pending_left=3, requests_used=0),
            ),
        )

    monkeypatch.setattr("src.data.pipeline_graph.run_collection_jobs", _failed)

    assert collect_dbsec(tmp_path, today=DAY, now=_morning_now()) == 0

    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"collect_dbsec": "DEGRADED"}
    event = _json.loads((tmp_path / "ops/events/2026-10/2026-10-08.jsonl").read_text())
    assert "dbsec_closing_bar" in event["reason"]


def _dbsec_status_report(status: str, pending_left: int) -> SimpleNamespace:
    return SimpleNamespace(
        steps=(
            SimpleNamespace(job="dbsec_ticker_master", status="complete", done=1, pending_left=0, requests_used=1),
            SimpleNamespace(job="dbsec_daily_chart", status=status, done=1, pending_left=pending_left, requests_used=1),
        ),
    )


@pytest.mark.parametrize(
    ("status", "pending_left", "expected"),
    [
        ("complete", 0, "OK"),
        ("provider_unreachable", 3, "DEGRADED"),
        ("quota_blocked", 3, "DEGRADED"),
        ("provider_unstable", 3, "DEGRADED"),
        ("budget_exhausted", 3, "DEGRADED"),
        ("chunk_limit", 3, "DEGRADED"),
        ("failed", 0, "DEGRADED"),
        ("complete", 2, "DEGRADED"),
    ],
)
def test_collect_dbsec_outcome_status_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str, pending_left: int, expected: str,
) -> None:
    import json as _json

    from src.ops.audit import run_daily_audit
    from src.ops.jobs import collect_dbsec

    _trading(monkeypatch, True)
    monkeypatch.setattr(
        "src.data.pipeline_graph.run_collection_jobs", lambda *a, **k: _dbsec_status_report(status, pending_left),
    )

    assert collect_dbsec(tmp_path, today=DAY, now=_morning_now()) == 0

    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"collect_dbsec": expected}
    event = _json.loads((tmp_path / "ops/events/2026-10/2026-10-08.jsonl").read_text())
    chart = event["metrics"]["dbsec_daily_chart"]
    assert chart["status"] == status
    assert chart["pending_left"] == pending_left
    issues = run_daily_audit(tmp_path, today=DAY, now=_morning_now())["open_issues"]
    flagged = any(item["key"] == "collect_dbsec" and "ended" in item["text"] for item in issues)  # type: ignore[attr-defined,union-attr]
    assert flagged is (expected == "DEGRADED")


@pytest.mark.parametrize("error", [ConfigError("bad broker cfg"), HostBrokerDirNotSharedError("not shared")])
def test_collect_dbsec_config_error_is_hard_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception,
) -> None:
    from src.ops.jobs import collect_dbsec

    _trading(monkeypatch, True)

    def _raise(*a: object, **k: object) -> object:
        raise error

    def _swallowing_runner(ctx: object, *, dry_run: bool, emit: object, steps: tuple) -> SimpleNamespace:
        for _, step in steps:
            with contextlib.suppress(Exception):
                step(ctx, dry_run=dry_run, emit=emit)
        return _dbsec_status_report("failed", 0)

    monkeypatch.setattr("src.data.pipeline_graph.run_collection_jobs", _swallowing_runner)
    monkeypatch.setattr("src.data.pipeline_graph._default_collection_steps", lambda: (("dbsec_daily_chart", _raise),))

    assert collect_dbsec(tmp_path, today=DAY, now=_morning_now()) == 1
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"collect_dbsec": "DEGRADED"}


def test_collect_dbsec_exception_is_degraded_exit_1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import collect_dbsec

    _trading(monkeypatch, True)

    def _boom(ctx: object, *, dry_run: bool, emit: object, steps: tuple) -> SimpleNamespace:
        raise PITDataError("catalog unreadable")

    monkeypatch.setattr("src.data.pipeline_graph.run_collection_jobs", _boom)

    assert collect_dbsec(tmp_path, today=DAY, now=_morning_now()) == 1
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"collect_dbsec": "DEGRADED"}


def test_evening_and_krx_step_sets_exclude_dbsec() -> None:
    assert not (set(EVENING_COLLECT_STEPS) & {"dbsec_ticker_master", "dbsec_daily_chart", "dbsec_closing_bar"})
    assert not (set(KRX_COLLECT_STEPS) & {"dbsec_ticker_master", "dbsec_daily_chart", "dbsec_closing_bar"})


def test_collect_dbsec_cli_dispatches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import main

    _trading(monkeypatch, True)
    monkeypatch.setattr(
        "src.data.pipeline_graph.run_collection_jobs",
        lambda *a, **k: _dbsec_ok_report(("dbsec_ticker_master", "dbsec_daily_chart", "dbsec_closing_bar")),
    )

    assert main(["--data-root", str(tmp_path), "--date", "2026-10-08", "collect-dbsec"]) == 0
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"collect_dbsec": "OK"}


_S1 = date(2026, 10, 6)
_S2 = date(2026, 10, 7)
_RECONCILE_TICKERS = ("005930", "000660")


def _reconcile_bronze(tmp_path: Path) -> Path:
    bronze = tmp_path / "reconcile-bronze"
    (bronze / "catalog").mkdir(parents=True, exist_ok=True)
    return bronze


def _stage_dbsec_session(bronze: Path, session: date, tickers: tuple[str, ...]) -> dict[tuple[str, str], SimpleNamespace]:
    import json as _json

    from src.data.receipt_catalog import EvidenceStatus

    entries: dict[tuple[str, str], SimpleNamespace] = {}
    master = {"rows": [
        {"Iscd": ticker, "StndIscd": f"KR7{ticker}003", "KorIsnm": ticker,
         "MrktClsCode": "STK", "MrktClsName": "거래소"}
        for ticker in tickers
    ]}
    master_path = bronze / f"master-{session.isoformat()}.json"
    master_path.write_text(_json.dumps(master), encoding="utf-8")
    entries[("dbsec_ticker_master", session.isoformat())] = SimpleNamespace(
        status=EvidenceStatus.SUCCESS, payload_path=master_path,
    )
    for ticker in tickers:
        stamp = session.strftime("%Y%m%d")
        daily = {"rows": [{"Date": stamp, "Oprc": "100", "Hprc": "110", "Lprc": "90",
                           "Prpr": "105", "AcmlVol": "1000"}]}
        bar = {"rows": [{"Date": stamp, "Hour": "153000", "Oprc": "100", "Hprc": "110",
                         "Lprc": "90", "Prpr": "105", "CntgVol": "10"}]}
        daily_path = bronze / f"daily-{session.isoformat()}-{ticker}.json"
        bar_path = bronze / f"bar-{session.isoformat()}-{ticker}.json"
        daily_path.write_text(_json.dumps(daily), encoding="utf-8")
        bar_path.write_text(_json.dumps(bar), encoding="utf-8")
        entries[("dbsec_daily_chart", f"{session.isoformat()}:{ticker}")] = SimpleNamespace(
            status=EvidenceStatus.SUCCESS, payload_path=daily_path,
        )
        entries[("dbsec_closing_bar", f"{session.isoformat()}:{ticker}")] = SimpleNamespace(
            status=EvidenceStatus.SUCCESS, payload_path=bar_path,
        )
    return entries


def _stub_reconcile_sources(
    monkeypatch: pytest.MonkeyPatch, entries: dict[tuple[str, str], SimpleNamespace], silver: dict[str, object],
) -> None:
    import src.data.jobs.dbsec as dbsec_jobs
    from src.data.dataset_registry import DatasetRegistry
    from src.data.evidence_sources import KRX_DAILY_MARKET_SOURCE
    from src.data.receipt_catalog import EvidenceStatus, ReceiptCatalog

    for silver_iso in silver:
        entries[(KRX_DAILY_MARKET_SOURCE, silver_iso)] = SimpleNamespace(
            status=EvidenceStatus.SUCCESS, content_hash=_KRX_RECEIPT_HASH,
        )
    ordered = sorted({key[1].split(":")[0] for key in entries})
    monkeypatch.setattr(
        dbsec_jobs, "dbsec_final_sessions",
        lambda **kwargs: tuple(date.fromisoformat(day) for day in ordered),
    )
    monkeypatch.setattr(DatasetRegistry, "require", lambda self, kind: "daily_market_test")

    def _latest(self: object, *, source: str, natural_keys: set[str]) -> dict[str, SimpleNamespace]:
        return {key: entries[(source, key)] for key in natural_keys if (source, key) in entries}

    monkeypatch.setattr(ReceiptCatalog, "latest", _latest)
    monkeypatch.setattr(jobs, "_silver_session_frame", lambda root, dataset_id, session: silver.get(session.isoformat()))


_KRX_RECEIPT_HASH = "krx-receipt-hash"


def _reconcile_krx_frame() -> object:
    import polars as pl

    return pl.DataFrame(
        [
            {"ticker": ticker, "market": "KOSPI", "open": 100, "high": 110, "low": 90,
             "close": 105, "volume": 1000, "price_state": "tradable", "source_hash": _KRX_RECEIPT_HASH}
            for ticker in _RECONCILE_TICKERS
        ],
        schema={
            "ticker": pl.String, "market": pl.String, "open": pl.Int64, "high": pl.Int64,
            "low": pl.Int64, "close": pl.Int64, "volume": pl.Int64, "price_state": pl.String,
            "source_hash": pl.String,
        },
    )


def test_silver_session_frame_reads_partition_layouts(tmp_path: Path) -> None:
    import polars as pl

    frame = pl.DataFrame(
        [{"ticker": "005930", "close": 105}],
        schema={"ticker": pl.String, "close": pl.Int64},
    )
    direct = tmp_path / "silver" / "daily_market_test" / "session=2026-10-06"
    direct.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(direct / "part.parquet")

    assert jobs._silver_session_frame(tmp_path / "silver", "daily_market_test", _S1).equals(frame)
    assert jobs._silver_session_frame(tmp_path / "silver", "daily_market_test", _S2) is None
    assert jobs._silver_session_frame(tmp_path / "missing", "daily_market_test", _S1) is None

    corrupt = tmp_path / "silver" / "daily_market_test" / "session=2026-10-07"
    corrupt.mkdir(parents=True, exist_ok=True)
    (corrupt / "part.parquet").write_bytes(b"not a parquet file")
    with pytest.raises(PITDataError):
        jobs._silver_session_frame(tmp_path / "silver", "daily_market_test", _S2)


def _collect_dbsec_event(tmp_path: Path) -> dict[str, object]:
    target = tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl"
    events = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]
    return next(event for event in events if event["job"] == "collect_dbsec")


def _reconcile_root(tmp_path: Path) -> Path:
    from src.data.runtime import resolve_data_runtime

    return resolve_data_runtime(data_root=tmp_path).workspace.state_root / "dbsec_reconcile"


def test_collect_dbsec_reconciles_sessions_with_krx_silver_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.ops.jobs import collect_dbsec

    _trading(monkeypatch, True)
    monkeypatch.setattr(
        "src.data.pipeline_graph.run_collection_jobs",
        lambda *a, **k: _dbsec_ok_report(("dbsec_ticker_master", "dbsec_daily_chart", "dbsec_closing_bar")),
    )
    bronze = _reconcile_bronze(tmp_path)
    entries = {
        **_stage_dbsec_session(bronze, _S1, _RECONCILE_TICKERS),
        **_stage_dbsec_session(bronze, _S2, _RECONCILE_TICKERS),
    }
    _stub_reconcile_sources(monkeypatch, entries, {_S1.isoformat(): _reconcile_krx_frame()})

    assert collect_dbsec(tmp_path, today=DAY, now=_morning_now()) == 0

    root = _reconcile_root(tmp_path)
    assert sorted(path.name for path in root.glob("*.json")) == [f"{_S1.isoformat()}.json"]
    event = _collect_dbsec_event(tmp_path)
    assert event["outcome"] == "OK"
    (row,) = event["metrics"]["reconciled"]
    assert (row["session"], row["verdict"]) == (_S1.isoformat(), "pass")
    assert event["metrics"]["fallback_ready"] is False


def test_collect_dbsec_defers_session_with_unanswered_bar_units(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.ops.jobs import collect_dbsec

    _trading(monkeypatch, True)
    monkeypatch.setattr(
        "src.data.pipeline_graph.run_collection_jobs",
        lambda *a, **k: _dbsec_ok_report(("dbsec_ticker_master", "dbsec_daily_chart", "dbsec_closing_bar")),
    )
    bronze = _reconcile_bronze(tmp_path)
    entries = _stage_dbsec_session(bronze, _S1, _RECONCILE_TICKERS)
    del entries[("dbsec_closing_bar", f"{_S1.isoformat()}:{_RECONCILE_TICKERS[0]}")]
    _stub_reconcile_sources(monkeypatch, entries, {_S1.isoformat(): _reconcile_krx_frame()})

    assert collect_dbsec(tmp_path, today=DAY, now=_morning_now()) == 0

    root = _reconcile_root(tmp_path)
    assert not root.exists() or not any(root.glob("*.json"))
    assert _collect_dbsec_event(tmp_path)["metrics"]["reconciled"] == []


def test_collect_dbsec_does_not_rewrite_existing_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.data.dbsec_reconcile import write_reconciliation
    from src.ops.jobs import collect_dbsec

    _trading(monkeypatch, True)
    monkeypatch.setattr(
        "src.data.pipeline_graph.run_collection_jobs",
        lambda *a, **k: _dbsec_ok_report(("dbsec_ticker_master", "dbsec_daily_chart", "dbsec_closing_bar")),
    )
    bronze = _reconcile_bronze(tmp_path)
    entries = _stage_dbsec_session(bronze, _S1, _RECONCILE_TICKERS)
    _stub_reconcile_sources(monkeypatch, entries, {_S1.isoformat(): _reconcile_krx_frame()})
    root = _reconcile_root(tmp_path)
    root.mkdir(parents=True, exist_ok=True)
    sentinel = root / f"{_S1.isoformat()}.json"
    sentinel.write_text('{"sentinel": true}\n', encoding="utf-8")
    before = (sentinel.stat().st_mtime_ns, sentinel.read_bytes())

    assert collect_dbsec(tmp_path, today=DAY, now=_morning_now()) == 0

    assert (sentinel.stat().st_mtime_ns, sentinel.read_bytes()) == before
    assert write_reconciliation is not None


def test_collect_dbsec_reconcile_failure_degrades_without_failing_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.data.dbsec_reconcile as reconcile
    from src.ops.jobs import collect_dbsec

    _trading(monkeypatch, True)
    monkeypatch.setattr(
        "src.data.pipeline_graph.run_collection_jobs",
        lambda *a, **k: _dbsec_ok_report(("dbsec_ticker_master", "dbsec_daily_chart", "dbsec_closing_bar")),
    )
    bronze = _reconcile_bronze(tmp_path)
    entries = _stage_dbsec_session(bronze, _S1, _RECONCILE_TICKERS)
    _stub_reconcile_sources(monkeypatch, entries, {_S1.isoformat(): _reconcile_krx_frame()})

    def _boom(**kwargs: object) -> object:
        raise RuntimeError("silver unreadable")

    monkeypatch.setattr(reconcile, "reconcile_session", _boom)

    assert collect_dbsec(tmp_path, today=DAY, now=_morning_now()) == 0

    event = _collect_dbsec_event(tmp_path)
    assert event["outcome"] == "DEGRADED"
    assert event["reason"] == "reconcile:RuntimeError"
    root = _reconcile_root(tmp_path)
    assert not root.exists() or not any(root.iterdir())
    assert entries[("dbsec_ticker_master", _S1.isoformat())].payload_path.is_file()


def test_morning_build_never_reads_dbsec_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.data.dbsec_reconcile as reconcile

    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    bronze = _reconcile_bronze(tmp_path)
    _stage_dbsec_session(bronze, date(2026, 10, 7), _RECONCILE_TICKERS)
    monkeypatch.setattr(jobs, "_previous_session", lambda day: date(2026, 10, 7))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: False)
    clock = _Clock(datetime(2026, 10, 8, 8, 38, tzinfo=KRX_TZ))

    def _forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError("morning must not read DBSEC evidence")

    monkeypatch.setattr(reconcile, "load_dbsec_session_rows", _forbidden)

    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == jobs.DEFERRED_EXIT
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"morning": "NO_DECISION"}
    target = tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl"
    morning_event = next(
        json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()
        if json.loads(line)["job"] == "morning"
    )
    assert morning_event["reason"] == "krx_absent_at_deadline"


def test_morning_records_stale_investor_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.data.investor_flow_freshness import FlowFreshness, StaleInvestorFlowError

    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    calls: list[str] = []
    monkeypatch.setattr(jobs, "_previous_session", lambda day: date(2026, 10, 7))
    monkeypatch.setattr(jobs, "_build_all", lambda root, **kwargs: calls.append("build"))
    freshness = (FlowFreshness(date(2026, 10, 7), 100, 90, 10, 10, 0.10),)

    def _stale(root: Path, **kwargs: object) -> list[str]:
        raise StaleInvestorFlowError(freshness)

    monkeypatch.setattr(jobs, "_decide_phase", _stale)
    monkeypatch.setattr(jobs, "_shadow_phase", lambda root, **kwargs: calls.append("shadow"))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 1
    assert "shadow" not in calls
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"morning": "NO_DECISION"}
    target = tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl"
    morning_event = next(
        json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()
        if json.loads(line)["job"] == "morning"
    )
    assert morning_event["reason"] == "stale_investor_flow"
    assert morning_event["metrics"]["flow_freshness"] == [
        {
            "source_session": "2026-10-07",
            "required_cells": 100,
            "present_cells": 90,
            "late_cells": 10,
            "missing_cells": 10,
            "missing_fraction": 0.10,
        }
    ]


def _raiser(error: BaseException):  # type: ignore[no-untyped-def]
    def _raise(*args: object, **kwargs: object) -> None:
        raise error

    return _raise


_RELAY_SUMMARIES: list[dict[str, object]] = [
    {"job": "kind_notice_search", "status": "complete", "imported": 3, "unchanged": 0, "rejected": 0,
     "pending_left": 0, "fetched_at": "2026-10-07T12:00:00+00:00"},
    {"job": "kind_notice_documents", "status": "complete", "imported": 1, "unchanged": 0, "rejected": 0,
     "pending_left": 0, "fetched_at": "2026-10-07T12:00:00+00:00"},
]


def test_morning_imports_relay_after_wait_before_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert MORNING_RELAY_JOBS == ("kind_notice_search", "kind_notice_documents")
    calls: list[str] = []
    _morning_stubs(monkeypatch, calls, datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))
    monkeypatch.setattr(
        jobs, "_wait_for_krx",
        lambda *a, **k: calls.append("wait") or jobs.KrxWait(True, 1, 0, None, False),
    )
    seen: dict[str, datetime] = {}
    clock = _Clock(_morning_now())

    def relay(root: Path, *, now: datetime) -> list[dict[str, object]]:
        calls.append("relay")
        seen["now"] = now
        clock.sleep(1)
        return []

    def build(root: Path, *, decision_time: datetime) -> None:
        calls.append("build")
        seen["decision_time"] = decision_time

    monkeypatch.setattr(jobs, "_import_kind_relay", relay)
    monkeypatch.setattr(jobs, "_build_all", build)
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 0
    assert calls == ["wait", "relay", "build", "decide", "shadow"]
    assert seen["now"] < seen["decision_time"]
    assert seen["decision_time"] < datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ)


def test_morning_absent_krx_skips_relay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    _morning_stubs(monkeypatch, calls, _morning_now())
    monkeypatch.setattr(jobs, "_wait_for_krx", lambda *a, **k: jobs.KrxWait(False, 1, 0, None, False))
    monkeypatch.setattr(jobs, "_import_kind_relay", _raiser(AssertionError("relay must not run without KRX bars")))
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == jobs.DEFERRED_EXIT
    event = json.loads((tmp_path / "ops/events/2026-10/2026-10-08.jsonl").read_text())
    assert event["outcome"] == "NO_DECISION"
    assert event["reason"] == "krx_absent_at_deadline"
    assert "kind_relay" not in event["metrics"]


@pytest.mark.parametrize("status", ["relay_absent", "relay_rejected", "relay_partial", "failed"])
def test_relay_status_never_changes_morning_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str,
) -> None:
    summaries = [{**_RELAY_SUMMARIES[0], "status": status}]
    calls: list[str] = []
    _morning_stubs(monkeypatch, calls, datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)
    monkeypatch.setattr(jobs, "_import_kind_relay", lambda root, *, now: [dict(item) for item in summaries])
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 0
    event = json.loads((tmp_path / "ops/events/2026-10/2026-10-08.jsonl").read_text())
    assert event["outcome"] == "OK"
    assert event["metrics"]["kind_relay"] == summaries
    assert isinstance(event["metrics"]["relay_s"], float)


@pytest.mark.parametrize("mode", ["ok", "late", "pit", "error", "shadow", "stale"])
def test_relay_metrics_ride_every_post_import_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    from src.data.investor_flow_freshness import FlowFreshness, StaleInvestorFlowError

    seal = datetime(2026, 10, 8, 9 if mode == "late" else 8, 31, tzinfo=KRX_TZ)
    calls: list[str] = []
    _morning_stubs(monkeypatch, calls, seal)
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)
    monkeypatch.setattr(jobs, "_import_kind_relay", lambda root, *, now: [dict(item) for item in _RELAY_SUMMARIES])
    if mode == "pit":
        monkeypatch.setattr(jobs, "_build_all", _raiser(PITDataError("cash return is missing")))
    elif mode == "error":
        monkeypatch.setattr(jobs, "_build_all", _raiser(RuntimeError("scorer missing")))
    elif mode == "shadow":
        monkeypatch.setattr(jobs, "_shadow_phase", _raiser(PITDataError("shadow changed")))
    elif mode == "stale":
        freshness = (FlowFreshness(date(2026, 10, 7), 10, 9, 1, 1, 0.1),)
        monkeypatch.setattr(jobs, "_decide_phase", _raiser(StaleInvestorFlowError(freshness)))
    clock = _Clock(_morning_now())
    exit_code = morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep)
    event = json.loads((tmp_path / "ops/events/2026-10/2026-10-08.jsonl").read_text())
    assert event["metrics"]["kind_relay"] == _RELAY_SUMMARIES
    if mode == "ok":
        assert (exit_code, event["outcome"]) == (0, "OK")
    else:
        assert exit_code == 1
    if mode == "late":
        assert event["outcome"] == "DEGRADED"
        assert event["reason"] == "late_seal"
        assert isinstance(event["metrics"]["relay_s"], float)


@pytest.mark.parametrize("transport", [None, "direct"])
def test_relay_helper_is_file_only_under_direct_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, transport: str | None,
) -> None:
    import src.data.kind_relay_import as importer
    import src.data.pipeline_graph as graph

    if transport is None:
        monkeypatch.delenv("KSE_KIND_TRANSPORT", raising=False)
    else:
        monkeypatch.setenv("KSE_KIND_TRANSPORT", transport)
    calls: list[dict[str, object]] = []
    fetched = datetime(2026, 10, 7, 12, 0, tzinfo=UTC)

    def spy(**kwargs: object) -> SimpleNamespace:
        calls.append(kwargs)
        return SimpleNamespace(job=kwargs["job"], status="complete", imported=1, unchanged=0,
                               rejected=0, pending_left=0, fetched_at=fetched)

    monkeypatch.setattr(importer, "import_relay_bundle", spy)
    monkeypatch.setattr(
        "src.integrations.krx.kind.build_scoped_kind_client", _raiser(AssertionError("no KIND client"))
    )
    monkeypatch.setattr(graph, "_run_kind_collection_step", _raiser(AssertionError("no collection step")))

    now = datetime(2026, 10, 8, 0, 30, tzinfo=KRX_TZ)
    summaries = jobs._import_kind_relay(tmp_path, now=now)

    assert [call["job"] for call in calls] == ["kind_notice_search", "kind_notice_documents"]
    assert all(call["dry_run"] is False and call["now"] == now for call in calls)
    assert all(call["now"].utcoffset() == timedelta(0) for call in calls)
    assert [item["job"] for item in summaries] == ["kind_notice_search", "kind_notice_documents"]
    assert all(item["fetched_at"] == "2026-10-07T12:00:00+00:00" for item in summaries)


def test_relay_helper_isolates_job_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.data.kind_relay_import as importer

    invoked: list[str] = []

    def spy(**kwargs: object) -> SimpleNamespace:
        invoked.append(str(kwargs["job"]))
        if kwargs["job"] == "kind_notice_search":
            raise OSError("inbox unreadable")
        return SimpleNamespace(job=kwargs["job"], status="complete", imported=0, unchanged=0,
                               rejected=0, pending_left=0, fetched_at=None)

    monkeypatch.setattr(importer, "import_relay_bundle", spy)
    summaries = jobs._import_kind_relay(tmp_path, now=_morning_now())
    assert invoked == ["kind_notice_search", "kind_notice_documents"]
    assert [item["status"] for item in summaries] == ["failed", "complete"]
    assert (summaries[0]["imported"], summaries[0]["rejected"], summaries[0]["fetched_at"]) == (0, 0, None)


@pytest.mark.parametrize("target", ["src.data.runtime.resolve_data_runtime", "src.config.load_provider_policy"])
def test_relay_helper_resolution_failure_yields_two_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, target: str,
) -> None:
    monkeypatch.setattr(target, _raiser(PITDataError("configuration unavailable")))
    summaries = jobs._import_kind_relay(tmp_path, now=_morning_now())
    assert [item["job"] for item in summaries] == ["kind_notice_search", "kind_notice_documents"]
    assert [item["status"] for item in summaries] == ["failed", "failed"]
    assert all(item["imported"] == 0 and item["fetched_at"] is None for item in summaries)
    assert all(item[key] == 0 for item in summaries for key in ("unchanged", "rejected", "pending_left"))
    for job in MORNING_RELAY_JOBS:
        assert f"[DATA] stage=relay_import job={job} status=failed error=PITDataError" in caplog.text


def _late_stubs(monkeypatch: pytest.MonkeyPatch, sealed_at: datetime | None) -> list[str]:
    calls: list[str] = []
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    monkeypatch.setattr(jobs, "_previous_session", lambda day: date(2026, 10, 7))
    monkeypatch.setattr(jobs, "_build_all", lambda root, **kwargs: calls.append("build"))
    monkeypatch.setattr(jobs, "_decide_phase", lambda root, **kwargs: calls.append("decide") or ["2026-10-07"])
    monkeypatch.setattr(jobs, "_shadow_phase", lambda root, **kwargs: calls.append("shadow"))
    def _sealed(decisions: object, execution: object) -> datetime | None:
        return sealed_at if "decide" in calls else None

    monkeypatch.setattr(jobs, "_sealed_at_for", _sealed)
    return calls


def _late_stubs_sealed(monkeypatch: pytest.MonkeyPatch, sealed_at: datetime) -> list[str]:
    calls: list[str] = []
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    monkeypatch.setattr(jobs, "_previous_session", lambda day: date(2026, 10, 7))
    monkeypatch.setattr(jobs, "_build_all", lambda root, **kwargs: calls.append("build"))
    monkeypatch.setattr(jobs, "_decide_phase", lambda root, **kwargs: calls.append("decide") or ["2026-10-07"])
    monkeypatch.setattr(jobs, "_shadow_phase", lambda root, **kwargs: calls.append("shadow"))
    monkeypatch.setattr(jobs, "_sealed_at_for", lambda decisions, execution: sealed_at)
    return calls


def test_poll_exception_retried_until_present(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import morning

    calls: list[str] = []
    _morning_stubs(monkeypatch, calls, datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))
    polls = iter([RuntimeError("x"), PITDataError("y"), True])

    def _poll(*a: object, **k: object) -> bool:
        value = next(polls)
        if isinstance(value, Exception):
            raise value
        return bool(value)

    monkeypatch.setattr(jobs, "_poll_krx_once", _poll)
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 0
    assert clock.sleeps == [60.0, 60.0]
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"morning": "OK"}


def test_poll_exception_until_deadline_records_last_class(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import morning

    _morning_stubs(monkeypatch, [], datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))

    def _fail(*a: object, **k: object) -> bool:
        raise PITDataError("token=x")

    monkeypatch.setattr(jobs, "_poll_krx_once", _fail)
    clock = _Clock(datetime(2026, 10, 8, 8, 32, tzinfo=KRX_TZ))
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 1
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text())
    assert event["outcome"] == "NO_DECISION"
    assert event["reason"] == "krx_poll_error_at_deadline:PITDataError"
    assert event["metrics"]["poll_errors"] >= 2
    assert event["metrics"]["last_poll_error"] == "PITDataError"
    assert "token=x" not in (tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text()


def test_earlier_poll_error_then_clean_absence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import morning

    _morning_stubs(monkeypatch, [], datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))
    answers: list[object] = [RuntimeError("boom"), False]

    def _poll(*a: object, **k: object) -> bool:
        if answers:
            value = answers.pop(0)
            if isinstance(value, Exception):
                raise value
            return bool(value)
        return False

    monkeypatch.setattr(jobs, "_poll_krx_once", _poll)
    clock = _Clock(datetime(2026, 10, 8, 8, 38, tzinfo=KRX_TZ))
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == jobs.DEFERRED_EXIT
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text())
    assert event["reason"] == "krx_absent_at_deadline"
    assert event["metrics"]["poll_errors"] == 1
    assert event["metrics"]["last_poll_error"] == "RuntimeError"


@pytest.mark.parametrize(("hour", "minute", "reason"), [(8, 40, "krx_absent_at_deadline"), (9, 0, "decision_deadline")])
def test_post_cutoff_start_does_not_poll(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hour, minute, reason) -> None:
    from src.ops.jobs import morning

    _morning_stubs(monkeypatch, [], datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))
    spy: list[str] = []
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: spy.append("poll") or False)
    clock = _Clock(datetime(2026, 10, 8, hour, minute, tzinfo=KRX_TZ))
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == jobs.DEFERRED_EXIT
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text())
    assert event["reason"] == reason
    assert event["metrics"]["polls"] == 0
    assert spy == []


def test_poll_keyboard_interrupt_propagates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    deadline = datetime(2026, 10, 8, 8, 55, tzinfo=KRX_TZ)

    def _poll(*a: object, **k: object) -> bool:
        raise KeyboardInterrupt

    monkeypatch.setattr(jobs, "_poll_krx_once", _poll)
    clock = _Clock(_morning_now())
    with pytest.raises(KeyboardInterrupt):
        jobs._wait_for_krx(tmp_path, DAY, now=clock.now, sleep=clock.sleep, deadline=deadline)


@pytest.mark.parametrize("source", ["clock", "sleep"])
def test_wait_does_not_retry_clock_or_sleep_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str,
) -> None:
    clock = _Clock(_morning_now())
    polls: list[str] = []
    clock_calls = 0

    def now() -> datetime:
        nonlocal clock_calls
        clock_calls += 1
        if source == "clock" and clock_calls == 2:
            raise RuntimeError("clock failed")
        return clock.now()

    def sleep(seconds: float) -> None:
        raise RuntimeError("sleep failed")

    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: polls.append("poll") or False)
    with pytest.raises(RuntimeError, match=f"{source} failed"):
        jobs._wait_for_krx(
            tmp_path, DAY, now=now, sleep=sleep,
            deadline=datetime(2026, 10, 8, 8, 55, tzinfo=KRX_TZ),
        )
    assert polls == ([] if source == "clock" else ["poll"])


def test_wait_result_shape(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    deadline = datetime(2026, 10, 8, 8, 55, tzinfo=KRX_TZ)
    answers = iter([False, True])
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: next(answers))
    clock = _Clock(_morning_now())
    result = jobs._wait_for_krx(tmp_path, DAY, now=clock.now, sleep=clock.sleep, deadline=deadline)
    assert result.present is True
    assert (result.polls, result.poll_errors, result.last_error, result.last_poll_raised) == (2, 0, None, False)
    assert clock.sleeps == [60.0]


def test_morning_holds_lock_for_whole_body(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.guards import exclusive_run_lock
    from src.ops.jobs import MORNING_LOCK_RELPATH, morning

    _morning_stubs(monkeypatch, [], datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)
    with exclusive_run_lock(tmp_path / MORNING_LOCK_RELPATH):
        clock = _Clock(_morning_now())
        assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 1
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text())
    assert (event["outcome"], event["reason"]) == ("DEGRADED", "morning_lock_held")


def test_morning_releases_lock_on_every_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.guards import exclusive_run_lock
    from src.ops.jobs import MORNING_LOCK_RELPATH, morning

    _morning_stubs(monkeypatch, [], datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 0
    with exclusive_run_lock(tmp_path / MORNING_LOCK_RELPATH) as held:
        assert held is True


def test_non_trading_day_takes_no_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import MORNING_LOCK_RELPATH, morning, morning_late

    _trading(monkeypatch, False)
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 0
    assert morning_late(tmp_path, today=DAY, now=clock.now) == 0
    assert not (tmp_path / MORNING_LOCK_RELPATH).exists()


def test_morning_late_seals_when_nothing_sealed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import morning_late

    calls = _late_stubs(monkeypatch, datetime(2026, 10, 8, 8, 33, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: calls.append("poll") or True)
    monkeypatch.setattr(jobs, "_import_kind_relay", lambda *a, **k: calls.append("relay") or [])
    jobs._record(tmp_path, "morning", "NO_DECISION", DAY, _morning_now(), reason="krx_absent_at_deadline")
    now = datetime(2026, 10, 8, 8, 32, tzinfo=KRX_TZ)
    assert morning_late(tmp_path, today=DAY, now=lambda: now) == 0
    assert calls == ["poll", "relay", "build", "decide", "shadow"]
    events = [json.loads(line) for line in (tmp_path / "ops/events/2026-10/2026-10-08.jsonl").read_text().splitlines()]
    event = events[-1]
    assert events[0]["outcome"] == "NO_DECISION"
    assert event["job"] == "morning_late"
    assert (event["outcome"], event["reason"]) == ("DEGRADED", "late_seal")
    assert event["metrics"]["late"] is True
    assert event["metrics"]["sealed_before_open"] is True
    assert event["metrics"]["sealed_at"] == "2026-10-08T08:33:00+09:00"
    assert event["metrics"]["rerun_of"] == "NO_DECISION"


def test_morning_late_sealed_before_open_still_late_seal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import morning_late

    _late_stubs(monkeypatch, datetime(2026, 10, 8, 8, 33, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)
    now = datetime(2026, 10, 8, 8, 32, tzinfo=KRX_TZ)
    assert morning_late(tmp_path, today=DAY, now=lambda: now) == 0
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text())
    assert (event["outcome"], event["reason"]) == ("DEGRADED", "late_seal")
    assert event["metrics"]["sealed_before_open"] is True


def test_morning_late_never_records_ok(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import morning_late

    _late_stubs(monkeypatch, datetime(2026, 10, 8, 8, 33, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)
    now = datetime(2026, 10, 8, 8, 32, tzinfo=KRX_TZ)
    assert morning_late(tmp_path, today=DAY, now=lambda: now) == 0
    events = (tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text()
    assert '"morning_late"' in events
    for line in events.splitlines():
        assert json.loads(line)["outcome"] != "OK"


def test_morning_late_already_sealed_is_noop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import morning_late

    calls = _late_stubs_sealed(monkeypatch, datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_poll_krx_once", _raiser(AssertionError("poll must not run")))
    monkeypatch.setattr(jobs, "_build_all", _raiser(AssertionError("build must not run")))
    now = datetime(2026, 10, 8, 10, 57, tzinfo=KRX_TZ)
    assert morning_late(tmp_path, today=DAY, now=lambda: now) == 0
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text())
    assert (event["outcome"], event["reason"]) == ("SKIPPED", "already_sealed")
    assert calls == []


def test_morning_late_refuses_while_morning_holds_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.guards import exclusive_run_lock
    from src.ops.jobs import MORNING_LOCK_RELPATH, morning_late

    _late_stubs(monkeypatch, None)
    with exclusive_run_lock(tmp_path / MORNING_LOCK_RELPATH):
        now = datetime(2026, 10, 8, 10, 57, tzinfo=KRX_TZ)
        assert morning_late(tmp_path, today=DAY, now=lambda: now) == 1
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text())
    assert (event["outcome"], event["reason"]) == ("DEGRADED", "morning_lock_held")


def test_morning_late_respects_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import morning_late

    _late_stubs(monkeypatch, datetime(2026, 10, 8, 10, 58, tzinfo=KRX_TZ))
    seen: list[str] = []
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: seen.append("poll") or True)
    now = datetime(2026, 10, 8, 10, 57, tzinfo=KRX_TZ)
    assert morning_late(tmp_path, today=DAY, now=lambda: now) == jobs.DEFERRED_EXIT
    event = json.loads((tmp_path / "ops/events/2026-10/2026-10-08.jsonl").read_text())
    assert (event["outcome"], event["reason"]) == ("NO_DECISION", "decision_deadline")
    assert seen == []


def test_morning_late_krx_absent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import morning_late

    calls = _late_stubs(monkeypatch, None)
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: False)
    now = datetime(2026, 10, 8, 8, 32, tzinfo=KRX_TZ)
    assert morning_late(tmp_path, today=DAY, now=lambda: now) == jobs.DEFERRED_EXIT
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text())
    assert (event["outcome"], event["reason"]) == ("NO_DECISION", "krx_absent_late")
    assert "decide" not in calls


@pytest.mark.parametrize(("error", "outcome"), [(PITDataError("x"), "NO_DECISION"), (RuntimeError("y"), "DEGRADED")])
def test_morning_late_poll_exception_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception, outcome: str,
) -> None:
    from src.ops.jobs import morning_late

    _late_stubs(monkeypatch, None)
    monkeypatch.setattr(jobs, "_poll_krx_once", _raiser(error))
    now = datetime(2026, 10, 8, 8, 32, tzinfo=KRX_TZ)
    assert morning_late(tmp_path, today=DAY, now=lambda: now) == 1
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text())
    assert (event["outcome"], event["reason"]) == (outcome, type(error).__name__)


def test_morning_late_build_structural_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import morning_late

    calls = _late_stubs(monkeypatch, None)
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)
    monkeypatch.setattr(jobs, "_build_all", _raiser(PITDataError("cash missing")))
    monkeypatch.setattr(jobs, "_shadow_phase", _raiser(AssertionError("shadow must not run")))
    now = datetime(2026, 10, 8, 8, 32, tzinfo=KRX_TZ)
    assert morning_late(tmp_path, today=DAY, now=lambda: now) == 1
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text())
    assert (event["outcome"], event["reason"]) == ("NO_DECISION", "PITDataError")
    assert "shadow" not in calls


def test_morning_late_stale_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.data.investor_flow_freshness import FlowFreshness, StaleInvestorFlowError
    from src.ops.jobs import morning_late

    _late_stubs(monkeypatch, None)
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)
    freshness = (FlowFreshness(date(2026, 10, 7), 10, 9, 1, 1, 0.1),)
    monkeypatch.setattr(jobs, "_decide_phase", _raiser(StaleInvestorFlowError(freshness)))
    now = datetime(2026, 10, 8, 8, 32, tzinfo=KRX_TZ)
    assert morning_late(tmp_path, today=DAY, now=lambda: now) == 1
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text())
    assert (event["outcome"], event["reason"]) == ("NO_DECISION", "stale_investor_flow")


def test_morning_late_shadow_failure_after_seal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import morning_late

    _late_stubs(monkeypatch, datetime(2026, 10, 8, 8, 33, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)
    monkeypatch.setattr(jobs, "_shadow_phase", _raiser(PITDataError("shadow changed")))
    now = datetime(2026, 10, 8, 8, 32, tzinfo=KRX_TZ)
    assert morning_late(tmp_path, today=DAY, now=lambda: now) == 1
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text())
    assert (event["outcome"], event["reason"]) == ("DEGRADED", "PITDataError")


def test_morning_late_no_backdating_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import morning_late

    _late_stubs(monkeypatch, datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)
    now = datetime(2026, 10, 8, 8, 32, tzinfo=KRX_TZ)
    assert morning_late(tmp_path, today=DAY, now=lambda: now) == 1
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text())
    assert (event["outcome"], event["reason"]) == ("DEGRADED", "sealed_at_before_start")


def test_morning_late_date_mismatch_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import MORNING_LOCK_RELPATH, morning_late

    _late_stubs(monkeypatch, None)
    monkeypatch.setattr(jobs, "_poll_krx_once", _raiser(AssertionError("no phase")))
    now = datetime(2026, 10, 9, 10, 57, tzinfo=KRX_TZ)
    assert morning_late(tmp_path, today=DAY, now=lambda: now) == 1
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text())
    assert (event["outcome"], event["reason"]) == ("DEGRADED", "date_not_current")
    assert not (tmp_path / MORNING_LOCK_RELPATH).exists()


def test_morning_late_broken_chain_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import morning_late

    _late_stubs(monkeypatch, None)
    monkeypatch.setattr(jobs, "_sealed_at_for", _raiser(ValueError("broken")))
    monkeypatch.setattr(jobs, "_poll_krx_once", _raiser(AssertionError("no poll")))
    now = datetime(2026, 10, 8, 10, 57, tzinfo=KRX_TZ)
    assert morning_late(tmp_path, today=DAY, now=lambda: now) == 1
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text())
    assert (event["outcome"], event["reason"]) == ("DEGRADED", "ValueError")


def test_morning_late_headroom_refused_releases_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.guards import exclusive_run_lock
    from src.ops.jobs import MORNING_LOCK_RELPATH, morning_late

    _late_stubs(monkeypatch, None)
    monkeypatch.setattr(jobs, "_guard_headroom", lambda root: GuardRefused("low memory"))
    now = datetime(2026, 10, 8, 10, 57, tzinfo=KRX_TZ)
    assert morning_late(tmp_path, today=DAY, now=lambda: now) == 1
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text())
    assert event["outcome"] == "DEGRADED"
    with exclusive_run_lock(tmp_path / MORNING_LOCK_RELPATH) as held:
        assert held is True


def test_morning_late_second_invocation_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import morning_late

    calls = _late_stubs(monkeypatch, datetime(2026, 10, 8, 8, 33, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)
    now = datetime(2026, 10, 8, 8, 32, tzinfo=KRX_TZ)
    assert morning_late(tmp_path, today=DAY, now=lambda: now) == 0
    first = len(calls)
    assert morning_late(tmp_path, today=DAY, now=lambda: now) == 0
    events = [
        json.loads(line)
        for line in (tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text().splitlines()
    ]
    assert events[-1]["reason"] == "already_sealed"
    assert len(calls) == first


def test_morning_late_generic_seal_error_is_degraded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import morning_late

    _late_stubs(monkeypatch, None)
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)
    monkeypatch.setattr(jobs, "_build_all", _raiser(RuntimeError("scorer missing")))
    now = datetime(2026, 10, 8, 8, 32, tzinfo=KRX_TZ)
    assert morning_late(tmp_path, today=DAY, now=lambda: now) == 1
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text())
    assert (event["outcome"], event["reason"]) == ("DEGRADED", "RuntimeError")


def test_morning_late_missing_seal_after_decide(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import morning_late

    _late_stubs(monkeypatch, None)
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)
    now = datetime(2026, 10, 8, 8, 32, tzinfo=KRX_TZ)
    assert morning_late(tmp_path, today=DAY, now=lambda: now) == 1
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text())
    assert (event["outcome"], event["reason"]) == ("NO_DECISION", "PITDataError")


@pytest.mark.parametrize(("error", "outcome"), [(PITDataError("x"), "NO_DECISION"), (RuntimeError("y"), "DEGRADED")])
def test_morning_wait_wrapper_error_mapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception, outcome: str,
) -> None:
    from src.ops.jobs import morning

    _morning_stubs(monkeypatch, [], datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_wait_for_krx", _raiser(error))
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 1
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text())
    assert (event["outcome"], event["reason"]) == (outcome, type(error).__name__)


def test_morning_late_previous_session_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import morning_late

    _late_stubs(monkeypatch, None)

    def _no_prev(day: date) -> date:
        raise PITDataError("no session before")

    monkeypatch.setattr(jobs, "_previous_session", _no_prev)
    now = datetime(2026, 10, 8, 10, 57, tzinfo=KRX_TZ)
    assert morning_late(tmp_path, today=DAY, now=lambda: now) == 1
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text())
    assert (event["outcome"], event["reason"]) == ("DEGRADED", "PITDataError")


def test_morning_late_rerun_of_read_error_still_seals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops import run_outcome
    from src.ops.jobs import morning_late

    _late_stubs(monkeypatch, datetime(2026, 10, 8, 8, 33, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)
    monkeypatch.setattr(run_outcome, "load_run_outcomes", _raiser(OSError("unreadable")))
    now = datetime(2026, 10, 8, 8, 32, tzinfo=KRX_TZ)
    assert morning_late(tmp_path, today=DAY, now=lambda: now) == 0
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text())
    assert (event["outcome"], event["reason"]) == ("DEGRADED", "late_seal")
    assert event["metrics"]["rerun_of"] is None


def test_backup_survives_lock_fault_without_pruning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _backup_push_ok(monkeypatch, {"silver": {}, "gold": {}})
    calls = _dataset_prune_calls(monkeypatch)

    @contextlib.contextmanager
    def _broken_lock(path: Path):  # type: ignore[no-untyped-def]
        raise OSError("lock file unavailable")
        yield  # pragma: no cover

    monkeypatch.setattr(jobs, "exclusive_run_lock", _broken_lock)
    assert backup(tmp_path, now=_morning_now()) == 0
    assert calls == []
    event = _last_event(tmp_path)
    assert event["outcome"] == "OK"
    assert event["metrics"]["prune_error"] == "OSError"


def test_audit_reads_registry_path_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _alert_sender(monkeypatch, None)
    seen: list[object] = []

    def fake_audit(root: Path, **kwargs: object) -> dict[str, object]:
        seen.append(kwargs["registry_path"])
        return {"severity": "OK", "open_issues": []}

    monkeypatch.setattr(jobs, "run_daily_audit", fake_audit)
    monkeypatch.setenv("KSE_CREDENTIAL_REGISTRY", "/run/credential-registry.toml")
    assert audit(tmp_path, today=DAY, now=_morning_now()) == 0
    monkeypatch.setenv("KSE_CREDENTIAL_REGISTRY", "")
    assert audit(tmp_path, today=DAY, now=_morning_now()) == 0
    monkeypatch.delenv("KSE_CREDENTIAL_REGISTRY")
    assert audit(tmp_path, today=DAY, now=_morning_now()) == 0
    assert seen == [Path("/run/credential-registry.toml"), None, None]


def _audit_with_issues(monkeypatch: pytest.MonkeyPatch, issues: list[dict[str, str]]) -> None:
    def fake_audit(root: Path, **kwargs: object) -> dict[str, object]:
        return {"severity": "WARNING", "day_kind": "trading", "open_issues": issues}

    monkeypatch.setattr(jobs, "run_daily_audit", fake_audit)
    monkeypatch.delenv("KSE_CREDENTIAL_REGISTRY", raising=False)


_NOTICE = {"key": "credential_expiry_notice", "text": "KRX_OPENAPI_KEY d30 2026-12-19"}


def test_notice_issue_is_mailed_once_per_day(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.alert_policy import load_open_incidents

    sender = _AlertRecorder()
    _alert_sender(monkeypatch, sender)
    _audit_with_issues(monkeypatch, [_NOTICE])
    assert audit(tmp_path, today=DAY, now=_morning_now()) == 0
    assert audit(tmp_path, today=DAY, now=_morning_now()) == 0
    assert len(sender.calls) == 1
    subject, body = sender.calls[0]
    assert subject.startswith("[알림][kse]")
    assert body.splitlines()[0] == "무슨 일: KRX_OPENAPI_KEY d30 2026-12-19"
    assert load_open_incidents(tmp_path) == {}


def test_notice_body_survives_redaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sender = _AlertRecorder()
    monkeypatch.setattr(jobs, "_alert_sender", lambda: (sender, frozenset({"sekret-value-123"})))
    _audit_with_issues(monkeypatch, [_NOTICE])
    assert audit(tmp_path, today=DAY, now=_morning_now()) == 0
    assert len(sender.calls) == 1
    _, body = sender.calls[0]
    assert "d30" in body
    assert "2026-12-19" in body
    assert "***" not in body


def test_registry_problem_is_mailed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sender = _AlertRecorder()
    _alert_sender(monkeypatch, sender)
    _audit_with_issues(monkeypatch, [{"key": "credential_registry", "text": "registry unreadable: OSError"}])
    assert audit(tmp_path, today=DAY, now=_morning_now()) == 0
    assert [subject for subject, _ in sender.calls] == ["[알림][kse] 자격증명 등록부 확인 필요"]


def test_no_credential_issue_no_notice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sender = _AlertRecorder()
    _alert_sender(monkeypatch, sender)
    _audit_with_issues(monkeypatch, [{"key": "stale_something", "text": "x"}])
    assert audit(tmp_path, today=DAY, now=_morning_now()) == 0
    assert sender.calls == []


def test_notice_dispatch_failure_is_swallowed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.ops.alerts as alerts

    _alert_sender(monkeypatch, _AlertRecorder())
    _audit_with_issues(monkeypatch, [_NOTICE])

    def broken(*args: object, **kwargs: object) -> None:
        raise OSError("disk gone")

    monkeypatch.setattr(alerts, "dispatch", broken)
    assert audit(tmp_path, today=DAY, now=_morning_now()) == 0


class _FailingSender:
    def send(self, subject: str, body: str) -> None:
        raise RuntimeError("smtp exploded")


def _open_seal_incidents(root: Path, *kinds: str) -> None:
    from src.ops.alert_policy import IncidentKind, save_open_incidents

    save_open_incidents(root, {IncidentKind(kind): "2026-10-07" for kind in kinds})


def test_seal_success_resolves_open_no_seal_and_preseal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.alert_policy import load_open_incidents

    calls: list[str] = []
    _morning_stubs(monkeypatch, calls, datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)
    _open_seal_incidents(tmp_path, "no_seal", "preseal_blocked")
    sender = _AlertRecorder()
    _alert_sender(monkeypatch, sender)
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 0
    assert [subject for subject, _ in sender.calls] == [
        "[해결][kse] 장전 매매 결정 미봉인", "[해결][kse] 장전 봉인 사전 점검 실패",
    ]
    assert all(body.endswith("해소 근거: 08:31 장전 결정 봉인 완료(morning)") for _, body in sender.calls)
    assert load_open_incidents(tmp_path) == {}


def test_seal_success_leaves_other_incidents_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.alert_policy import IncidentKind, load_open_incidents

    calls: list[str] = []
    _morning_stubs(monkeypatch, calls, datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)
    _open_seal_incidents(tmp_path, "backup_stale", "no_seal")
    sender = _AlertRecorder()
    _alert_sender(monkeypatch, sender)
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 0
    assert [subject for subject, _ in sender.calls] == ["[해결][kse] 장전 매매 결정 미봉인"]
    assert set(load_open_incidents(tmp_path)) == {IncidentKind.BACKUP_STALE}


def test_seal_success_without_open_incident_sends_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    _morning_stubs(monkeypatch, calls, datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)
    sender = _AlertRecorder()
    _alert_sender(monkeypatch, sender)
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 0
    assert sender.calls == []


def test_late_seal_degraded_morning_still_resolves(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.alert_policy import load_open_incidents

    calls: list[str] = []
    _morning_stubs(monkeypatch, calls, datetime(2026, 10, 8, 9, 4, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)
    _open_seal_incidents(tmp_path, "no_seal")
    sender = _AlertRecorder()
    _alert_sender(monkeypatch, sender)
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 1
    assert [body.splitlines()[-1] for _, body in sender.calls] == ["해소 근거: 09:04 장전 결정 봉인 완료(morning)"]
    assert load_open_incidents(tmp_path) == {}


def test_morning_late_new_seal_resolves_once_and_rerun_stays_silent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.ops.jobs import morning_late

    _late_stubs(monkeypatch, datetime(2026, 10, 8, 8, 33, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)
    _open_seal_incidents(tmp_path, "no_seal")
    sender = _AlertRecorder()
    _alert_sender(monkeypatch, sender)
    now = datetime(2026, 10, 8, 8, 32, tzinfo=KRX_TZ)
    assert morning_late(tmp_path, today=DAY, now=lambda: now) == 0
    assert [body.splitlines()[-1] for _, body in sender.calls] == [
        "해소 근거: 08:33 장전 결정 봉인 완료(morning_late)",
    ]
    assert morning_late(tmp_path, today=DAY, now=lambda: now) == 0
    assert len(sender.calls) == 1


def test_already_sealed_evidence_shows_original_seal_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import morning_late

    _late_stubs_sealed(monkeypatch, datetime(2026, 10, 8, 8, 33, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_poll_krx_once", _raiser(AssertionError("poll must not run")))
    _open_seal_incidents(tmp_path, "no_seal")
    sender = _AlertRecorder()
    _alert_sender(monkeypatch, sender)
    now = datetime(2026, 10, 8, 9, 12, tzinfo=KRX_TZ)
    assert morning_late(tmp_path, today=DAY, now=lambda: now) == 0
    assert len(sender.calls) == 1
    assert sender.calls[0][1].splitlines()[-1] == "해소 근거: 08:33 장전 결정 봉인 완료(morning_late)"


def test_resolve_failure_never_changes_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    calls: list[str] = []
    _morning_stubs(monkeypatch, calls, datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)
    _alert_sender(monkeypatch, _FailingSender())
    clock = _Clock(_morning_now())
    baseline = morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep)
    _open_seal_incidents(tmp_path, "no_seal")
    with caplog.at_level("WARNING", logger="src.ops.jobs"):
        assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == baseline == 0
    assert "command=resolve_after_seal status=FAILED reason=RuntimeError" in caplog.text
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY)["morning"] == "OK"


def test_audit_resolution_unchanged_with_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    from src.ops.alert_policy import load_open_incidents

    _healthy_audit_state(tmp_path, monkeypatch)
    _write_backup_status(tmp_path, hours=72.0)
    sender = _AlertRecorder()
    _alert_sender(monkeypatch, sender)
    assert audit(tmp_path, today=DAY, now=_morning_now()) == 0
    _write_backup_status(tmp_path)
    with caplog.at_level("INFO", logger="src.ops.jobs"):
        assert audit(tmp_path, today=DAY, now=_morning_now()) == 0
    assert sender.calls[-1] == (
        "[해결][kse] 오프사이트 백업 2일 이상 중단",
        "해결됨: 오프사이트 백업 2일 이상 중단\n해소 근거: 일일 감사(21:40)에서 해당 위험 항목 없음",
    )
    assert "resolved=1" in caplog.text
    assert load_open_incidents(tmp_path) == {}


def _stub_phase_peaks(monkeypatch: pytest.MonkeyPatch, peaks: dict[str, float | None]) -> list[str]:
    """Each phase reports its own watermark via the next queued reading; resets are recorded."""
    readings = iter(peaks.items())
    resets: list[str] = []
    import src.data.pipeline_graph as pipeline_graph

    monkeypatch.setattr(pipeline_graph, "reset_peak_rss", lambda: resets.append("reset") or True)
    monkeypatch.setattr(pipeline_graph, "node_peak_rss_mb", lambda: next(readings)[1])
    return resets


def test_seal_metrics_carry_phase_peaks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _morning_stubs(monkeypatch, [], datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)
    monkeypatch.setattr(jobs, "_build_all", lambda root, **k: _report_with_peaks({"x": 9.876}))
    resets = _stub_phase_peaks(monkeypatch, {"build": 1234.56, "decide": 88.04, "shadow": 45.0})
    monkeypatch.setattr(jobs, "_peak_rss_mb", lambda: 321.0)
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 0
    event = json.loads((tmp_path / "ops/events/2026-10/2026-10-08.jsonl").read_text())
    assert event["metrics"]["phase_peak_rss_mb"] == {"build": 1234.6, "decide": 88.0, "shadow": 45.0}
    assert event["metrics"]["peak_rss_mb"] == 321.0
    assert len(resets) == 3


def test_failure_metrics_carry_phase_peaks_for_phases_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _morning_stubs(monkeypatch, [], datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)
    monkeypatch.setattr(jobs, "_build_all", lambda root, **k: _report_with_peaks({}))
    _stub_phase_peaks(monkeypatch, {"build": 512.0})

    def _boom(root: Path, **kwargs: object) -> None:
        raise PITDataError("decide failed")

    monkeypatch.setattr(jobs, "_decide_phase", _boom)
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 1
    event = json.loads((tmp_path / "ops/events/2026-10/2026-10-08.jsonl").read_text())
    assert event["outcome"] == "NO_DECISION"
    assert event["reason"] == "PITDataError"
    assert event["metrics"]["phase_peak_rss_mb"] == {"build": 512.0}
    assert "peak_rss_mb" in event["metrics"]



def _backup_records(root: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for path in (root / "ops" / "events").rglob("*.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def _ticking_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    ticks = iter(float(step) for step in range(0, 100, 10))
    monkeypatch.setattr(jobs.time, "monotonic", lambda: next(ticks))


def test_backup_logs_stage_elapsed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    _healthy_guard(monkeypatch)
    _ticking_clock(monkeypatch)
    monkeypatch.setattr(jobs, "_push_backup_sources", lambda **kwargs: {"bronze": {}})
    monkeypatch.setattr(jobs, "_prune_bronze", lambda *a, **k: {"removed": 2})
    monkeypatch.setattr(jobs, "_prune_datasets_after_push", lambda *a, **k: {"dataset_prune": "skipped_no_push"})
    caplog.set_level(logging.INFO, logger="src.ops.jobs")
    assert backup(tmp_path, now=_morning_now()) == 0
    for stage in ("push", "prune_bronze", "prune_datasets"):
        assert f"[OPS] command=backup stage={stage} elapsed_s=" in caplog.text
    ok = next(item for item in _backup_records(tmp_path) if item["job"] == "backup")
    assert ok["outcome"] == "OK"
    assert set(ok["metrics"]["elapsed_s"]) == {"push", "prune_bronze", "prune_datasets"}
    assert ok["metrics"]["elapsed_s"]["push"] == 10.0


def test_backup_prune_failure_records_elapsed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _healthy_guard(monkeypatch)
    _ticking_clock(monkeypatch)
    monkeypatch.setattr(jobs, "_push_backup_sources", lambda **kwargs: {"bronze": {}})

    def _prune_fail(root: Path, **kwargs: object) -> dict[str, object]:
        raise PITDataError("pack failed")

    monkeypatch.setattr(jobs, "_prune_bronze", _prune_fail)
    assert backup(tmp_path, now=_morning_now()) == 1
    degraded = next(item for item in _backup_records(tmp_path) if item["job"] == "backup")
    assert degraded["outcome"] == "DEGRADED"
    assert {"push", "prune_bronze"} <= set(degraded["metrics"]["elapsed_s"])


def test_evening_steps_include_kis_master() -> None:
    from src.data.pipeline_graph import OPTIONAL_COLLECTION_JOBS

    assert "kis_stock_master" in EVENING_COLLECT_STEPS
    assert "kis_stock_master" in OPTIONAL_COLLECTION_JOBS


def test_collect_kis_master_never_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.data.pipeline_graph as graph

    def _boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("provider down")

    monkeypatch.setattr(graph, "run_collection_jobs", _boom)

    result = _REAL_COLLECT_KIS_MASTER(tmp_path, now=_morning_now())

    assert result == {"status": "error", "error": "RuntimeError"}


@pytest.mark.parametrize(
    ("steps", "expected"),
    [((), {"status": "missing", "done": 0}), (("complete",), {"status": "complete", "done": 2})],
)
def test_collect_kis_master_reports_step_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, steps: tuple[str, ...], expected: dict[str, object],
) -> None:
    from types import SimpleNamespace

    import src.data.pipeline_graph as graph

    report = SimpleNamespace(steps=[SimpleNamespace(status=status, done=2) for status in steps])
    monkeypatch.setattr(graph, "build_refresh_context", lambda *a, **k: object())
    monkeypatch.setattr(graph, "run_collection_jobs", lambda *a, **k: report)
    monkeypatch.setattr("src.data.runtime.resolve_data_runtime", lambda **k: object())

    assert _REAL_COLLECT_KIS_MASTER(tmp_path, now=_morning_now()) == expected


def test_seal_phases_collect_master_before_relay_and_never_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    _morning_stubs(monkeypatch, calls, datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: True)

    def master(root: Path, *, now: datetime) -> dict[str, object]:
        calls.append("master")
        return {"status": "error", "error": "RuntimeError"}

    def relay(root: Path, *, now: datetime) -> list[dict[str, object]]:
        calls.append("relay")
        return []

    monkeypatch.setattr(jobs, "_collect_kis_master", master)
    monkeypatch.setattr(jobs, "_import_kind_relay", relay)
    clock = _Clock(_morning_now())

    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 0
    assert calls[:2] == ["master", "relay"]
    event = json.loads((tmp_path / "ops/events/2026-10/2026-10-08.jsonl").read_text())
    assert event["outcome"] == "OK"
    assert event["metrics"]["kis_master"]["status"] == "error"


class _ReconcileCatalog:
    def __init__(self, entries: dict[str, dict[str, SimpleNamespace]]) -> None:
        self._entries = entries

    def latest(self, *, source: str, natural_keys: object) -> dict[str, SimpleNamespace]:
        table = self._entries.get(source, {})
        return {key: table[key] for key in natural_keys if key in table}  # type: ignore[attr-defined]

    def entries(self, *, source: str) -> list[SimpleNamespace]:
        return list(self._entries.get(source, {}).values())


def _reconcile_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, krx_hash: str, partition_hash: str,
) -> SimpleNamespace:
    import polars as pl

    import src.data.dbsec_reconcile as reconcile_module
    from src.data.daily_market_silver import _SCHEMA
    from src.data.evidence_sources import (
        DBSEC_CLOSING_BAR_SOURCE,
        DBSEC_DAILY_CHART_SOURCE,
        DBSEC_TICKER_MASTER_SOURCE,
        KRX_DAILY_MARKET_SOURCE,
    )

    iso = DAY.isoformat()
    payloads: dict[str, bytes] = {}

    def _entry(source: str, key: str, rows: list[dict[str, object]], content_hash: str = "h") -> SimpleNamespace:
        path = f"/fake/{source}/{key}.json"
        payloads[path] = json.dumps({"rows": rows}).encode("utf-8")
        return SimpleNamespace(status=jobs_status("SUCCESS"), content_hash=content_hash, payload_path=Path(path))

    entries: dict[str, dict[str, SimpleNamespace]] = {
        DBSEC_TICKER_MASTER_SOURCE: {
            iso: _entry(DBSEC_TICKER_MASTER_SOURCE, iso, [{"Iscd": "000001", "MrktClsName": "KOSPI"}])
        },
        DBSEC_DAILY_CHART_SOURCE: {
            f"{iso}:000001": _entry(
                DBSEC_DAILY_CHART_SOURCE, f"{iso}:000001",
                [{"Date": "20261008", "Oprc": "1010", "Hprc": "1100", "Lprc": "990", "Prpr": "1050", "AcmlVol": "500"}],
            )
        },
        DBSEC_CLOSING_BAR_SOURCE: {
            f"{iso}:000001": _entry(
                DBSEC_CLOSING_BAR_SOURCE, f"{iso}:000001",
                [{"Date": "20261008", "Hour": "153000", "Oprc": "1", "Hprc": "1", "Lprc": "1", "Prpr": "1050", "CntgVol": "10"}],
            )
        },
        KRX_DAILY_MARKET_SOURCE: {iso: SimpleNamespace(status=jobs_status("SUCCESS"), content_hash=krx_hash)},
    }
    payload_map = payloads
    monkeypatch.setattr("src.data.payload_store.read_payload", lambda path: payload_map[str(path)])
    monkeypatch.setattr(reconcile_module, "read_payload", lambda path: payload_map[str(path)])
    monkeypatch.setattr("src.data.receipt_catalog.ReceiptCatalog", lambda root: _ReconcileCatalog(entries))
    policy = SimpleNamespace(
        session_final_time_kst="20:40", lookback_sessions=1, equity_market_names=("KOSPI", "KOSDAQ"),
        reconcile_min_match_rate=0.9, reconcile_min_coverage=0.9, reconcile_sample_limit=5,
        reconcile_ready_sessions=1,
    )
    monkeypatch.setattr("src.config.load_provider_policy", lambda config: SimpleNamespace(dbsec=policy))
    monkeypatch.setattr("src.config.load_runtime_config", lambda: None)
    monkeypatch.setattr("src.data.jobs.dbsec.dbsec_final_sessions", lambda **_: (DAY,))

    class _Registry:
        def __init__(self, root: Path) -> None:
            self.root = root

        def require(self, kind: str) -> str:
            return "ds_daily"

    monkeypatch.setattr("src.data.dataset_registry.DatasetRegistry", _Registry)
    silver_root = tmp_path / "silver"
    part = silver_root / "ds_daily" / f"session={iso}" / "part.parquet"
    part.parent.mkdir(parents=True)
    row = {
        "session": DAY, "instrument_id": "KRX:000001", "ticker": "000001", "market": "KOSPI",
        "open": 1010, "high": 1100, "low": 990, "close": 1050, "change": 50, "base_price": 1000,
        "volume": 500, "trading_value": 2_000_000, "market_cap": 1_050_000, "listed_shares": 1000,
        "fluc_rate": 5.0, "price_state": "tradable", "invalid_reason": None,
        "available_at": datetime(2026, 10, 8, 18, 0, tzinfo=KRX_TZ), "source_hash": partition_hash,
        "policy_version": "krx-daily-market-v1",
    }
    pl.DataFrame([row], schema=_SCHEMA).write_parquet(part)
    return SimpleNamespace(
        workspace=SimpleNamespace(
            bronze_root=tmp_path / "bronze", state_root=tmp_path / "state", silver_root=silver_root,
        )
    )


def jobs_status(name: str) -> object:
    from src.data.receipt_catalog import EvidenceStatus

    return getattr(EvidenceStatus, name)


def test_reconcile_skips_partition_not_from_krx_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    runtime = _reconcile_fixture(tmp_path, monkeypatch, krx_hash="krx-receipt", partition_hash="broker-receipt")

    with caplog.at_level(logging.INFO, logger="src.ops.jobs"):
        entries, _ = jobs._reconcile_dbsec_sessions(runtime, now=_morning_now())

    assert entries == []
    assert not (tmp_path / "state" / "dbsec_reconcile" / f"{DAY.isoformat()}.json").exists()
    assert "reason=non_krx_partition" in caplog.text


def test_reconcile_unchanged_for_krx_partition(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = _reconcile_fixture(tmp_path, monkeypatch, krx_hash="krx-receipt", partition_hash="krx-receipt")

    entries, _ = jobs._reconcile_dbsec_sessions(runtime, now=_morning_now())

    assert [entry["session"] for entry in entries] == [DAY.isoformat()]
    assert (tmp_path / "state" / "dbsec_reconcile" / f"{DAY.isoformat()}.json").is_file()


def test_broker_shadow_failure_keeps_outcome(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json as _json

    from src.ops.jobs import collect_dbsec

    _trading(monkeypatch, True)

    def _fake(ctx: object, *, dry_run: bool, emit: object, steps: tuple) -> SimpleNamespace:
        return _dbsec_ok_report(tuple(name for name, _ in steps))

    def _boom(runtime: object, *, now: datetime) -> dict[str, object]:
        raise ValueError("shadow boom")

    monkeypatch.setattr("src.data.pipeline_graph.run_collection_jobs", _fake)
    monkeypatch.setattr(jobs, "_reconcile_dbsec_sessions", lambda runtime, *, now: ([], True))
    monkeypatch.setattr(jobs, "_broker_shadow", _boom)

    assert collect_dbsec(tmp_path, today=DAY, now=_morning_now()) == 0

    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"collect_dbsec": "OK"}
    event = _json.loads((tmp_path / "ops/events/2026-10/2026-10-08.jsonl").read_text())
    assert event["metrics"]["broker_shadow"] == {"status": "FAILED", "error": "ValueError"}
    assert event["metrics"]["fallback_ready"] is True


@pytest.mark.parametrize("receipt", [None, "failed", "missing_column"])
def test_krx_partition_sourced_fails_closed(receipt: str | None) -> None:
    import polars as pl

    from src.data.evidence_sources import KRX_DAILY_MARKET_SOURCE
    from src.data.receipt_catalog import EvidenceStatus

    entries: dict[str, dict[str, SimpleNamespace]] = {}
    if receipt == "failed":
        entries[KRX_DAILY_MARKET_SOURCE] = {DAY.isoformat(): SimpleNamespace(status=EvidenceStatus.EMPTY, content_hash="h")}
    elif receipt == "missing_column":
        entries[KRX_DAILY_MARKET_SOURCE] = {DAY.isoformat(): SimpleNamespace(status=EvidenceStatus.SUCCESS, content_hash="h")}
    catalog = _ReconcileCatalog(entries)
    frame = pl.DataFrame({"ticker": ["000001"]})
    if receipt != "missing_column":
        frame = frame.with_columns(source_hash=pl.lit("h"))

    assert jobs._krx_partition_sourced(catalog, DAY, frame) is False  # type: ignore[arg-type]


def _shadow_silver(day: date, *, source_hash: str, broker: bool) -> object:
    import polars as pl

    from src.data.daily_market_silver import _SCHEMA

    row = {
        "session": day, "instrument_id": "KRX:000001", "ticker": "000001", "market": "KOSPI",
        "open": 1010, "high": 1100, "low": 990, "close": 1050, "change": 50, "base_price": 1000,
        "volume": 500, "trading_value": 2_000_000, "market_cap": 1_050_000, "listed_shares": 1000,
        "fluc_rate": 5.0, "price_state": "tradable", "invalid_reason": None,
        "available_at": datetime(day.year, day.month, day.day, 18, 0, tzinfo=KRX_TZ),
        "source_hash": source_hash, "policy_version": "krx-daily-market-v1",
    }
    frame = pl.DataFrame([row], schema=_SCHEMA)
    return frame.with_columns(source=pl.lit("broker")) if broker else frame


_NO_SERIES: dict[str, object] = {
    "series_compared": [], "eligible": False, "eligibility_reasons": ["no_evidence"],
}


def _shadow_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    sessions: tuple[date, ...],
    ls_sessions: tuple[date, ...] = (),
    krx_sessions: tuple[date, ...] = (),
    panel_sessions: tuple[date, ...] = (),
    registry_ok: bool = True,
) -> SimpleNamespace:
    import src.data.broker_daily_panel as panel_module
    from src.core.pit import PITDataError
    from src.data.evidence_sources import DBSEC_TICKER_MASTER_SOURCE, LS_QUOTE_MASTER_SOURCE
    from src.data.receipt_catalog import EvidenceStatus

    master_raw = json.dumps({"rows": [{"Iscd": "000001", "MrktClsName": "KOSPI"}]}).encode("utf-8")
    entries: dict[str, dict[str, SimpleNamespace]] = {DBSEC_TICKER_MASTER_SOURCE: {}, LS_QUOTE_MASTER_SOURCE: {}}
    for day in sessions:
        path = tmp_path / "masters" / f"{day.isoformat()}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(master_raw)
        entries[DBSEC_TICKER_MASTER_SOURCE][day.isoformat()] = SimpleNamespace(
            status=EvidenceStatus.SUCCESS, content_hash="m", payload_path=path,
        )
    for day in ls_sessions:
        entries[LS_QUOTE_MASTER_SOURCE][day.isoformat()] = SimpleNamespace(
            status=EvidenceStatus.SUCCESS, content_hash="l", payload_path=tmp_path / "unused",
        )
    monkeypatch.setattr("src.data.payload_store.read_payload", lambda path: Path(path).read_bytes())
    monkeypatch.setattr("src.data.receipt_catalog.ReceiptCatalog", lambda root: _ReconcileCatalog(entries))
    policy = SimpleNamespace(
        session_final_time_kst="20:40", lookback_sessions=len(sessions), equity_market_names=("KOSPI", "KOSDAQ"),
    )
    monkeypatch.setattr("src.config.load_provider_policy", lambda config: SimpleNamespace(dbsec=policy))
    from src.config import load_runtime_config as _load_real_config

    real_config = _load_real_config()
    monkeypatch.setattr("src.config.load_runtime_config", lambda: real_config)
    monkeypatch.setattr("src.data.jobs.dbsec.dbsec_final_sessions", lambda **_: sessions)

    class _Registry:
        def __init__(self, root: Path) -> None:
            self.root = root

        def require(self, kind: str) -> str:
            if not registry_ok:
                raise PITDataError("no daily market dataset")
            return "ds_daily"

    monkeypatch.setattr("src.data.dataset_registry.DatasetRegistry", _Registry)
    silver_root = tmp_path / "silver"
    for day in krx_sessions:
        part = silver_root / "ds_daily" / f"session={day.isoformat()}" / "part.parquet"
        part.parent.mkdir(parents=True, exist_ok=True)
        _shadow_silver(day, source_hash="krx", broker=False).write_parquet(part)  # type: ignore[attr-defined]
    state_root = tmp_path / "state"
    for day in panel_sessions:
        panel_module.write_broker_panel(
            _shadow_silver(day, source_hash="broker", broker=True), state_root=state_root, session=day,  # type: ignore[arg-type]
        )
    return SimpleNamespace(
        workspace=SimpleNamespace(bronze_root=tmp_path / "bronze", state_root=state_root, silver_root=silver_root),
    )


def test_broker_shadow_without_final_sessions_is_empty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = _shadow_runtime(tmp_path, monkeypatch, sessions=())

    assert jobs._broker_shadow(runtime, now=_morning_now()) == {"panel": [], "compared": [], "missed": []}


def test_broker_shadow_without_registry_skips_comparison(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prior = DAY - timedelta(days=1)
    runtime = _shadow_runtime(tmp_path, monkeypatch, sessions=(prior, DAY), krx_sessions=(prior,),
                              panel_sessions=(prior,), registry_ok=False)

    assert jobs._broker_shadow(runtime, now=_morning_now()) == {
        "panel": [], "compared": [], "missed": [prior.isoformat()], **_NO_SERIES,
    }


def test_broker_shadow_marks_missed_and_compares_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    before = DAY - timedelta(days=2)
    prior = DAY - timedelta(days=1)
    runtime = _shadow_runtime(
        tmp_path, monkeypatch, sessions=(before, prior, DAY), ls_sessions=(prior,),
        krx_sessions=(prior,), panel_sessions=(prior,),
    )

    first = jobs._broker_shadow(runtime, now=_morning_now())
    second = jobs._broker_shadow(runtime, now=_morning_now())

    assert first == {
        "panel": [], "compared": [prior.isoformat()], "missed": [before.isoformat()], **_NO_SERIES,
    }
    assert second == {"panel": [], "compared": [], "missed": [], **_NO_SERIES}
    compare = json.loads((tmp_path / "state" / "broker_shadow" / "compare" / f"{prior.isoformat()}.json").read_text())
    assert compare["base_eq_rate"] == 1.0
    assert json.loads((tmp_path / "state" / "broker_shadow" / "compare" / f"{before.isoformat()}.json").read_text()) == {
        "missed": True, "session": before.isoformat(),
    }


def test_broker_shadow_writes_listing_comparison_into_compare_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prior = DAY - timedelta(days=1)
    runtime = _shadow_runtime(
        tmp_path, monkeypatch, sessions=(prior, DAY), ls_sessions=(prior,), krx_sessions=(prior,), panel_sessions=(prior,),
    )
    listing = {"listing_only_krx": 0, "listing_only_broker": 1, "eligible_diff": 0, "samples": {}}
    monkeypatch.setattr(jobs, "_listing_comparison", lambda catalog, session: listing)

    jobs._broker_shadow(runtime, now=_morning_now())

    compare = json.loads((tmp_path / "state" / "broker_shadow" / "compare" / f"{prior.isoformat()}.json").read_text())
    assert compare["listing"] == listing


def test_broker_shadow_writes_newest_panel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.data.broker_daily_panel as panel_module

    runtime = _shadow_runtime(tmp_path, monkeypatch, sessions=(DAY,))
    monkeypatch.setattr(
        panel_module, "build_broker_session_frame", lambda **_: _shadow_silver(DAY, source_hash="broker", broker=True),
    )

    assert jobs._broker_shadow(runtime, now=_morning_now()) == {
        "panel": [DAY.isoformat()], "compared": [], "missed": [], **_NO_SERIES,
    }
    assert (tmp_path / "state" / "broker_shadow" / "daily_market" / f"session={DAY.isoformat()}" / "part.parquet").is_file()


def test_series_payload_rows_checks_hash_and_shape(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib

    raw = json.dumps({"rows": [{"code": "3001", "Prpr": 1.0}, "skip-me"]}).encode("utf-8")
    monkeypatch.setattr(
        "src.data.payload_store.read_payload", lambda path: b"[]" if Path(path).name == "no" else raw,
    )
    good = SimpleNamespace(payload_path=tmp_path, content_hash=hashlib.sha256(raw).hexdigest())
    bad_hash = SimpleNamespace(payload_path=tmp_path, content_hash="0")
    no_rows = SimpleNamespace(payload_path=tmp_path / "no", content_hash=hashlib.sha256(b"[]").hexdigest())

    assert jobs._series_payload_rows(good) == [{"code": "3001", "Prpr": 1.0}]
    with pytest.raises(PITDataError, match="hash mismatch"):
        jobs._series_payload_rows(bad_hash)
    with pytest.raises(PITDataError, match="no rows list"):
        jobs._series_payload_rows(no_rows)


def test_krx_series_row_reads_partition_and_attaches_identity(tmp_path: Path) -> None:
    import polars as pl

    silver_root = tmp_path / "silver"
    assert jobs._krx_series_row(silver_root, None, DAY, {"ticker": "153130"}) is None
    assert jobs._krx_series_row(silver_root, "ds_cash", DAY, {"ticker": "153130"}) is None
    part = silver_root / "ds_cash" / f"session={DAY.isoformat()}" / "part.parquet"
    part.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"cash_close": [10000]}).write_parquet(part)

    row = jobs._krx_series_row(silver_root, "ds_cash", DAY, {"ticker": "153130"})

    assert row == {"cash_close": 10000, "ticker": "153130"}


def test_series_shadow_skips_missing_krx_rows_and_existing_compare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _series_runtime(tmp_path, monkeypatch, compare_error=False)
    monkeypatch.setattr(jobs, "_krx_series_row", lambda *args, **kwargs: None)

    assert jobs._series_shadow(runtime, sessions=(DAY,), now=_morning_now())["series_compared"] == []

    monkeypatch.setattr(jobs, "_krx_series_row", lambda *args, **kwargs: {"index_level": 1.0})
    first = jobs._series_shadow(runtime, sessions=(DAY,), now=_morning_now())
    second = jobs._series_shadow(runtime, sessions=(DAY,), now=_morning_now())

    assert first["series_compared"] == [DAY.isoformat()]
    assert second["series_compared"] == []


def test_collect_close_skips_non_trading_day(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import collect_close

    _trading(monkeypatch, False)
    calls: list[str] = []
    monkeypatch.setattr("src.data.pipeline_graph.run_collection_jobs", lambda *a, **k: calls.append("run"))

    assert collect_close(tmp_path, today=DAY, now=_morning_now()) == 0

    assert calls == []
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"collect_close": "SKIPPED"}


def test_collect_close_runs_only_close_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import CLOSE_COLLECT_STEPS, collect_close

    _trading(monkeypatch, True)
    seen: list[str] = []

    def _fake(ctx: object, *, dry_run: bool, emit: object, steps: tuple) -> SimpleNamespace:
        seen.extend(name for name, _ in steps)
        return _dbsec_ok_report(tuple(name for name, _ in steps))

    monkeypatch.setattr("src.data.pipeline_graph.run_collection_jobs", _fake)

    assert collect_close(tmp_path, today=DAY, now=_morning_now()) == 0

    assert seen == ["ls_close_quote"] == sorted(CLOSE_COLLECT_STEPS)
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"collect_close": "OK"}


def test_collect_close_incomplete_snapshot_is_degraded_exit_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.ops.jobs import collect_close

    _trading(monkeypatch, True)

    def _failed(ctx: object, *, dry_run: bool, emit: object, steps: tuple) -> SimpleNamespace:
        return SimpleNamespace(
            steps=(SimpleNamespace(job="ls_close_quote", status="failed", done=0, pending_left=1, requests_used=0),),
        )

    monkeypatch.setattr("src.data.pipeline_graph.run_collection_jobs", _failed)

    assert collect_close(tmp_path, today=DAY, now=_morning_now()) == 1
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"collect_close": "DEGRADED"}


def test_collect_close_exception_is_degraded_exit_1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import collect_close

    _trading(monkeypatch, True)

    def _boom(ctx: object, *, dry_run: bool, emit: object, steps: tuple) -> SimpleNamespace:
        raise PITDataError("catalog unreadable")

    monkeypatch.setattr("src.data.pipeline_graph.run_collection_jobs", _boom)

    assert collect_close(tmp_path, today=DAY, now=_morning_now()) == 1
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"collect_close": "DEGRADED"}


def test_collect_close_subcommand_is_parsed() -> None:
    from src.ops import jobs

    assert jobs._parse_args(["collect-close"]).command == "collect-close"


@pytest.mark.parametrize("error", [ConfigError("bad broker cfg"), HostBrokerDirNotSharedError("not shared")])
def test_collect_close_config_error_is_hard_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception,
) -> None:
    from src.ops.jobs import collect_close

    _trading(monkeypatch, True)

    def _swallowing_runner(ctx: object, *, dry_run: bool, emit: object, steps: tuple) -> SimpleNamespace:
        for _, step in steps:
            with contextlib.suppress(Exception):
                step(ctx, dry_run=dry_run, emit=emit)
        return _dbsec_status_report("failed", 0)

    def _raise(*a: object, **k: object) -> object:
        raise error

    monkeypatch.setattr("src.data.pipeline_graph.run_collection_jobs", _swallowing_runner)
    monkeypatch.setattr("src.data.pipeline_graph._default_collection_steps", lambda: (("ls_close_quote", _raise),))

    assert collect_close(tmp_path, today=DAY, now=_morning_now()) == 1
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"collect_close": "DEGRADED"}


def test_main_dispatches_collect_close(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops import jobs

    seen: list[str] = []
    monkeypatch.setattr(jobs, "collect_close", lambda root, *, today, now: seen.append("close") or 0)

    assert main(["--data-root", str(tmp_path), "--date", "2026-10-08", "collect-close"]) == 0
    assert seen == ["close"]


def _resolve_once_stubs(monkeypatch: pytest.MonkeyPatch, decide_error: BaseException | None = None,
                        shadow_error: BaseException | None = None) -> list[object]:
    seen: list[object] = []
    monkeypatch.setattr(jobs, "_build_all", lambda root, **kwargs: None)
    monkeypatch.setattr(jobs, "_collect_kis_master", lambda root, *, now: {"status": "ok"})
    monkeypatch.setattr(jobs, "_import_kind_relay", lambda root, *, now: [])
    monkeypatch.setattr(jobs, "_sealed_at_for", lambda decisions, execution: _morning_now())

    def _decide(root: Path, *, resolved: object = None, **kwargs: object) -> list[str]:
        seen.append(resolved)
        if decide_error is not None:
            raise decide_error
        return ["2026-10-08"]

    def _shadow(root: Path, *, resolved: object = None) -> None:
        seen.append(resolved)
        if shadow_error is not None:
            raise shadow_error

    monkeypatch.setattr(jobs, "_decide_phase", _decide)
    monkeypatch.setattr(jobs, "_shadow_phase", _shadow)
    return seen


def _run_seal(tmp_path: Path) -> jobs.SealRun:
    return jobs._run_seal_phases(tmp_path, today=DAY, data_session=DAY, now=_morning_now, base_metrics={})


def test_seal_run_resolves_context_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.research.cli as research_cli

    resolved = SimpleNamespace(stub="shared")
    calls: list[SimpleNamespace] = []

    def _counting(args: SimpleNamespace, tail: int) -> SimpleNamespace:
        calls.append(SimpleNamespace(args=args, tail=tail))
        return resolved

    monkeypatch.setattr(research_cli, "_decide_context", _counting)
    seen = _resolve_once_stubs(monkeypatch)
    result = _run_seal(tmp_path)

    assert result.outcome == "SEALED"
    assert len(calls) == 1
    assert calls[0].tail == jobs._SEAL_TAIL_SESSIONS == 800
    assert calls[0].args.scope_config is None
    assert calls[0].args.data_root == tmp_path
    assert len(seen) == 2
    assert seen[0] is resolved
    assert seen[1] is resolved


def test_resolve_failure_is_no_decision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.research.cli as research_cli

    def _raise(args: object, tail: int) -> None:
        raise PITDataError("cube incomplete")

    monkeypatch.setattr(research_cli, "_decide_context", _raise)
    seen = _resolve_once_stubs(monkeypatch)
    result = _run_seal(tmp_path)

    assert result.outcome == "NO_DECISION"
    assert result.reason == "PITDataError"
    assert seen == []


def test_shadow_failure_still_degraded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.research.cli as research_cli

    monkeypatch.setattr(research_cli, "_decide_context", lambda args, tail: SimpleNamespace(stub=True))
    _resolve_once_stubs(monkeypatch, shadow_error=PITDataError("shadow changed"))
    result = _run_seal(tmp_path)

    assert result.outcome == "DEGRADED"
    assert result.reason == "PITDataError"


# --- sealed-from-broker gate (part 3c) -------------------------------------------------------------------------

BROKER_SESSION = date(2026, 10, 7)
BROKER_PREVIOUS = date(2026, 10, 6)
BROKER_NOW = datetime(2026, 10, 8, 8, 30, tzinfo=KRX_TZ)
_REAL_PREVIOUS_SESSION = jobs._previous_session
_REPO_ROOT = Path(__file__).resolve().parents[3]


class _SealCatalog:
    def __init__(self, entries: dict[str, dict[str, SimpleNamespace]]) -> None:
        self._table = entries

    def latest(self, *, source: str, natural_keys: object) -> dict[str, SimpleNamespace]:
        table = self._table.get(source, {})
        return {key: table[key] for key in natural_keys if key in table}  # type: ignore[attr-defined]

    def entries(self, *, source: str) -> list[SimpleNamespace]:
        return list(self._table.get(source, {}).values())


def _receipt(payload_path: Path | None = None, *, status: str = "SUCCESS", content_hash: str = "series-hash") -> SimpleNamespace:
    from src.data.receipt_catalog import EvidenceStatus

    return SimpleNamespace(
        status=getattr(EvidenceStatus, status), content_hash=content_hash, payload_path=payload_path,
    )


def _closing_frame(session: date, closes: dict[str, int], *, policy_version: str, source: str | None = None) -> object:
    import polars as pl

    from src.data.daily_market_silver import _SCHEMA

    rows = [
        {
            "session": session, "instrument_id": f"KRX:{ticker}", "ticker": ticker, "market": "KOSPI",
            "open": 1010, "high": 1100, "low": 990, "close": close, "change": 50, "base_price": 1000,
            "volume": 500, "trading_value": 2_000_000, "market_cap": 1_050_000, "listed_shares": 1000,
            "fluc_rate": 5.0, "price_state": "tradable", "invalid_reason": None,
            "available_at": datetime(session.year, session.month, session.day, 18, 0, tzinfo=KRX_TZ),
            "source_hash": "source", "policy_version": policy_version,
        }
        for ticker, close in closes.items()
    ]
    schema = dict(_SCHEMA) if source is None else {**_SCHEMA, "source": pl.String}
    if source is not None:
        for row in rows:
            row["source"] = source
    return pl.DataFrame(rows, schema=schema)



def _write_eligibility(state: Path, *, evaluated: str, eligible: bool = True) -> None:
    target = state / "broker_shadow" / "eligibility.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps({"eligible": eligible, "reasons": [], "evidence_sessions": [BROKER_PREVIOUS.isoformat()],
                    "evaluated_at": evaluated}),
        encoding="utf-8",
    )


def _write_silver(silver: Path, session: date, frame: object) -> None:
    part = silver / "ds" / f"session={session.isoformat()}" / "part.parquet"
    part.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(part)  # type: ignore[attr-defined]


def _broker_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, broker_closes: dict[str, int] | None = None,
) -> SimpleNamespace:
    """Shadow state for a KRX-absent morning of BROKER_SESSION: eligible verdict, panel, receipts and LS master."""
    import src.config as config_module
    import src.data.broker_daily_panel as panel
    import src.data.dataset_registry as registry_module
    import src.data.receipt_catalog as catalog_module
    import src.data.runtime as runtime_module
    from src.data.broker_daily_panel import BROKER_PANEL_REVISION
    from src.data.evidence_sources import (
        DBSEC_SERIES_CHART_SOURCE,
        DBSEC_TICKER_MASTER_SOURCE,
        KRX_DAILY_MARKET_SOURCE,
        LS_QUOTE_MASTER_SOURCE,
    )

    state, silver, bronze = tmp_path / "state", tmp_path / "silver", tmp_path / "bronze"
    closes = {"000001": 1050, "000002": 2050}
    master_raw = json.dumps({"rows": [{"shcode": "000001"}]}).encode("utf-8")
    master_path = tmp_path / "ls_quote_master.json"
    master_path.write_bytes(master_raw)
    payloads = {str(master_path): master_raw}
    entries: dict[str, dict[str, SimpleNamespace]] = {
        KRX_DAILY_MARKET_SOURCE: {BROKER_PREVIOUS.isoformat(): _receipt()},
        DBSEC_SERIES_CHART_SOURCE: {BROKER_SESSION.isoformat(): _receipt(content_hash="series-hash")},
        DBSEC_TICKER_MASTER_SOURCE: {BROKER_SESSION.isoformat(): _receipt()},
        LS_QUOTE_MASTER_SOURCE: {BROKER_PREVIOUS.isoformat(): _receipt(
            master_path, content_hash=hashlib.sha256(master_raw).hexdigest(),
        )},
    }
    _write_eligibility(state, evaluated="2026-10-07T20:40:00+09:00")
    panel_path = panel.write_broker_panel(
        _closing_frame(BROKER_SESSION, broker_closes or closes, policy_version=BROKER_PANEL_REVISION, source="broker"),
        state_root=state, session=BROKER_SESSION,
    )
    _write_silver(silver, BROKER_PREVIOUS, _closing_frame(BROKER_PREVIOUS, closes, policy_version="krx-daily-market-v1"))
    _write_silver(silver, BROKER_SESSION, _closing_frame(BROKER_SESSION, closes, policy_version="krx-daily-market-v1"))

    class _Registry:
        def __init__(self, root: Path) -> None:
            self.root = root

        def require(self, kind: str) -> str:
            return "ds"

    catalog = _SealCatalog(entries)
    monkeypatch.setattr(runtime_module, "resolve_data_runtime", lambda data_root: SimpleNamespace(
        workspace=SimpleNamespace(state_root=state, silver_root=silver, bronze_root=bronze)))
    monkeypatch.setattr(catalog_module, "ReceiptCatalog", lambda root: catalog)
    monkeypatch.setattr(registry_module, "DatasetRegistry", _Registry)
    monkeypatch.setattr(config_module, "load_runtime_config", lambda: SimpleNamespace(
        broker_seal=_REPO_ROOT / "config" / "data" / "broker_seal.toml"))
    monkeypatch.setattr(panel, "read_payload", lambda path: payloads[str(path)])
    return SimpleNamespace(state=state, silver=silver, entries=entries, panel_path=panel_path)


def _grant_for_env(env: SimpleNamespace) -> object:
    from src.data.broker_grant import BrokerGrant

    return BrokerGrant(
        session=BROKER_SESSION,
        panel_path=str(env.panel_path),
        panel_sha256=hashlib.sha256(env.panel_path.read_bytes()).hexdigest(),
        series_content_hash="series-hash",
        universe_carry_from=BROKER_PREVIOUS,
        created_at="2026-10-08T08:31:00+09:00",
    )


def _no_eligibility(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    (env.state / "broker_shadow" / "eligibility.json").unlink()


def _ineligible(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_eligibility(env.state, evaluated="2026-10-07T20:40:00+09:00", eligible=False)


def _stale(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_eligibility(env.state, evaluated="2026-10-03T20:40:00+09:00")


def _shifted(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jobs, "_verified_open", lambda day: datetime(day.year, day.month, day.day, 10, tzinfo=KRX_TZ))


def _active_grant(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.data.broker_grant import BrokerGrant, write_broker_grant

    write_broker_grant(
        BrokerGrant(session=date(2026, 10, 5), panel_path="unused", panel_sha256="0" * 64,
                    series_content_hash="unused", universe_carry_from=date(2026, 10, 2),
                    created_at="2026-10-05T08:31:00+09:00"),
        state_root=env.state,
    )


def _before_krx_missing(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.data.evidence_sources import KRX_DAILY_MARKET_SOURCE

    env.entries[KRX_DAILY_MARKET_SOURCE].pop(BROKER_PREVIOUS.isoformat())


def _panel_missing(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    env.panel_path.unlink()


def _panel_short(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.data.broker_daily_panel import BROKER_PANEL_REVISION, write_broker_panel

    write_broker_panel(
        _closing_frame(BROKER_SESSION, {"000001": 1050}, policy_version=BROKER_PANEL_REVISION, source="broker"),
        state_root=env.state, session=BROKER_SESSION,
    )


def _series_missing(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.data.evidence_sources import DBSEC_SERIES_CHART_SOURCE

    env.entries[DBSEC_SERIES_CHART_SOURCE].pop(BROKER_SESSION.isoformat())


def _master_missing(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.data.evidence_sources import DBSEC_TICKER_MASTER_SOURCE

    env.entries[DBSEC_TICKER_MASTER_SOURCE].pop(BROKER_SESSION.isoformat())


def _noop(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    return None


def _stale_unparseable(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_eligibility(env.state, evaluated="not-a-timestamp")


def _raising_previous(unknown: date) -> object:
    real = _REAL_PREVIOUS_SESSION

    def _previous(day: date) -> date:
        if day == unknown:
            raise PITDataError(f"no XKRX session before {day.isoformat()}")
        return real(day)

    return _previous


def _previous_of_today_unknown(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jobs, "_previous_session", _raising_previous(DAY))


def _previous_of_session_unknown(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jobs, "_previous_session", _raising_previous(BROKER_SESSION))


def _grant_unreadable(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    target = env.state / "broker_shadow" / "grants" / "session=2026-10-05.json"
    target.parent.mkdir(parents=True)
    target.write_text("{not json", encoding="utf-8")


def _krx_before_partition_missing(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    (env.silver / "ds" / f"session={BROKER_PREVIOUS.isoformat()}" / "part.parquet").unlink()


def _calendar_unavailable(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    def _unknown(day: date) -> datetime:
        raise PITDataError(f"{day.isoformat()} is not an XKRX session")

    monkeypatch.setattr(jobs, "_verified_open", _unknown)


def _panel_other_revision(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.data.broker_daily_panel import write_broker_panel

    write_broker_panel(
        _closing_frame(BROKER_SESSION, {"000001": 1050, "000002": 2050}, policy_version="broker-daily-market-shadow-v1",
                       source="broker"),
        state_root=env.state, session=BROKER_SESSION,
    )


def _registry_unavailable(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.data.dataset_registry as registry_module

    class _Missing:
        def __init__(self, root: Path) -> None:
            self.root = root

        def require(self, kind: str) -> str:
            raise PITDataError(f"{kind} is not registered")

    monkeypatch.setattr(registry_module, "DatasetRegistry", _Missing)


@pytest.mark.parametrize(
    ("mutate", "data_session", "reason"),
    [
        (_no_eligibility, BROKER_SESSION, "no_eligibility"),
        (_ineligible, BROKER_SESSION, "ineligible"),
        (_stale, BROKER_SESSION, "stale_eligibility"),
        (_shifted, BROKER_SESSION, "shifted_session"),
        (_noop, BROKER_PREVIOUS, "not_previous_session"),
        (_active_grant, BROKER_SESSION, "consecutive_broker_session"),
        (_before_krx_missing, BROKER_SESSION, "consecutive_broker_session"),
        (_panel_missing, BROKER_SESSION, "panel_incomplete"),
        (_panel_short, BROKER_SESSION, "panel_incomplete"),
        (_series_missing, BROKER_SESSION, "series_missing"),
        (_master_missing, BROKER_SESSION, "master_missing"),
        (_stale_unparseable, BROKER_SESSION, "stale_eligibility"),
        (_previous_of_today_unknown, BROKER_SESSION, "not_previous_session"),
        (_previous_of_session_unknown, BROKER_SESSION, "consecutive_broker_session"),
        (_grant_unreadable, BROKER_SESSION, "consecutive_broker_session"),
        (_krx_before_partition_missing, BROKER_SESSION, "panel_incomplete"),
        (_registry_unavailable, BROKER_SESSION, "panel_incomplete"),
        (_calendar_unavailable, BROKER_SESSION, "shifted_session"),
        (_panel_other_revision, BROKER_SESSION, "panel_incomplete"),
    ],
)
def test_broker_seal_check_refuses_with_first_failing_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutate: object, data_session: date, reason: str,
) -> None:
    env = _broker_env(tmp_path, monkeypatch)
    mutate(env, monkeypatch)  # type: ignore[operator]
    check = jobs._broker_seal_check(tmp_path, today=DAY, data_session=data_session, now=BROKER_NOW)
    assert (check.allowed, check.reason, check.grant) == (False, reason, None)


def test_broker_seal_check_allows_and_only_builds_the_grant(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _broker_env(tmp_path, monkeypatch)
    check = jobs._broker_seal_check(tmp_path, today=DAY, data_session=BROKER_SESSION, now=BROKER_NOW)
    assert check.allowed
    assert check.reason == ""
    assert (check.grant.session, check.grant.universe_carry_from) == (BROKER_SESSION, BROKER_PREVIOUS)
    assert check.grant.panel_sha256 == _grant_for_env(env).panel_sha256
    assert check.grant.series_content_hash == "series-hash"
    assert not (env.state / "broker_shadow" / "grants").exists()


def test_morning_krx_absent_seals_from_broker_as_degraded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _broker_env(tmp_path, monkeypatch)
    calls: list[str] = []
    _morning_stubs(monkeypatch, calls, datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_previous_session", _REAL_PREVIOUS_SESSION)
    def poll(*args, failures, **kwargs):
        failures.append(_failing_poll_step(1))
        return False

    monkeypatch.setattr(jobs, "_poll_krx_once", poll)
    records = _capture_records(monkeypatch)
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == 0
    assert calls == ["build", "decide", "shadow"]
    record = records[-1]
    assert (record["job"], record["outcome"], record["reason"]) == ("morning", "DEGRADED", "sealed_from_broker")
    assert record["metrics"]["poll_errors"] > 0
    assert "ReadTimeout" in record["metrics"]["last_poll_error"]
    assert record["metrics"]["eligibility_sessions"] == [BROKER_PREVIOUS.isoformat()]
    assert (env.state / "broker_shadow" / "grants" / "session=2026-10-07.json").is_file()


def test_morning_krx_absent_refused_keeps_no_decision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _broker_env(tmp_path, monkeypatch)
    _ineligible(env, monkeypatch)
    calls: list[str] = []
    _morning_stubs(monkeypatch, calls, datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_previous_session", _REAL_PREVIOUS_SESSION)
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: False)
    records = _capture_records(monkeypatch)
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == jobs.DEFERRED_EXIT
    assert calls == []
    record = records[-1]
    assert (record["outcome"], record["reason"]) == ("NO_DECISION", "krx_absent_at_deadline")
    assert record["metrics"]["broker_seal_refused"] == "ineligible"


def test_morning_late_krx_absent_seals_from_broker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import MORNING_LATE_JOB, morning_late

    _broker_env(tmp_path, monkeypatch)
    calls = _late_stubs(monkeypatch, datetime(2026, 10, 8, 8, 32, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_previous_session", _REAL_PREVIOUS_SESSION)
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: False)
    records = _capture_records(monkeypatch)
    now = datetime(2026, 10, 8, 8, 32, tzinfo=KRX_TZ)
    assert morning_late(tmp_path, today=DAY, now=lambda: now) == 0
    assert calls == ["build", "decide", "shadow"]
    record = records[-1]
    assert (record["job"], record["outcome"], record["reason"]) == (MORNING_LATE_JOB, "DEGRADED", "sealed_from_broker")
    assert record["metrics"]["late"] is True


def test_silver_lag_session_returns_active_grant_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jobs, "_active_broker_grant", lambda root: SimpleNamespace(session=BROKER_SESSION))
    assert jobs._silver_lag_session(tmp_path, DAY) == BROKER_SESSION


def test_catchup_reconciles_broker_session_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _broker_env(tmp_path, monkeypatch)
    monkeypatch.setattr(jobs, "_active_broker_grant", lambda root: _grant_for_env(env))
    _lag_stubs(monkeypatch, bronze=False, poll=True)
    _refresh_recorder(monkeypatch)
    metrics = jobs._run_catchup(tmp_path, DAY, _morning_now())
    assert metrics["catchup_build"] == "OK"
    assert metrics["broker_reconciled"] == BROKER_SESSION.isoformat()
    assert metrics["new_listing_excluded"] == 1
    assert "broker_krx_mismatch" not in metrics
    assert (env.state / "broker_shadow" / "reconciled" / "2026-10-07.json").is_file()


def test_catchup_close_mismatch_degrades_collection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    # 000001 is in the previous LS master and differs; 000002 is a same-day listing and is excluded from the rates.
    env = _broker_env(tmp_path, monkeypatch, broker_closes={"000001": 1051, "000002": 9999})
    monkeypatch.setattr(jobs, "_active_broker_grant", lambda root: _grant_for_env(env))
    _lag_stubs(monkeypatch, bronze=False, poll=True)
    _refresh_recorder(monkeypatch)
    records = _capture_records(monkeypatch)
    assert collect_eve(tmp_path, today=DAY, now=_morning_now()) == 1
    assert records[-1]["outcome"] == "DEGRADED"
    assert records[-1]["reason"] == "broker_krx_mismatch"
    assert records[-1]["metrics"]["broker_krx_mismatch"] is True
    assert records[-1]["metrics"]["new_listing_excluded"] == 1


def test_broker_seal_check_outside_xkrx_calendar_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(PITDataError):
        jobs._verified_open(date(2026, 10, 10))


def test_active_broker_grant_reads_grant_and_ignores_unreadable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _broker_env(tmp_path, monkeypatch)
    assert jobs._active_broker_grant(tmp_path) is None
    from src.data.broker_grant import write_broker_grant

    write_broker_grant(_grant_for_env(env), state_root=env.state)
    assert jobs._active_broker_grant(tmp_path) == _grant_for_env(env)
    (env.state / "broker_shadow" / "grants" / "session=2026-10-07.json").write_text("{not json", encoding="utf-8")
    assert jobs._active_broker_grant(tmp_path) is None


def test_catchup_missing_krx_partition_is_reconcile_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    env = _broker_env(tmp_path, monkeypatch)
    (env.silver / "ds" / f"session={BROKER_SESSION.isoformat()}" / "part.parquet").unlink()
    monkeypatch.setattr(jobs, "_active_broker_grant", lambda root: _grant_for_env(env))
    _lag_stubs(monkeypatch, bronze=False, poll=True)
    _refresh_recorder(monkeypatch)
    records = _capture_records(monkeypatch)
    assert collect_eve(tmp_path, today=DAY, now=_morning_now()) == 1
    assert records[-1]["reason"] == "broker_reconcile_error"
    assert records[-1]["metrics"]["broker_reconcile_error"] == "PITDataError"


def test_catchup_missing_previous_ls_master_is_reconcile_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.data.evidence_sources import LS_QUOTE_MASTER_SOURCE

    env = _broker_env(tmp_path, monkeypatch)
    env.entries[LS_QUOTE_MASTER_SOURCE].pop(BROKER_PREVIOUS.isoformat())
    monkeypatch.setattr(jobs, "_active_broker_grant", lambda root: _grant_for_env(env))
    _lag_stubs(monkeypatch, bronze=False, poll=True)
    _refresh_recorder(monkeypatch)
    metrics = jobs._run_catchup(tmp_path, DAY, _morning_now())
    assert metrics["broker_reconcile_error"] == "PITDataError"
    assert "broker_reconciled" not in metrics


def test_broker_seal_check_broker_primary_allows_consecutive_and_frozen_eligibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.data import broker_seal_eligibility as seal
    from src.data.broker_grant import BrokerGrant, write_broker_grant
    from src.data.evidence_sources import KRX_DAILY_MARKET_SOURCE

    env = _broker_env(tmp_path, monkeypatch)
    broker_seal_toml = tmp_path / "broker_seal_primary.toml"
    broker_seal_toml.write_text(
        Path("config/data/broker_seal.toml").read_text(encoding="utf-8").replace("2027-01-15", "2026-10-01"),
        encoding="utf-8",
    )
    primary_policy = seal.load_broker_seal_policy(broker_seal_toml)
    monkeypatch.setattr(seal, "load_broker_seal_policy", lambda _path: primary_policy)
    _write_eligibility(
        env.state,
        eligible=True,
        evaluated=(BROKER_NOW - timedelta(days=20)).isoformat(),
    )
    write_broker_grant(
        BrokerGrant(BROKER_PREVIOUS, "prior.parquet", "ph", "ps", date(2026, 10, 5), "2026-10-06T08:40:00+09:00"),
        state_root=env.state,
    )
    env.entries[KRX_DAILY_MARKET_SOURCE].pop(BROKER_PREVIOUS.isoformat(), None)

    check = jobs._broker_seal_check(tmp_path, today=DAY, data_session=BROKER_SESSION, now=BROKER_NOW)
    assert check.allowed is True
    assert check.grant is not None
    assert check.grant.session == BROKER_SESSION

    _write_eligibility(env.state, eligible=False, evaluated=(BROKER_NOW - timedelta(days=20)).isoformat())
    refused = jobs._broker_seal_check(tmp_path, today=DAY, data_session=BROKER_SESSION, now=BROKER_NOW)
    assert (refused.allowed, refused.reason) == (False, "ineligible")

    # Duplicate grant for data_session itself is refused in broker-primary mode
    _write_eligibility(env.state, eligible=True, evaluated=(BROKER_NOW - timedelta(days=20)).isoformat())
    write_broker_grant(_grant_for_env(env), state_root=env.state)
    dup = jobs._broker_seal_check(tmp_path, today=DAY, data_session=BROKER_SESSION, now=BROKER_NOW)
    assert (dup.allowed, dup.reason) == (False, "consecutive_broker_session")

    # Unreadable grant fails closed in broker-primary mode
    (env.state / "broker_shadow" / "grants" / f"session={BROKER_SESSION.isoformat()}.json").write_text("{bad", encoding="utf-8")
    bad = jobs._broker_seal_check(tmp_path, today=DAY, data_session=BROKER_SESSION, now=BROKER_NOW)
    assert (bad.allowed, bad.reason) == (False, "consecutive_broker_session")


def test_silver_lag_session_broker_primary_skips_dead_krx_poll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.data import broker_seal_eligibility as seal
    from src.data.broker_grant import write_broker_grant

    env = _broker_env(tmp_path, monkeypatch)
    write_broker_grant(_grant_for_env(env), state_root=env.state)
    broker_seal_toml = tmp_path / "broker_seal_primary.toml"
    broker_seal_toml.write_text(
        Path("config/data/broker_seal.toml").read_text(encoding="utf-8").replace("2027-01-15", "2026-10-01"),
        encoding="utf-8",
    )
    primary_policy = seal.load_broker_seal_policy(broker_seal_toml)
    monkeypatch.setattr(seal, "load_broker_seal_policy", lambda _path: primary_policy)
    monkeypatch.setattr("src.data.datasets.universe_sessions", lambda _root, _uid: (None, (BROKER_SESSION,)))
    assert jobs._silver_lag_session(tmp_path, DAY) is None
    assert jobs._active_broker_grant(tmp_path) == _grant_for_env(env)

    def _boom(_path: Path):
        raise ValueError("broken policy")

    monkeypatch.setattr(seal, "load_broker_seal_policy", _boom)
    assert jobs._load_broker_seal_policy_safe() is None


def test_seal_from_broker_records_grant_conflict_as_degraded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.data.broker_grant import write_broker_grant

    env = _broker_env(tmp_path, monkeypatch)
    write_broker_grant(_grant_for_env(env), state_root=env.state)
    records = _capture_records(monkeypatch)
    code = jobs._seal_from_broker(
        tmp_path, job="morning", source="morning", today=DAY, data_session=BROKER_SESSION,
        now=lambda: BROKER_NOW, started=0.0, base_metrics={"data_session": BROKER_SESSION.isoformat()},
        grant=_grant_for_env(env), decision_deadline=jobs._decision_deadline(DAY),
    )
    assert code == 1
    assert (records[-1]["outcome"], records[-1]["reason"]) == ("DEGRADED", "PITDataError")


def test_seal_from_broker_unsealed_result_is_recorded_as_is(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _broker_env(tmp_path, monkeypatch)
    monkeypatch.setattr(jobs, "_run_seal_phases", lambda root, **kwargs: jobs.SealRun(
        "NO_DECISION", "PITDataError", {"data_session": BROKER_SESSION.isoformat()}, None))
    records = _capture_records(monkeypatch)
    code = jobs._seal_from_broker(
        tmp_path, job="morning", source="morning", today=DAY, data_session=BROKER_SESSION,
        now=lambda: BROKER_NOW, started=0.0, base_metrics={}, grant=_grant_for_env(env), decision_deadline=jobs._decision_deadline(DAY),
    )
    assert code == 1
    assert (records[-1]["outcome"], records[-1]["reason"]) == ("NO_DECISION", "PITDataError")
    assert (env.state / "broker_shadow" / "grants" / "session=2026-10-07.json").is_file()


def test_morning_broker_check_error_keeps_no_decision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _broker_env(tmp_path, monkeypatch)
    calls: list[str] = []
    _morning_stubs(monkeypatch, calls, datetime(2026, 10, 8, 8, 31, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_previous_session", _REAL_PREVIOUS_SESSION)
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: False)
    monkeypatch.setattr(jobs, "_verified_open", lambda day: (_ for _ in ()).throw(OSError("calendar gone")))
    records = _capture_records(monkeypatch)
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == jobs.DEFERRED_EXIT
    assert calls == []
    record = records[-1]
    assert (record["outcome"], record["reason"]) == ("NO_DECISION", "krx_absent_at_deadline")
    assert record["metrics"]["broker_seal_refused"] == "check_error:OSError"


def test_morning_late_broker_check_error_keeps_no_decision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import morning_late

    _broker_env(tmp_path, monkeypatch)
    calls = _late_stubs(monkeypatch, datetime(2026, 10, 8, 8, 32, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_previous_session", _REAL_PREVIOUS_SESSION)
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: False)
    monkeypatch.setattr(jobs, "_verified_open", lambda day: (_ for _ in ()).throw(OSError("calendar gone")))
    records = _capture_records(monkeypatch)
    now = datetime(2026, 10, 8, 8, 32, tzinfo=KRX_TZ)
    assert morning_late(tmp_path, today=DAY, now=lambda: now) == jobs.DEFERRED_EXIT
    assert calls == []
    record = records[-1]
    assert (record["outcome"], record["reason"]) == ("NO_DECISION", "krx_absent_late")
    assert record["metrics"]["broker_seal_refused"] == "check_error:OSError"


def _failing_poll_step(unit_failures: int) -> object:
    from src.data.pipeline_graph import CollectionStepReport

    return CollectionStepReport(
        job="krx_daily_market", status="complete", done=0, pending_left=1, requests_used=0,
        unit_failures=unit_failures,
        failure_types=(("ProviderRetryableError<ReadTimeout", unit_failures),),
        last_error="ProviderRetryableError<ReadTimeout: KRX transport failed",
    )


def test_krx_absent_with_unit_failures_is_diagnosable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import morning

    _morning_stubs(monkeypatch, [], datetime(2026, 10, 8, 8, 37, tzinfo=KRX_TZ))

    def _poll(root: Path, session: date, decision_time: datetime, *, failures: list | None = None) -> bool:
        assert failures is not None
        failures.append(_failing_poll_step(5))
        return False

    monkeypatch.setattr(jobs, "_poll_krx_once", _poll)
    clock = _Clock(datetime(2026, 10, 8, 8, 37, tzinfo=KRX_TZ))
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == jobs.DEFERRED_EXIT
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text())
    assert (event["outcome"], event["reason"]) == ("NO_DECISION", "krx_absent_at_deadline")
    metrics = event["metrics"]
    assert metrics["polls"] == 3
    assert metrics["poll_errors"] == metrics["polls"]
    assert metrics["unit_failures"] == 15
    assert metrics["unit_failure_types"] == {"ProviderRetryableError<ReadTimeout": 15}
    assert metrics["last_unit_error"].startswith("ProviderRetryableError<ReadTimeout: ")


def test_krx_absent_without_failures_keeps_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import morning

    _morning_stubs(monkeypatch, [], datetime(2026, 10, 8, 8, 37, tzinfo=KRX_TZ))
    monkeypatch.setattr(jobs, "_poll_krx_once", lambda *a, **k: False)
    clock = _Clock(datetime(2026, 10, 8, 8, 37, tzinfo=KRX_TZ))
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == jobs.DEFERRED_EXIT
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text())
    metrics = event["metrics"]
    assert metrics["unit_failures"] == 0
    assert metrics["unit_failure_types"] == {}
    assert metrics["last_unit_error"] is None


def test_morning_late_absent_carries_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.jobs import morning_late

    _late_stubs(monkeypatch, None)

    def _poll(root: Path, session: date, decision_time: datetime, *, failures: list | None = None) -> bool:
        assert failures is not None
        failures.append(_failing_poll_step(1))
        return False

    monkeypatch.setattr(jobs, "_poll_krx_once", _poll)
    now = datetime(2026, 10, 8, 8, 32, tzinfo=KRX_TZ)
    assert morning_late(tmp_path, today=DAY, now=lambda: now) == jobs.DEFERRED_EXIT
    event = json.loads((tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text())
    assert (event["outcome"], event["reason"]) == ("NO_DECISION", "krx_absent_late")
    metrics = event["metrics"]
    assert metrics["unit_failures"] == 1
    assert metrics["unit_failure_types"] == {"ProviderRetryableError<ReadTimeout": 1}
    assert metrics["last_unit_error"] == "ProviderRetryableError<ReadTimeout: KRX transport failed"


def test_poll_krx_once_collects_only_failing_steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.data.pipeline_graph as graph
    from src.data.pipeline_graph import CollectionReport, CollectionStepReport

    failing = CollectionStepReport(
        job="krx_daily_market", status="complete", done=0, pending_left=2, requests_used=0,
        unit_failures=2, failure_types=(("ProviderRetryableError<ReadTimeout", 2),),
        last_error="ProviderRetryableError<ReadTimeout: KRX transport failed",
    )
    clean = CollectionStepReport(job="krx_cash_series", status="complete", done=1, pending_left=0, requests_used=0)
    monkeypatch.setattr(
        graph, "run_collection_jobs", lambda *a, **k: CollectionReport(steps=(failing, clean)),
    )
    monkeypatch.setattr(
        graph, "_default_collection_steps",
        lambda: (("krx_daily_market", lambda: None), ("krx_cash_series", lambda: None)),
    )
    monkeypatch.setattr(jobs, "_data_session_present", lambda root, session: True)
    failures: list[CollectionStepReport] = []
    assert jobs._poll_krx_once(tmp_path, DAY, _morning_now(), failures=failures) is True
    assert failures == [failing]


def test_terminated_job_records_degraded(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import signal as _signal

    from src.ops import jobs
    from src.ops.job_runtime import JobTerminated
    from src.ops.run_outcome import load_latest_run_event

    def _killed(*_args: object, **_kwargs: object) -> int:
        raise JobTerminated(_signal.SIGTERM)

    monkeypatch.setattr(jobs, "_dispatch", _killed)
    monkeypatch.setattr(jobs, "install_termination_handler", lambda: None)
    rc = jobs.main(["--data-root", str(tmp_path), "--date", "2026-10-08", "morning"])
    assert rc == 143
    event = load_latest_run_event(tmp_path / "ops" / "events", date(2026, 10, 8), "morning")
    assert event is not None
    assert (event["outcome"], event["reason"]) == ("DEGRADED", "terminated:SIGTERM")


def test_terminated_unmapped_command_only_exits(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import signal as _signal

    from src.ops import jobs
    from src.ops.job_runtime import JobTerminated

    def _killed(*_args: object, **_kwargs: object) -> int:
        raise JobTerminated(_signal.SIGTERM)

    monkeypatch.setattr(jobs, "_dispatch", _killed)
    monkeypatch.setattr(jobs, "install_termination_handler", lambda: None)
    assert jobs.main(["--data-root", str(tmp_path), "--date", "2026-10-08", "audit"]) == 143
    assert not (tmp_path / "ops" / "events").exists()


def test_terminated_record_failure_is_swallowed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                caplog: pytest.LogCaptureFixture) -> None:
    import signal as _signal

    from src.ops import jobs
    from src.ops.job_runtime import JobTerminated

    def _killed(*_args: object, **_kwargs: object) -> int:
        raise JobTerminated(_signal.SIGTERM)

    def _broken(*_args: object, **_kwargs: object) -> None:
        raise OSError("disk gone")

    monkeypatch.setattr(jobs, "_dispatch", _killed)
    monkeypatch.setattr(jobs, "_record", _broken)
    monkeypatch.setattr(jobs, "install_termination_handler", lambda: None)
    with caplog.at_level(logging.ERROR):
        rc = jobs.main(["--data-root", str(tmp_path), "--date", "2026-10-08", "morning"])
    assert rc == 143
    assert any(record.levelno == logging.ERROR and "record_failed" in record.getMessage() for record in caplog.records)


def test_main_configures_level_in_format(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from src.ops import jobs
    from src.ops.job_runtime import JOB_LOG_FORMAT

    seen: list[str] = []
    monkeypatch.setattr(jobs, "configure_job_logging", lambda: seen.append("configured"))
    monkeypatch.setattr(jobs, "install_termination_handler", lambda: None)
    monkeypatch.setattr(jobs, "_dispatch", lambda *_a, **_k: 0)
    assert jobs.main(["--data-root", str(tmp_path), "--date", "2026-10-08", "audit"]) == 0
    assert seen == ["configured"]
    assert "%(levelname)s" in JOB_LOG_FORMAT


@pytest.mark.parametrize("state", ["reply", "worker_error", "no_reply", "timeout", "unreaped"])
def test_isolated_poll_bounds_worker_and_preserves_failures(tmp_path, monkeypatch, state) -> None:
    from multiprocessing import Pipe

    class Process:
        alive = False
        killed = False

        def __init__(self, *, target, args):
            self.target = target
            self.args = args

        def start(self):
            self.alive = state in {"timeout", "unreaped"}
            if state in {"reply", "worker_error"}:
                self.target(*self.args)

        def join(self, *, timeout):
            assert 0 <= timeout <= 2

        def is_alive(self):
            return self.alive

        def kill(self):
            self.killed = True
            self.alive = state == "unreaped"

        def close(self):
            assert not self.alive

    def poll(*args, failures, remaining_seconds):
        assert remaining_seconds() < 0
        if state == "worker_error":
            raise RuntimeError
        failures.append(_failing_poll_step(1))
        return True

    monkeypatch.setattr(jobs, "_poll_krx_once", poll)
    process = []

    def start_process(**kwargs):
        worker = Process(**kwargs)
        process.append(worker)
        return worker

    monkeypatch.setattr(jobs.multiprocessing, "get_context", lambda _: SimpleNamespace(Pipe=Pipe, Process=start_process))
    failures = []
    def run():
        return _REAL_ISOLATED_KRX_POLL(tmp_path, DAY, _morning_now(), _morning_now(), timeout=2, failures=failures)

    if state == "reply":
        assert run()
        assert failures[0].failure_types == (("ProviderRetryableError<ReadTimeout", 1),)
    else:
        errors = {"worker_error": jobs.KrxPollWorkerFailedError, "no_reply": RuntimeError,
                  "timeout": jobs.KrxPollDeadlineError, "unreaped": jobs.KrxPollWorkerUnreapedError}
        with pytest.raises(errors[state]):
            run()
        assert process[0].killed == (state in {"timeout", "unreaped"})


@pytest.mark.parametrize("error", [jobs.KrxPollDeadlineError, jobs.KrxPollWorkerUnreapedError])
def test_budget_expiry_defers_without_unsafe_retry(tmp_path, monkeypatch, error) -> None:
    _morning_stubs(monkeypatch, [], _morning_now())
    monkeypatch.setattr(jobs, "_isolated_krx_poll", _raiser(error()))
    monkeypatch.setattr(jobs, "_data_session_present", lambda *args: False)
    records = _capture_records(monkeypatch)
    clock = _Clock(_morning_now())
    assert morning(tmp_path, today=DAY, now=clock.now, sleep=clock.sleep) == jobs.DEFERRED_EXIT
    assert records[-1]["outcome"] == "NO_DECISION"
    if error == jobs.KrxPollDeadlineError:
        assert records[-1]["metrics"]["poll_errors"] == 1
        assert records[-1]["reason"] == "krx_absent_at_deadline"
    else:
        assert records[-1]["reason"] == "krx_worker_not_reaped"


@pytest.mark.parametrize("phase", ["before_grant", "before_phases", "master", "relay", "build", "context"])
def test_early_gate_will_not_start_decision_past_cutoff(tmp_path, monkeypatch, phase) -> None:
    import src.research.cli as research_cli

    cutoff = jobs._decision_deadline(DAY)
    clock = _Clock(cutoff if phase.startswith("before") else cutoff - timedelta(seconds=1))
    _morning_stubs(monkeypatch, [], _morning_now())
    monkeypatch.setattr(jobs, "_decide_phase", _raiser(AssertionError("no publish after deadline")))
    if phase == "before_grant":
        assert jobs._seal_from_broker(
            tmp_path, job="morning", source="morning", today=DAY, data_session=DAY,
            now=clock.now, started=0.0, base_metrics={}, grant=None, decision_deadline=cutoff,
        ) == jobs.DEFERRED_EXIT
        return
    if phase == "master":
        monkeypatch.setattr(jobs, "_collect_kis_master", lambda *args, **kwargs: clock.sleep(1) or {})
    if phase == "relay":
        monkeypatch.setattr(jobs, "_import_kind_relay", lambda *args, **kwargs: clock.sleep(1) or [])
    if phase == "build":
        monkeypatch.setattr(jobs, "_build_all", lambda *args, **kwargs: clock.sleep(1))
    if phase == "context":
        monkeypatch.setattr(research_cli, "_decide_context", lambda *_: clock.sleep(1))
    result = jobs._run_seal_phases(tmp_path, today=DAY, data_session=DAY, now=clock.now, base_metrics={}, deadline=cutoff)
    assert (result.outcome, result.reason) == ("NO_DECISION", "decision_deadline")


@pytest.mark.parametrize("error", [None, jobs.KrxPollDeadlineError, jobs.KrxPollWorkerUnreapedError])
def test_late_retry_only_uses_isolated_poll_before_cutoff(tmp_path, monkeypatch, error) -> None:
    clock = _Clock(datetime(2026, 10, 8, 8, 45 if error is None else 32, tzinfo=KRX_TZ))
    _late_stubs(monkeypatch, None)
    monkeypatch.setattr(jobs, "_data_session_present", lambda *args: False)
    monkeypatch.setattr(jobs, "_isolated_krx_poll", _raiser(error() if error else AssertionError("no polling in reserve")))
    assert morning_late(tmp_path, today=DAY, now=clock.now) == jobs.DEFERRED_EXIT


def _pending_report(blocking: str | None, degraded: tuple[str, ...], pending_left: int) -> SimpleNamespace:
    collection = (
        {"job": "dart_disclosures", "status": "complete", "done": 3, "pending_left": pending_left, "requests_used": 3},
        {"job": "dart_facts", "status": "complete", "done": 2, "pending_left": 0, "requests_used": 2},
        {"job": "kis_investor_flow", "status": "complete", "done": 0, "pending_left": None, "requests_used": 0},
    )
    return SimpleNamespace(blocking_job=blocking, degraded_jobs=degraded, planned=["a"], built=["a"],
                           collection=collection)


@pytest.mark.parametrize(
    ("blocking", "degraded", "pending_left", "outcome", "reason", "code"),
    [
        (None, (), 1, "DEGRADED", "incomplete:dart_disclosures", 0),
        (None, (), 0, "OK", "", 0),
        (None, ("kind_notice_search",), 1, "DEGRADED", "optional:kind_notice_search", 0),
        ("dart_facts", (), 1, "DEGRADED", "blocked on dart_facts", 1),
    ],
)
def test_collect_eve_surfaces_collection_backlog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, blocking: str | None, degraded: tuple[str, ...],
    pending_left: int, outcome: str, reason: str, code: int,
) -> None:
    from src.data import pipeline_graph as graph

    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    monkeypatch.setattr(jobs, "_run_refresh", lambda *a, **k: _pending_report(blocking, degraded, pending_left))
    monkeypatch.setattr(graph, "warm_daily_flag_cache", lambda ctx: (3, ()))
    assert collect_eve(tmp_path, today=DAY, now=_morning_now()) == code
    event = json.loads((tmp_path / "ops/events/2026-10/2026-10-08.jsonl").read_text())
    assert (event["outcome"], event["reason"]) == (outcome, reason)
    expected = {"dart_disclosures": pending_left} if pending_left else None
    assert event["metrics"].get("collection_pending") == expected
