"""Pre-seal prebuild job: skips closed days, refreshes without collection, defers KRX kinds."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

import src.ops.jobs as jobs
from src.core.pit import PITDataError
from src.ops.guards import GuardRefused, exclusive_run_lock
from src.ops.jobs import EVENING_COLLECT_STEPS, EVENING_DEFERRED_BUILD_KINDS, MORNING_LOCK_RELPATH, prebuild
from src.ops.run_outcome import load_run_outcomes

KRX_TZ = ZoneInfo("Asia/Seoul")
DAY = date(2026, 10, 8)
NOW = datetime(2026, 10, 8, 5, 40, tzinfo=KRX_TZ)


def _trading(monkeypatch: pytest.MonkeyPatch, value: bool) -> None:
    monkeypatch.setattr(jobs, "trading_day", lambda day: value)


def _healthy_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jobs, "require_headroom", lambda **kwargs: None)


def _refresh_calls(monkeypatch: pytest.MonkeyPatch, report: object) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []

    def _run(root: Path, **kwargs: object) -> object:
        calls.append(kwargs)
        return report

    monkeypatch.setattr(jobs, "_run_refresh", _run)
    return calls


def _last_event(root: Path) -> dict[str, object]:
    lines = (root / "ops" / "events" / "2026-10" / "2026-10-08.jsonl").read_text(encoding="utf-8").splitlines()
    return json.loads(lines[-1])


def test_prebuild_skips_non_trading_day(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _trading(monkeypatch, False)
    calls = _refresh_calls(monkeypatch, SimpleNamespace(planned=[], built=[]))
    assert prebuild(tmp_path, today=DAY, now=NOW) == 0
    assert calls == []
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"prebuild": "SKIPPED"}
    assert _last_event(tmp_path)["reason"] == "non_trading_day"


def test_prebuild_refreshes_without_collection_and_defers_krx_kinds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    calls = _refresh_calls(monkeypatch, SimpleNamespace(planned=[], built=[]))
    assert prebuild(tmp_path, today=DAY, now=NOW) == 0
    assert len(calls) == 1
    call = calls[0]
    assert call["collect"] is False
    assert call["collect_steps"] == frozenset()
    assert call["deferred_build_kinds"] == EVENING_DEFERRED_BUILD_KINDS
    assert call["decision_time"] == NOW


def test_prebuild_records_ok_with_plan_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    _refresh_calls(monkeypatch, SimpleNamespace(planned=("financial_facts",), built=("financial_facts",),
                                                node_peak_rss_mb={"financial_facts": 2543.04}))
    assert prebuild(tmp_path, today=DAY, now=NOW) == 0
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"prebuild": "OK"}
    metrics = _last_event(tmp_path)["metrics"]
    assert metrics["planned"] == ["financial_facts"]
    assert metrics["built"] == 1
    assert metrics["node_peak_rss_mb"] == {"financial_facts": 2543.0}
    assert {"peak_rss_mb", "elapsed_s"} <= set(metrics)


def test_prebuild_lock_held_degrades_without_refresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)
    calls = _refresh_calls(monkeypatch, SimpleNamespace(planned=[], built=[]))
    with exclusive_run_lock(tmp_path / MORNING_LOCK_RELPATH) as held:
        assert held is True
        assert prebuild(tmp_path, today=DAY, now=NOW) == 1
    assert calls == []
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"prebuild": "DEGRADED"}
    assert _last_event(tmp_path)["reason"] == "morning_lock_held"


def test_prebuild_headroom_refusal_degrades_without_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _trading(monkeypatch, True)
    refusal = GuardRefused("low memory")
    refusal.available_mb = 10.0
    refusal.free_disk_gb = 1.0

    def _refuse(**kwargs: object) -> None:
        raise refusal

    monkeypatch.setattr(jobs, "require_headroom", _refuse)
    calls = _refresh_calls(monkeypatch, SimpleNamespace(planned=[], built=[]))
    assert prebuild(tmp_path, today=DAY, now=NOW) == 1
    assert calls == []
    event = _last_event(tmp_path)
    assert event["outcome"] == "DEGRADED"
    assert event["metrics"]["guard"] == "headroom"


def test_prebuild_refresh_failure_degrades(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _trading(monkeypatch, True)
    _healthy_guard(monkeypatch)

    def _boom(root: Path, **kwargs: object) -> object:
        raise PITDataError("catalog unreadable")

    monkeypatch.setattr(jobs, "_run_refresh", _boom)
    assert prebuild(tmp_path, today=DAY, now=NOW) == 1
    assert load_run_outcomes(tmp_path / "ops" / "events", DAY) == {"prebuild": "DEGRADED"}
    assert _last_event(tmp_path)["reason"] == "PITDataError"


def test_evening_deferred_kinds_unchanged() -> None:
    expected = frozenset({
        "ordinary_universe", "daily_market", "hedge_series", "trend_series", "cash_series",
        "market_panel", "reference_benchmarks", "market_actions",
    })
    assert expected == EVENING_DEFERRED_BUILD_KINDS


@dataclass(frozen=True)
class _Ctx:
    deferred_build_kinds: frozenset[str] | None = None


def test_collect_eve_refresh_still_defers_krx_kinds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.data.pipeline_graph as pipeline_graph
    import src.data.runtime as runtime

    seen: list[object] = []
    monkeypatch.setattr(runtime, "resolve_data_runtime", lambda **kwargs: None)
    monkeypatch.setattr(pipeline_graph, "build_refresh_context", lambda rt, *, decision_time: _Ctx())

    def _refresh(ctx: object, **kwargs: object) -> object:
        seen.append(ctx)
        return SimpleNamespace(planned=(), built=(), degraded_jobs=())

    monkeypatch.setattr(pipeline_graph, "refresh_scope", _refresh)
    jobs._run_refresh(tmp_path, decision_time=NOW, collect=True, collect_steps=EVENING_COLLECT_STEPS)
    assert seen[0].deferred_build_kinds == EVENING_DEFERRED_BUILD_KINDS


def test_main_dispatches_prebuild(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []
    monkeypatch.setattr(jobs, "prebuild", lambda root, **kwargs: seen.append(kwargs["today"]) or 0)
    assert jobs.main(["--data-root", str(tmp_path), "--date", "2026-10-08", "prebuild"]) == 0
    assert seen == [DAY]
