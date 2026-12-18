"""Daily audit heartbeat contract invariants."""

from __future__ import annotations

import json
import os
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

import src.ops.audit as audit_mod
from src.ops.audit import (
    BRONZE_PRUNE_AFTER,
    AUDIT_HEARTBEAT_RELPATH,
    EXPECTED_JOBS,
    _backup_issue,
    _fresh_divergences,
    _measure_data_root_bytes,
    _morning_budget_issues,
    _stale_loose_bronze,
    _workspace_paths,
    run_daily_audit,
)
from src.ops.alert_policy import DEFAULT_ALERT_POLICY, IncidentKind, audit_incidents
from src.ops.run_outcome import load_latest_run_event, record_run_outcome

KRX_TZ = ZoneInfo("Asia/Seoul")
DAY = date(2026, 10, 8)


def _morning() -> datetime:
    return datetime(2026, 10, 8, 10, 0, tzinfo=KRX_TZ)


def _write_status(root: Path, *, rc: int = 0, age_h: float = 1.0, broken: bool = False) -> Path:
    target = root / "state" / "lake_backup_status.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    if broken:
        target.write_text("not json", encoding="utf-8")
        return target
    finished = (_morning() - timedelta(hours=age_h)).astimezone(ZoneInfo("UTC"))
    target.write_text(
        json.dumps({"finished_at": finished.isoformat(), "rc": rc, "last_ok_at": finished.isoformat(),
                    "sources": {}}),
        encoding="utf-8",
    )
    return target


def _record_all_ok(root: Path, now: datetime) -> None:
    events = root / "ops" / "events"
    for job in EXPECTED_JOBS:
        record_run_outcome(events, job, "OK", run_date=DAY, now=now)


def _decision(execution: date, hour: int, minute: int) -> SimpleNamespace:
    return SimpleNamespace(
        data_session=execution - timedelta(days=1),
        execution_session=execution,
        sealed_at=datetime(execution.year, execution.month, execution.day, hour, minute, tzinfo=KRX_TZ),
    )


def test_heartbeat_matches_dashboard_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(audit_mod, "trading_day", lambda day: True)
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: (_decision(DAY, 8, 31),))
    _record_all_ok(tmp_path, _morning())
    _write_status(tmp_path)
    heartbeat = run_daily_audit(tmp_path, today=DAY, now=_morning())
    assert heartbeat["severity"] == "OK"
    assert heartbeat["day_kind"] == "trading"
    assert heartbeat["schema_version"] == 1
    assert heartbeat["snapshot_date"] == DAY.isoformat()
    assert heartbeat["undelivered_alerts"] == 0
    assert heartbeat["open_issues"] == []
    assert heartbeat["critical_incidents"] == []
    assert isinstance(heartbeat["subject"], str)
    assert "경고" not in str(heartbeat["subject"])
    assert datetime.fromisoformat(str(heartbeat["finished_at"])).tzinfo is not None
    target = tmp_path / AUDIT_HEARTBEAT_RELPATH
    assert target.is_file()
    assert (target.stat().st_mode & 0o777) == 0o644
    stored = json.loads(target.read_text(encoding="utf-8"))
    assert stored["severity"] == "OK"


def test_missing_morning_outcome_warns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit_mod, "trading_day", lambda day: True)
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: (_decision(DAY, 8, 31),))
    events = tmp_path / "ops" / "events"
    for job in EXPECTED_JOBS:
        if job != "morning":
            record_run_outcome(events, job, "OK", run_date=DAY, now=_morning())
    _write_status(tmp_path)
    heartbeat = run_daily_audit(tmp_path, today=DAY, now=_morning())
    assert heartbeat["severity"] == "WARNING"
    assert "경고" in str(heartbeat["subject"])
    assert any(item["key"] == "morning" for item in heartbeat["open_issues"])
    record_run_outcome(events, "morning", "NO_DECISION", run_date=DAY, now=_morning(), reason="x")
    heartbeat = run_daily_audit(tmp_path, today=DAY, now=_morning())
    assert any(item["key"] == "morning" for item in heartbeat["open_issues"])


def test_decision_and_late_seal_issues(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit_mod, "trading_day", lambda day: True)
    _record_all_ok(tmp_path, _morning())
    _write_status(tmp_path)
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: ())
    heartbeat = run_daily_audit(tmp_path, today=DAY, now=_morning())
    assert any(item["key"] == "decision" for item in heartbeat["open_issues"])
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: (_decision(DAY, 9, 4),))
    heartbeat = run_daily_audit(tmp_path, today=DAY, now=_morning())
    assert any(item["key"] == "late_seal" for item in heartbeat["open_issues"])

    def _broken(path: Path) -> tuple[()]:
        raise ValueError("broken link")

    monkeypatch.setattr("src.research.operate.read_chain", _broken)
    heartbeat = run_daily_audit(tmp_path, today=DAY, now=_morning())
    assert any(item["key"] == "decision" for item in heartbeat["open_issues"])


def test_divergence_bronze_and_backup_issues(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit_mod, "trading_day", lambda day: True)
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: (_decision(DAY, 8, 31),))
    _record_all_ok(tmp_path, _morning())
    _write_status(tmp_path, age_h=30.0)
    decisions, shadow, bronze = _workspace_paths(tmp_path)
    assert decisions.name == "decisions"
    assert shadow.name == "shadow"
    shadow.mkdir(parents=True, exist_ok=True)
    fresh = shadow / "official" / "divergence-2026-10-08.json"
    fresh.parent.mkdir(parents=True, exist_ok=True)
    fresh.write_text("{}", encoding="utf-8")
    ghost = shadow / "official" / "divergence-2026-10-09.json"
    ghost.mkdir(parents=True, exist_ok=True)
    stale = shadow / "official" / "divergence-2026-10-06.json"
    stale.write_text("{}", encoding="utf-8")
    old_stamp = (_morning() - timedelta(days=3)).timestamp()
    os.utime(stale, (old_stamp, old_stamp))
    kind = bronze / "daily_market"
    kind.mkdir(parents=True, exist_ok=True)
    loose = kind / "loose.bin"
    loose.write_bytes(b"x" * 8)
    loose_stamp = (_morning() - timedelta(days=20)).timestamp()
    os.utime(loose, (loose_stamp, loose_stamp))
    dangling = kind / "gone.bin"
    os.symlink(tmp_path / "absent-target.bin", dangling)
    heartbeat = run_daily_audit(tmp_path, today=DAY, now=_morning())
    keys = {item["key"] for item in heartbeat["open_issues"]}
    assert {"divergence", "bronze_loose"} <= keys
    assert _fresh_divergences(shadow, DAY - timedelta(days=1)) == ["divergence-2026-10-08.json"]
    assert _stale_loose_bronze(bronze, _morning()) == ["daily_market/loose.bin"]
    assert _stale_loose_bronze(tmp_path / "missing", _morning()) == []
    assert _fresh_divergences(tmp_path / "missing", DAY) == []


def test_loose_bronze_pending_prune_is_not_stale(tmp_path: Path) -> None:
    kind = tmp_path / "daily_market"
    kind.mkdir()
    now = _morning()
    for name, age in (
        ("pending.bin", BRONZE_PRUNE_AFTER + timedelta(hours=19)),
        ("survivor.bin", BRONZE_PRUNE_AFTER + timedelta(days=1, minutes=1)),
    ):
        path = kind / name
        path.write_bytes(b"x")
        stamp = (now - age).timestamp()
        os.utime(path, (stamp, stamp))
    assert _stale_loose_bronze(tmp_path, now) == ["daily_market/survivor.bin"]


def test_backup_issue_branches(tmp_path: Path) -> None:
    moment = _morning()
    assert _backup_issue(tmp_path / "absent.json", moment) is not None
    target = _write_status(tmp_path, broken=True)
    assert _backup_issue(target, moment) is not None
    target.write_text(json.dumps({"rc": 0}), encoding="utf-8")
    assert _backup_issue(target, moment) is not None
    naive = tmp_path / "naive.json"
    naive.write_text(json.dumps({"finished_at": "2026-10-08T01:00:00", "rc": 0}), encoding="utf-8")
    assert _backup_issue(naive, moment) is not None
    target = _write_status(tmp_path, rc=2)
    assert _backup_issue(target, moment) is not None
    target = _write_status(tmp_path, age_h=30.0)
    assert _backup_issue(target, moment) is not None
    target = _write_status(tmp_path)
    assert _backup_issue(target, moment) is None
    assert _backup_issue(target, moment.replace(tzinfo=None)) is None


def test_footprint_breach_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit_mod, "trading_day", lambda day: True)
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: (_decision(DAY, 8, 31),))
    _record_all_ok(tmp_path, _morning())
    _write_status(tmp_path)
    assert _measure_data_root_bytes(tmp_path) > 0
    assert _measure_data_root_bytes(tmp_path / "absent") == 0
    blocked = tmp_path / "blocked"
    blocked.mkdir()
    (blocked / "f.bin").write_bytes(b"x")
    blocked.chmod(0o000)
    try:
        assert _measure_data_root_bytes(tmp_path) >= 0
    finally:
        blocked.chmod(0o755)
    monkeypatch.setattr(audit_mod, "_measure_data_root_bytes", lambda root: 9 * 1024**3)
    heartbeat = run_daily_audit(tmp_path, today=DAY, now=_morning())
    assert not any(item["key"] == "footprint" for item in heartbeat["open_issues"])
    monkeypatch.setattr(audit_mod, "_measure_data_root_bytes", lambda root: 11 * 1024**3)
    heartbeat = run_daily_audit(tmp_path, today=DAY, now=_morning())
    assert any(item["key"] == "footprint" for item in heartbeat["open_issues"])


def test_closed_day_checks_only_backup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit_mod, "trading_day", lambda day: False)
    saturday = date(2026, 10, 10)
    _write_status(tmp_path)
    heartbeat = run_daily_audit(tmp_path, today=saturday, now=_morning())
    assert heartbeat["severity"] == "HOLIDAY_SKIP"
    assert heartbeat["day_kind"] == "closed"
    assert heartbeat["open_issues"] == []
    assert "경고" not in str(heartbeat["subject"])
    _write_status(tmp_path, age_h=30.0)
    heartbeat = run_daily_audit(tmp_path, today=saturday, now=_morning())
    assert heartbeat["severity"] == "HOLIDAY_SKIP"
    assert "경고" in str(heartbeat["subject"])
    assert any(item["key"] == "backup" for item in heartbeat["open_issues"])


def test_stat_failure_skips_divergence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shadow = tmp_path / "shadow"
    shadow.mkdir(parents=True, exist_ok=True)
    target = shadow / "divergence-2026-10-08.json"
    target.write_text("{}", encoding="utf-8")
    real_stat = Path.stat

    def _boom(self: Path, *args: object, **kwargs: object) -> object:
        if self.name.startswith("divergence-"):
            raise OSError("gone")
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", _boom)
    assert _fresh_divergences(shadow, DAY - timedelta(days=1)) == []


def test_naive_sealed_at_and_now(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit_mod, "trading_day", lambda day: True)
    naive_decision = SimpleNamespace(
        data_session=DAY - timedelta(days=1),
        execution_session=DAY,
        sealed_at=datetime(DAY.year, DAY.month, DAY.day, 8, 31),
    )
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: (naive_decision,))
    _record_all_ok(tmp_path, _morning())
    _write_status(tmp_path)
    heartbeat = run_daily_audit(tmp_path, today=DAY, now=_morning().replace(tzinfo=None))
    assert heartbeat["severity"] == "OK"


def test_corrupt_events_still_write_warning_heartbeat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit_mod, "trading_day", lambda day: True)
    events = tmp_path / "ops" / "events" / "2026-10" / "2026-10-08.jsonl"
    events.parent.mkdir(parents=True)
    events.write_text('{"truncated":', encoding="utf-8")
    result = run_daily_audit(tmp_path, today=DAY, now=_morning())
    assert result["severity"] == "WARNING"
    assert any(issue["key"] == "events" for issue in result["open_issues"])
    status = _write_status(tmp_path, age_h=-1.0)
    assert _backup_issue(status, _morning()) == "backup timestamp is in the future"


def test_heartbeat_carries_undelivered_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit_mod, "trading_day", lambda day: True)
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: (_decision(DAY, 8, 31),))
    _record_all_ok(tmp_path, _morning())
    _write_status(tmp_path)
    assert run_daily_audit(tmp_path, today=DAY, now=_morning(), undelivered_alerts=2)["undelivered_alerts"] == 2
    assert run_daily_audit(tmp_path, today=DAY, now=_morning())["undelivered_alerts"] == 0
    assert run_daily_audit(tmp_path, today=DAY, now=_morning(), undelivered_alerts=-1)["undelivered_alerts"] == 0


def test_backup_page_needs_two_days_not_26_hours(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit_mod, "trading_day", lambda day: False)
    saturday = date(2026, 10, 10)
    _write_status(tmp_path, age_h=30.0)
    heartbeat = run_daily_audit(tmp_path, today=saturday, now=_morning())
    assert [item["key"] for item in heartbeat["open_issues"]] == ["backup"]
    assert heartbeat["critical_incidents"] == []
    _write_status(tmp_path, rc=1, age_h=48.0)
    heartbeat = run_daily_audit(tmp_path, today=saturday, now=_morning())
    assert [item["key"] for item in heartbeat["open_issues"]] == ["backup", "backup_stale"]
    assert heartbeat["critical_incidents"] == ["backup_stale"]
    _write_status(tmp_path, broken=True)
    assert run_daily_audit(tmp_path, today=saturday, now=_morning())["critical_incidents"] == []
    (tmp_path / "state" / "lake_backup_status.json").write_text("[]", encoding="utf-8")
    assert run_daily_audit(tmp_path, today=saturday, now=_morning())["critical_incidents"] == []


def test_failure_streak_becomes_critical_issue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.ops.alert_policy import record_unit_failure

    monkeypatch.setattr(audit_mod, "trading_day", lambda day: True)
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: (_decision(DAY, 8, 31),))
    _record_all_ok(tmp_path, _morning())
    _write_status(tmp_path)
    for offset in (2, 1, 0):
        record_unit_failure(tmp_path, unit="kse-auction-open.service", result="exit-code", exit_status="1",
                            cause="c", now=_morning() - timedelta(days=offset))
    record_run_outcome(tmp_path / "ops" / "events", "auction_open", "NO_DECISION", run_date=DAY, now=_morning())
    heartbeat = run_daily_audit(tmp_path, today=DAY, now=_morning())
    assert {"key": "auction_open_streak", "text": "auction_open failed 3 consecutive run days"} in heartbeat["open_issues"]
    assert heartbeat["critical_incidents"] == ["auction_open_streak"]


def _credential_registry(path: Path, entries: dict[str, int], *, estimated: str = "") -> Path:
    blocks = ['schema = "credential-registry.v1"']
    for name, days in entries.items():
        confidence = "estimated" if name == estimated else "confirmed"
        blocks.append(
            "[[credential]]\n"
            f'name = "{name}"\nprovider = "p"\nstore = "quant-secrets/kse-alert.env"\nenv_vars = ["X"]\n'
            'consumers = ["kse"]\nstatus = "active"\n'
            f'confidence = "{confidence}"\nexpires_on = {(DAY + timedelta(days=days)).isoformat()}\n'
            'basis = "b"\nrenew_hint = "h"\n'
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(blocks), encoding="utf-8")
    return path


def _healthy_trading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit_mod, "trading_day", lambda day: True)
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: (_decision(DAY, 8, 31),))
    _record_all_ok(tmp_path, _morning())
    _write_status(tmp_path)


def _credential_keys(heartbeat: dict[str, object]) -> dict[str, str]:
    return {item["key"]: item["text"] for item in heartbeat["open_issues"]}  # type: ignore[index]


def test_notice_on_30_and_14_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _healthy_trading(tmp_path, monkeypatch)
    registry = _credential_registry(tmp_path / "reg.toml", {"N30": 30, "N14": 14, "N20": 20, "N8": 8})
    heartbeat = run_daily_audit(tmp_path, today=DAY, now=_morning(), registry_path=registry)
    issues = _credential_keys(heartbeat)
    assert "credential_expiry" not in issues
    notice = issues["credential_expiry_notice"]
    assert "N30 d30 " in notice
    assert "N14 d14 " in notice
    assert "N20" not in notice
    assert "N8" not in notice
    assert heartbeat["critical_incidents"] == []


def test_page_window_issue_and_incident(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _healthy_trading(tmp_path, monkeypatch)
    registry = _credential_registry(
        tmp_path / "reg.toml", {"P7": 7, "P0": 0, "PM3": -3, "NOTICE": 30}
    )
    heartbeat = run_daily_audit(tmp_path, today=DAY, now=_morning(), registry_path=registry)
    issues = _credential_keys(heartbeat)
    assert "credential_expiry_notice" not in issues
    listed = issues["credential_expiry"]
    assert "P7 d7 " in listed
    assert "P0 d0 " in listed
    assert "PM3 d-3 " in listed
    assert "NOTICE" not in listed
    assert heartbeat["critical_incidents"] == ["credential_expiry"]
    assert heartbeat["severity"] == "WARNING"


def test_registry_problem_is_warning_not_crash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _healthy_trading(tmp_path, monkeypatch)
    missing = run_daily_audit(tmp_path, today=DAY, now=_morning(), registry_path=tmp_path / "absent.toml")
    assert _credential_keys(missing)["credential_registry"] == "registry unreadable: FileNotFoundError"
    assert missing["critical_incidents"] == []
    assert (tmp_path / audit_mod.AUDIT_HEARTBEAT_RELPATH).is_file()

    broken = tmp_path / "broken.toml"
    broken.write_text("schema = [unterminated", encoding="utf-8")
    invalid = run_daily_audit(tmp_path, today=DAY, now=_morning(), registry_path=broken)
    assert _credential_keys(invalid)["credential_registry"].startswith("registry unreadable: ")
    assert invalid["critical_incidents"] == []


def test_no_registry_path_means_no_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _healthy_trading(tmp_path, monkeypatch)
    registry = _credential_registry(tmp_path / "reg.toml", {"P0": 0})
    heartbeat = run_daily_audit(tmp_path, today=DAY, now=_morning())
    assert heartbeat["open_issues"] == []
    assert heartbeat["critical_incidents"] == []
    assert registry.is_file()


def test_closed_day_still_checks_expiry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit_mod, "trading_day", lambda day: False)
    _write_status(tmp_path)
    registry = _credential_registry(tmp_path / "reg.toml", {"HOL3": 3})
    heartbeat = run_daily_audit(tmp_path, today=DAY, now=_morning(), registry_path=registry)
    assert heartbeat["day_kind"] == "closed"
    assert heartbeat["severity"] == "HOLIDAY_SKIP"
    assert "credential_expiry" in _credential_keys(heartbeat)
    assert heartbeat["critical_incidents"] == ["credential_expiry"]


def test_issue_texts_have_no_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _healthy_trading(tmp_path, monkeypatch)
    registry = _credential_registry(tmp_path / "reg.toml", {"NAMEX": 7}, estimated="NAMEX")
    heartbeat = run_daily_audit(tmp_path, today=DAY, now=_morning(), registry_path=registry)
    assert _credential_keys(heartbeat)["credential_expiry"] == (
        f"NAMEX d7 {(DAY + timedelta(days=7)).isoformat()}(추정)"
    )


def test_far_expiry_is_silent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _healthy_trading(tmp_path, monkeypatch)
    registry = _credential_registry(tmp_path / "reg.toml", {"FAR": 120})
    heartbeat = run_daily_audit(tmp_path, today=DAY, now=_morning(), registry_path=registry)
    assert heartbeat["open_issues"] == []
    assert heartbeat["critical_incidents"] == []


def _record_morning(root: Path, elapsed_s: float) -> None:
    record_run_outcome(
        root / "ops" / "events", "morning", "OK", run_date=DAY, now=_morning(), metrics={"elapsed_s": elapsed_s},
    )


def _budget_audit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, elapsed_s: float, sealed: tuple[int, int]) -> dict:
    monkeypatch.setattr(audit_mod, "trading_day", lambda day: True)
    _record_all_ok(tmp_path, _morning())
    _write_status(tmp_path)
    _record_morning(tmp_path, elapsed_s)
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: (_decision(DAY, *sealed),))
    return run_daily_audit(tmp_path, today=DAY, now=_morning())


def test_budget_issue_on_slow_morning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    heartbeat = _budget_audit(tmp_path, monkeypatch, 0.85 * 1800, (8, 45))
    issues = [item for item in heartbeat["open_issues"] if item["key"] == "morning_budget"]
    assert len(issues) == 1
    assert "1530s" in issues[0]["text"]
    assert "morning_budget" in heartbeat["critical_incidents"]
    assert audit_incidents(heartbeat["open_issues"]) == (IncidentKind.MORNING_BUDGET,)


def test_budget_issue_on_thin_seal_margin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    heartbeat = _budget_audit(tmp_path, monkeypatch, 600, (8, 55))
    assert [item["key"] for item in heartbeat["open_issues"]].count("morning_budget") == 1


def test_no_budget_issue_on_normal_morning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    heartbeat = _budget_audit(tmp_path, monkeypatch, 0.5 * 1800, (8, 45))
    assert not any(item["key"] == "morning_budget" for item in heartbeat["open_issues"])


def test_no_budget_issue_without_event(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: (_decision(DAY, 8, 55),))
    assert _morning_budget_issues(tmp_path / "ops" / "events", tmp_path / "decisions", DAY, DEFAULT_ALERT_POLICY) == []


def test_latest_run_event_keeps_metrics(tmp_path: Path) -> None:
    events = tmp_path / "ops" / "events"
    assert load_latest_run_event(events, DAY, "morning") is None
    _record_morning(tmp_path, 100.0)
    _record_morning(tmp_path, 200.0)
    latest = load_latest_run_event(events, DAY, "morning")
    assert latest is not None
    assert latest["metrics"] == {"elapsed_s": 200.0}


def test_budget_text_carries_phase_timings_and_unknown_seal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    record_run_outcome(
        tmp_path / "ops" / "events", "morning", "OK", run_date=DAY, now=_morning(),
        metrics={"elapsed_s": 1600.0, "build_s": 900.0, "decide_s": 30.0, "shadow_s": 12.5},
    )
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: ())
    issues = _morning_budget_issues(tmp_path / "ops" / "events", tmp_path / "decisions", DAY, DEFAULT_ALERT_POLICY)
    assert [key for key, _ in issues] == ["morning_budget"]
    text = issues[0][1]
    assert "build_s=900.0s" in text
    assert "shadow_s=12.5s" in text
    assert "seal time unknown" in text


def _record_collect_only_day(root: Path, auction_outcome: str, reason: str, metrics: dict[str, object]) -> None:
    events = root / "ops" / "events"
    for job in EXPECTED_JOBS:
        if job == "morning":
            record_run_outcome(events, job, "NO_DECISION", run_date=DAY, now=_morning())
        elif job == "auction_open":
            record_run_outcome(events, job, auction_outcome, run_date=DAY, now=_morning(), reason=reason, metrics=metrics)
        else:
            record_run_outcome(events, job, "OK", run_date=DAY, now=_morning())


def test_audit_collect_only_ok_is_not_an_issue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit_mod, "trading_day", lambda day: True)
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: ())
    _record_collect_only_day(
        tmp_path, "OK", "collect_only:no_decision",
        {"mode": "collect_only", "slots_captured": 5, "slots_expected": 5, "failed": {}, "persist_error": None,
         "unresolved": []},
    )
    _write_status(tmp_path)
    heartbeat = run_daily_audit(tmp_path, today=DAY, now=_morning())
    keys = {item["key"] for item in heartbeat["open_issues"]}
    assert {"morning", "decision"} <= keys
    assert "auction_open" not in keys


def test_audit_collect_only_degraded_is_an_issue(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit_mod, "trading_day", lambda day: True)
    monkeypatch.setattr("src.research.operate.read_chain", lambda path: ())
    _record_collect_only_day(
        tmp_path, "DEGRADED", "collect_only:no_decision,slots_incomplete",
        {"mode": "collect_only", "slots_captured": 4, "slots_expected": 5, "failed": {}, "persist_error": None,
         "unresolved": []},
    )
    _write_status(tmp_path)
    heartbeat = run_daily_audit(tmp_path, today=DAY, now=_morning())
    texts = [item["text"] for item in heartbeat["open_issues"] if item["key"] == "auction_open"]
    assert any("auction_open ended DEGRADED" in text for text in texts)
