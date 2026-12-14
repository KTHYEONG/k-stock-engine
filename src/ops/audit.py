"""Daily audit over outcome events and artefacts with a dashboard heartbeat."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Final

from src.core.time import KRX_TZ
from src.data.runtime import resolve_data_runtime
from src.ops.alert_policy import (
    DEFAULT_ALERT_POLICY,
    AlertPolicy,
    audit_incidents,
    backup_is_stale,
    consecutive_failure_days,
    streak_issue_key,
)
from src.ops.credential_expiry import ExpiringCredential, load_kse_credentials
from src.ops.guards import trading_day
from src.ops.run_outcome import load_latest_run_event, load_run_outcomes

__all__ = ["AUDIT_HEARTBEAT_RELPATH", "BRONZE_PRUNE_AFTER", "EXPECTED_JOBS", "run_daily_audit"]

AUDIT_HEARTBEAT_RELPATH: Final = "ops/heartbeat/daily_audit.json"
EXPECTED_JOBS: Final[tuple[str, ...]] = ("collect_eve", "collect_dbsec", "morning", "auction_open", "backup")

_BACKUP_MAX_AGE: Final = timedelta(hours=26)
BRONZE_PRUNE_AFTER: Final = timedelta(days=14)
# The audit runs ~19h after the daily prune, so files just past the prune age at audit
# time are legitimately pending; only a file that survived a full prune cycle is stale.
_BRONZE_PRUNE_CYCLE: Final = timedelta(days=1)
_LOOSE_BRONZE_MAX_AGE: Final = BRONZE_PRUNE_AFTER + _BRONZE_PRUNE_CYCLE
_MAX_FOOTPRINT_BYTES: Final = 10 * 1024**3
_PACK_DIRNAME: Final = "_packs"
_CATALOG_DIRNAME: Final = "catalog"
_OPEN_HOUR: Final = 9


def _events_root(data_root: Path) -> Path:
    return Path(data_root) / "ops" / "events"


def _heartbeat_path(data_root: Path) -> Path:
    return Path(data_root) / AUDIT_HEARTBEAT_RELPATH


def _backup_status_path(data_root: Path) -> Path:
    return Path(data_root) / "state" / "lake_backup_status.json"


def _workspace_paths(data_root: Path) -> tuple[Path, Path, Path]:
    """Decisions dir, shadow dir and Bronze root for the configured scope."""
    runtime = resolve_data_runtime(data_root=Path(data_root))
    state_root = runtime.workspace.state_root
    return (state_root / "decisions", state_root / "shadow", runtime.workspace.bronze_root)


def _measure_data_root_bytes(root: Path) -> int:
    total = 0
    stack = [Path(root)]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=False):
                        total += entry.stat(follow_symlinks=False).st_size
        except OSError:
            continue
    return total


def _fresh_divergences(shadow_dir: Path, yesterday: date) -> list[str]:
    found: list[str] = []
    if not shadow_dir.is_dir():
        return found
    for path in sorted(shadow_dir.rglob("divergence-*.json")):
        try:
            if not path.is_file():
                continue
            stamp = datetime.fromtimestamp(path.stat().st_mtime, tz=KRX_TZ).date()
        except OSError:
            continue
        if stamp > yesterday:
            found.append(path.name)
    return found


def _stale_loose_bronze(bronze_root: Path, now: datetime) -> list[str]:
    stale: list[str] = []
    if not bronze_root.is_dir():
        return stale
    cutoff = now.timestamp() - _LOOSE_BRONZE_MAX_AGE.total_seconds()
    for folder, dirs, files in os.walk(bronze_root):
        dirs[:] = sorted(d for d in dirs if d not in (_PACK_DIRNAME, _CATALOG_DIRNAME))
        for name in sorted(files):
            path = Path(folder) / name
            try:
                if path.stat().st_mtime < cutoff:
                    stale.append(path.relative_to(bronze_root).as_posix())
            except OSError:
                continue
    return stale


def _backup_issue(status_path: Path, now: datetime) -> str | None:
    try:
        payload = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "backup status is missing or unreadable"
    try:
        finished = datetime.fromisoformat(str(payload["finished_at"]))
        rc = int(payload["rc"])
    except (KeyError, TypeError, ValueError):
        return "backup status is malformed"
    if finished.tzinfo is None:
        return "backup status finished_at is naive"
    moment = now if now.tzinfo is not None else now.replace(tzinfo=KRX_TZ)
    if rc != 0:
        return f"backup last finished with rc={rc}"
    if finished > moment:
        return "backup timestamp is in the future"
    if moment.astimezone(finished.tzinfo) - finished > _BACKUP_MAX_AGE:
        return "backup is older than 26 h"
    return None


def _backup_stale_issue(status_path: Path, now: datetime, policy: AlertPolicy) -> dict[str, str] | None:
    try:
        payload = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or not backup_is_stale(payload, now, policy):
        return None
    return {"key": "backup_stale", "text": "last successful backup is older than the stale limit"}


def _streak_issues(data_root: Path, today: date, policy: AlertPolicy) -> list[dict[str, str]]:
    issues: list[dict[str, str]] = []
    for unit, (job, _kind) in policy.streak_units.items():
        days = consecutive_failure_days(job, unit, today=today, data_root=data_root, policy=policy)
        if days >= policy.streak_threshold:
            issues.append({"key": streak_issue_key(job), "text": f"{job} failed {days} consecutive run days"})
    return issues


def _credential_label(item: ExpiringCredential) -> str:
    suffix = "(추정)" if item.estimated else ""
    return f"{item.name} d{item.days_left} {item.expires_on.isoformat()}{suffix}"


def _credential_issues(path: Path, today: date, policy: AlertPolicy) -> list[dict[str, str]]:
    try:
        entries = load_kse_credentials(path, today)
    except (ValueError, OSError) as exc:
        return [{"key": "credential_registry", "text": f"registry unreadable: {type(exc).__name__}"}]
    paged = [item for item in entries if item.days_left <= policy.credential_page_days]
    if paged:
        return [{"key": "credential_expiry", "text": ", ".join(_credential_label(item) for item in paged)}]
    noticed = [item for item in entries if item.days_left in policy.credential_notice_days]
    if noticed:
        return [{"key": "credential_expiry_notice", "text": ", ".join(_credential_label(item) for item in noticed)}]
    return []


def _decision_issues(decisions_dir: Path, today: date) -> list[tuple[str, str]]:
    from src.research.operate import read_chain

    try:
        chain = read_chain(Path(decisions_dir))
    except ValueError as exc:
        return [("decision", f"decision chain is broken: {type(exc).__name__}")]
    todays = [item for item in chain if item.execution_session == today]
    if not todays:
        return [("decision", "no sealed decision for today")]
    latest = max(todays, key=lambda item: item.sealed_at)
    sealed = latest.sealed_at if latest.sealed_at.tzinfo is not None else latest.sealed_at.replace(tzinfo=KRX_TZ)
    opened = datetime(today.year, today.month, today.day, _OPEN_HOUR, tzinfo=KRX_TZ)
    if sealed.astimezone(KRX_TZ) >= opened:
        return [("late_seal", "latest decision was sealed after the open")]
    return []


def _morning_budget_issues(
    events_root: Path, decisions_dir: Path, today: date, policy: AlertPolicy
) -> list[tuple[str, str]]:
    from src.research.operate import read_chain

    try:
        event = load_latest_run_event(Path(events_root), today, "morning")
        metrics = event.get("metrics") if event is not None else None
        if not isinstance(metrics, Mapping):
            return []
        elapsed = metrics.get("elapsed_s")
        if not isinstance(elapsed, int | float) or isinstance(elapsed, bool):
            return []
        sealed_times = [
            item.sealed_at if item.sealed_at.tzinfo is not None else item.sealed_at.replace(tzinfo=KRX_TZ)
            for item in read_chain(Path(decisions_dir))
            if item.execution_session == today
        ]
    except (ValueError, OSError, KeyError, TypeError):
        return []
    opened = datetime(today.year, today.month, today.day, _OPEN_HOUR, tzinfo=KRX_TZ)
    margin: timedelta | None = None
    if sealed_times:
        margin = opened - max(sealed_times).astimezone(KRX_TZ)
    budget = policy.morning_timeout.total_seconds()
    slow = elapsed >= budget * policy.morning_budget_warn_fraction
    thin = margin is not None and timedelta(0) < margin < policy.seal_margin_warn
    if not (slow or thin):
        return []
    parts = [f"morning run used {elapsed:.0f}s of the {budget:.0f}s budget"]
    timings = [
        f"{name}={metrics[name]:.1f}s"
        for name in ("build_s", "decide_s", "shadow_s")
        if isinstance(metrics.get(name), int | float) and not isinstance(metrics.get(name), bool)
    ]
    if timings:
        parts.append(", ".join(timings))
    parts.append(
        f"seal margin {margin.total_seconds() / 60:.1f} min before 09:00" if margin is not None
        else "seal time unknown"
    )
    return [("morning_budget", "; ".join(parts))]


def run_daily_audit(
    data_root: Path,
    *,
    today: date,
    now: datetime,
    undelivered_alerts: int = 0,
    policy: AlertPolicy = DEFAULT_ALERT_POLICY,
    registry_path: Path | None = None,
) -> dict[str, object]:
    """Check the day's outcomes and artefacts, write the heartbeat with its critical incidents, and return it."""
    root = Path(data_root)
    moment = now if now.tzinfo is not None else now.replace(tzinfo=KRX_TZ)
    queued = undelivered_alerts if isinstance(undelivered_alerts, int) and not isinstance(undelivered_alerts, bool) and undelivered_alerts >= 0 else 0
    open_issues: list[dict[str, str]] = []
    if registry_path is not None:
        open_issues.extend(_credential_issues(Path(registry_path), today, policy))
    if trading_day(today):
        day_kind = "trading"
        try:
            outcomes = load_run_outcomes(_events_root(root), today)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            outcomes = {}
            open_issues.append({"key": "events", "text": f"outcomes unreadable: {type(exc).__name__}"})
        for job in EXPECTED_JOBS:
            outcome = outcomes.get(job)
            if outcome is None:
                open_issues.append({"key": job, "text": f"no outcome for {job}"})
            elif outcome in ("DEGRADED", "NO_DECISION"):
                open_issues.append({"key": job, "text": f"{job} ended {outcome}"})
        decisions_dir, shadow_dir, bronze_root = _workspace_paths(root)
        open_issues.extend({"key": key, "text": text} for key, text in _decision_issues(decisions_dir, today))
        open_issues.extend(
            {"key": key, "text": text} for key, text in _morning_budget_issues(_events_root(root), decisions_dir, today, policy)
        )
        fresh = _fresh_divergences(shadow_dir, today - timedelta(days=1))
        if fresh:
            open_issues.append({"key": "divergence", "text": f"{len(fresh)} fresh divergence file(s)"})
        problem = _backup_issue(_backup_status_path(root), moment)
        if problem is not None:
            open_issues.append({"key": "backup", "text": problem})
        open_issues.extend(_streak_issues(root, today, policy))
        stale = _stale_loose_bronze(bronze_root, moment)
        if stale:
            open_issues.append({"key": "bronze_loose", "text": f"{len(stale)} loose Bronze file(s) older than 14 days"})
        if _measure_data_root_bytes(root) > _MAX_FOOTPRINT_BYTES:
            open_issues.append({"key": "footprint", "text": "data root is above 10 GiB"})
        severity = "OK" if not open_issues else "WARNING"
    else:
        day_kind = "closed"
        problem = _backup_issue(_backup_status_path(root), moment)
        if problem is not None:
            open_issues.append({"key": "backup", "text": problem})
        severity = "HOLIDAY_SKIP"
    stale_backup = _backup_stale_issue(_backup_status_path(root), moment, policy)
    if stale_backup is not None:
        open_issues.append(stale_backup)
    if open_issues:
        subject = f"kse 일일 감사 경고 {len(open_issues)}건: " + ", ".join(item["key"] for item in open_issues)
    elif day_kind == "closed":
        subject = "kse 일일 감사 휴장"
    else:
        subject = "kse 일일 감사 정상"
    heartbeat: dict[str, object] = {
        "schema_version": 1,
        "finished_at": moment.astimezone(KRX_TZ).isoformat(),
        "subject": subject,
        "severity": severity,
        "day_kind": day_kind,
        "snapshot_date": today.isoformat(),
        "undelivered_alerts": queued,
        "open_issues": open_issues,
        "critical_incidents": [kind.value for kind in audit_incidents(open_issues, policy)],
    }
    target = _heartbeat_path(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=str(target.parent), prefix=".daily_audit.", suffix=".tmp", delete=False
    ) as handle:
        handle.write(json.dumps(heartbeat, sort_keys=True, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    os.replace(temporary, target)
    os.chmod(target, 0o644)
    return heartbeat
