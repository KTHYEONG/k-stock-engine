"""Append-only per-day outcome events for scheduled operations jobs."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Final

from src.core.time import KRX_TZ
from src.ops.job_runtime import process_age_s

__all__ = ["OUTCOMES", "load_latest_run_event", "load_run_outcomes", "record_run_outcome"]

OUTCOMES: Final = ("OK", "DEGRADED", "NO_DECISION", "SKIPPED")

_MAX_REASON_CHARS: Final = 300
_PROGRESS_PHASE: Final = "progress"


def _wall_now() -> datetime:
    return datetime.now(KRX_TZ)


def record_run_outcome(
    events_root: Path,
    job: str,
    outcome: str,
    *,
    run_date: date,
    now: datetime,
    reason: str = "",
    metrics: Mapping[str, object] | None = None,
    phase: str | None = None,
) -> dict[str, object]:
    """Append one outcome event to ``events_root/<YYYY-MM>/<run_date>.jsonl`` and return it.

    Time fields: ``ts`` is the caller's moment, ``finished_at`` the write time, ``duration_s`` the process age at write.
    ``phase="progress"`` marks an intermediate marker that is not a final outcome.
    """
    if outcome not in OUTCOMES:
        raise ValueError(f"unknown outcome {outcome!r}")
    if not job or not job.strip():
        raise ValueError("job must be a non-empty name")
    if outcome == "SKIPPED" and not reason.strip():
        raise ValueError("SKIPPED outcome requires a reason")
    if phase is not None and phase != _PROGRESS_PHASE:
        raise ValueError(f"unknown phase {phase!r}")
    stamped = now if now.tzinfo is not None else now.replace(tzinfo=KRX_TZ)
    event: dict[str, object] = {
        "ts": stamped.astimezone(KRX_TZ).isoformat(timespec="seconds"),
        "job": job,
        "run_date": run_date.isoformat(),
        "outcome": outcome,
        "reason": reason[:_MAX_REASON_CHARS],
        "metrics": dict(metrics) if metrics is not None else {},
        "finished_at": _wall_now().isoformat(timespec="seconds"),
        "duration_s": process_age_s(),
    }
    if phase is not None:
        event["phase"] = phase
    target = Path(events_root) / run_date.strftime("%Y-%m") / f"{run_date.isoformat()}.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(event, sort_keys=True, ensure_ascii=False) + "\n"
    with target.open("a", encoding="utf-8") as handle:
        handle.write(line)
    return event


def _read_run_events(events_root: Path, run_date: date) -> list[dict[str, object]]:
    """Every outcome event recorded for the date, in file order."""
    target = Path(events_root) / run_date.strftime("%Y-%m") / f"{run_date.isoformat()}.jsonl"
    if not target.is_file():
        return []
    return [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_run_outcomes(events_root: Path, run_date: date) -> dict[str, str]:
    """Latest outcome per job for the date."""
    latest: dict[str, str] = {}
    for payload in _read_run_events(events_root, run_date):
        latest[str(payload["job"])] = str(payload["outcome"])
    return latest


def load_latest_run_event(events_root: Path, run_date: date, job: str) -> Mapping[str, object] | None:
    """Latest full outcome event (including ``metrics``) of ``job`` for the date, or None."""
    latest: Mapping[str, object] | None = None
    for payload in _read_run_events(events_root, run_date):
        if str(payload["job"]) == job:
            latest = payload
    return latest
