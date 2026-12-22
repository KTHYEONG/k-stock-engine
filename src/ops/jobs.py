"""Scheduled entrypoints: evening collection, morning seal and Drive backup."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import multiprocessing
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from multiprocessing.connection import Connection
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, Any, Final, Literal

from src.config.secrets import read_secret
from src.core.pit import PITDataError
from src.core.time import KRX_TZ
from src.ops.audit import BRONZE_PRUNE_AFTER, run_daily_audit
from src.ops.guards import (
    DEFAULT_MIN_AVAILABLE_MB,
    DEFAULT_MIN_FREE_DISK_GB,
    GuardRefused,
    exclusive_run_lock,
    require_headroom,
    trading_day,
)
from src.ops.job_runtime import JobTerminated, configure_job_logging, install_termination_handler
from src.ops.run_outcome import record_run_outcome

if TYPE_CHECKING:
    import polars as pl

    from src.data.broker_grant import BrokerGrant
    from src.data.broker_seal_eligibility import BrokerSealPolicy
    from src.data.pipeline_graph import CollectionStepReport
    from src.data.receipt_catalog import ReceiptCatalog, ReceiptIndexEntry
    from src.data.runtime import DataRuntime
    from src.ops.alert_policy import IncidentKind
    from src.ops.alerts import AlertSender

__all__ = [
    "CLOSE_COLLECT_STEPS",
    "DBSEC_COLLECT_STEPS",
    "DEFERRED_EXIT",
    "EVENING_COLLECT_STEPS",
    "EVENING_DEFERRED_BUILD_KINDS",
    "KRX_COLLECT_STEPS",
    "MORNING_LATE_JOB",
    "MORNING_LOCK_RELPATH",
    "MORNING_RELAY_JOBS",
    "POLL_INTERVAL_S",
    "alert",
    "alert_drain",
    "audit",
    "backup",
    "backup_gc",
    "collect_close",
    "collect_dbsec",
    "collect_eve",
    "main",
    "morning",
    "morning_late",
    "weekly_report",
]

_LOG = logging.getLogger(__name__)


def _log_job_failure(job: str, exc: BaseException) -> None:
    """Log the swallowed job exception with its traceback; the job record keeps only the class name."""
    _LOG.error("[OPS] command=%s status=DEGRADED reason=%s", job, type(exc).__name__, exc_info=exc)

EVENING_COLLECT_STEPS: Final[frozenset[str]] = frozenset(
    {
        "dart_corp_codes",
        "dart_disclosures",
        "dart_facts",
        "dividend_decisions",
        "earnings_releases",
        "kind_notice_search",
        "kind_notice_documents",
        "ls_investor_flow",
        "kis_investor_flow",
        "kis_industry",
        "kis_stock_master",
    }
)
EVENING_DEFERRED_BUILD_KINDS: Final[frozenset[str]] = frozenset({
    "ordinary_universe", "daily_market", "hedge_series", "trend_series", "cash_series",
    "market_panel", "reference_benchmarks", "market_actions",
})
KIS_MASTER_COLLECT_STEPS: Final[frozenset[str]] = frozenset({"kis_stock_master"})
KRX_COLLECT_STEPS: Final[frozenset[str]] = frozenset(
    {
        "krx_daily_market",
        "krx_security_master",
        "krx_hedge_series",
        "krx_trend_series",
        "krx_cash_series",
    }
)
DBSEC_COLLECT_STEPS: Final[frozenset[str]] = frozenset(
    {
        "dbsec_ticker_master",
        "dbsec_daily_chart",
        "dbsec_closing_bar",
        "ls_quote_master",
        "ls_daily_quote",
        "dbsec_series_chart",
    }
)
CLOSE_COLLECT_STEPS: Final[frozenset[str]] = frozenset({"ls_close_quote"})
MORNING_RELAY_JOBS: Final[tuple[str, ...]] = ("kind_notice_search", "kind_notice_documents")
POLL_INTERVAL_S: Final = 60.0
_SEAL_TAIL_SESSIONS: Final = 800

_DEADLINE_HOUR: Final = 8
_DEADLINE_MINUTE: Final = 55
_SEAL_RESERVE: Final = timedelta(minutes=15)
_LATE_SEAL_HOUR: Final = 9
# Host exit-code contract (C1): units list SuccessExitStatus=75, so a deferral never fires OnFailure.
DEFERRED_EXIT: Final = 75
MORNING_LOCK_RELPATH: Final = "ops/locks/morning.lock"
MORNING_LATE_JOB: Final = "morning_late"
PREBUILD_JOB: Final = "prebuild"


def _events_root(data_root: Path) -> Path:
    return Path(data_root) / "ops" / "events"


def _aware(moment: datetime) -> datetime:
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=KRX_TZ)


def _record(
    data_root: Path,
    job: str,
    outcome: str,
    run_date: date,
    moment: datetime,
    reason: str = "",
    metrics: Mapping[str, object] | None = None,
) -> None:
    record_run_outcome(
        _events_root(data_root), job, outcome, run_date=run_date, now=_aware(moment), reason=reason, metrics=metrics
    )


def _peak_rss_mb() -> float:
    with contextlib.suppress(Exception):
        import resource

        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    return 0.0  # pragma: no cover - Linux always provides resource


def _log_morning_phase(name: str, started: float) -> None:
    """One journal line per morning phase; the events record keeps the same timings."""
    from src.data.pipeline_graph import peak_rss_label  # lazy: keeps polars out of the small ops jobs

    _LOG.info(
        "[SYS] stage=morning_phase name=%s elapsed_s=%.1f peak_rss_mb=%s",
        name, time.monotonic() - started, peak_rss_label(),
    )


def _node_peak_metrics(report: object) -> dict[str, float]:
    """Per-node peak RSS in MB, rounded for events; empty when unavailable."""
    try:
        raw = getattr(report, "node_peak_rss_mb", {})
        if not isinstance(raw, Mapping):
            return {}
        return {str(kind): round(float(value), 1) for kind, value in dict(raw).items()}
    except Exception:
        return {}


def _collection_step_metrics(report: object, job: str) -> dict[str, object]:
    """``{job: {status, done, pending_left, requests_used}}`` from the refresh collection summary; empty when absent."""
    for item in getattr(report, "collection", ()) or ():
        if isinstance(item, Mapping) and item.get("job") == job:
            return {job: {key: item.get(key) for key in ("status", "done", "pending_left", "requests_used")}}
    return {}


def _collection_pending(report: object) -> dict[str, int]:
    """``{job: pending_left}`` for collection steps that ended with a positive backlog, sorted by job."""
    pending = {
        str(item.get("job")): left
        for item in getattr(report, "collection", ()) or ()
        if isinstance(item, Mapping)
        and isinstance(left := item.get("pending_left"), int) and not isinstance(left, bool) and left > 0
    }
    return dict(sorted(pending.items()))


def _guard_headroom(data_root: Path) -> GuardRefused | None:
    try:
        require_headroom(
            min_available_mb=DEFAULT_MIN_AVAILABLE_MB,
            min_free_disk_gb=DEFAULT_MIN_FREE_DISK_GB,
            data_root=Path(data_root),
        )
    except GuardRefused as exc:
        return exc
    return None


def _previous_session(day: date) -> date:
    from src.core.krx_calendar import xkrx_calendar_through

    ordered = sorted({moment.astimezone(KRX_TZ).date() for moment in xkrx_calendar_through(day).sessions})
    try:
        pos = ordered.index(day)
    except ValueError as exc:
        raise PITDataError(f"{day.isoformat()} is not an XKRX session") from exc
    if pos == 0:
        raise PITDataError(f"no XKRX session before {day.isoformat()}")
    return ordered[pos - 1]


def _run_refresh(
    data_root: Path,
    *,
    decision_time: datetime,
    collect: bool,
    collect_steps: frozenset[str] | None,
    deferred_build_kinds: frozenset[str] | None = None,
) -> object:
    from dataclasses import replace

    from src.data.pipeline_graph import build_refresh_context, refresh_scope
    from src.data.runtime import resolve_data_runtime

    runtime = resolve_data_runtime(data_root=Path(data_root))
    ctx = build_refresh_context(runtime, decision_time=_aware(decision_time))
    if deferred_build_kinds is not None:
        ctx = replace(ctx, deferred_build_kinds=deferred_build_kinds)
    elif collect_steps == EVENING_COLLECT_STEPS:
        ctx = replace(ctx, deferred_build_kinds=EVENING_DEFERRED_BUILD_KINDS)
    return refresh_scope(
        ctx, collect=collect, dry_run=False, emit=lambda payload: _LOG.debug("refresh %s", dict(payload)),
        collect_steps=collect_steps,
    )


def _data_session_present(data_root: Path, session: date) -> bool:
    from src.data.receipt_catalog import EvidenceStatus, ReceiptCatalog
    from src.data.runtime import resolve_data_runtime

    try:
        runtime = resolve_data_runtime(data_root=Path(data_root))
        catalog = ReceiptCatalog(runtime.workspace.bronze_root / "catalog")
        receipt = catalog.latest(source="krx_daily_market", natural_keys={session.isoformat()}).get(session.isoformat())
        return receipt is not None and receipt.status == EvidenceStatus.SUCCESS
    except PITDataError:
        return False
    return False


def _load_broker_seal_policy_safe() -> BrokerSealPolicy | None:
    from src.config import load_runtime_config
    from src.data.broker_seal_eligibility import load_broker_seal_policy

    try:
        return load_broker_seal_policy(load_runtime_config().broker_seal)
    except (OSError, ValueError):
        return None


def _active_broker_grant(data_root: Path) -> BrokerGrant | None:
    """The unresolved broker grant (a KRX-absent session sealed from broker evidence); never raises."""
    from src.data.broker_grant import GRANT_DIR, load_active_grant, load_active_grants
    from src.data.broker_seal_eligibility import is_broker_primary
    from src.data.receipt_catalog import ReceiptCatalog
    from src.data.runtime import resolve_data_runtime

    try:
        runtime = resolve_data_runtime(data_root=Path(data_root))
        state_root = runtime.workspace.state_root
        if not (Path(state_root) / GRANT_DIR).is_dir():
            return None
        catalog = ReceiptCatalog(runtime.workspace.bronze_root / "catalog")
        policy = _load_broker_seal_policy_safe()
        if policy is not None and is_broker_primary(policy, datetime.now(KRX_TZ).date()):
            grants = load_active_grants(state_root=state_root, catalog=catalog)
            return grants[-1] if grants else None
        return load_active_grant(state_root=state_root, catalog=catalog)
    except (PITDataError, OSError):
        return None


def _silver_lag_session(data_root: Path, today: date) -> date | None:
    """The lagging session (the active broker grant before cutover, else the previous session when Silver's universe ends before it); never raises."""
    from src.data.broker_seal_eligibility import is_broker_primary
    from src.data.dataset_registry import DatasetRegistry
    from src.data.datasets import universe_sessions
    from src.data.runtime import resolve_data_runtime

    policy = _load_broker_seal_policy_safe()
    primary = policy is not None and is_broker_primary(policy, today)
    if not primary:
        broker_grant = _active_broker_grant(data_root)
        if broker_grant is not None:
            return broker_grant.session
    try:
        runtime = resolve_data_runtime(data_root=Path(data_root))
        universe_id = DatasetRegistry(runtime.workspace.state_root).require("ordinary_universe")
        _, sessions = universe_sessions(runtime.workspace.silver_root, universe_id)
        expected = _previous_session(today)
    except (PITDataError, OSError):
        return None
    if not sessions or sessions[-1] >= expected:
        return None
    return expected


def _catchup_build(data_root: Path, *, decision_time: datetime) -> None:
    """Build only ordinary_universe and daily_market; every other scope kind stays deferred."""
    from src.data.pipeline_graph import SCOPE_GRAPH

    catchup_kinds = frozenset({"ordinary_universe", "daily_market"})
    deferred = frozenset(node.kind for node in SCOPE_GRAPH) - catchup_kinds
    _run_refresh(
        data_root, decision_time=decision_time, collect=False, collect_steps=frozenset(),
        deferred_build_kinds=deferred,
    )


def _reconcile_broker(data_root: Path, grant: BrokerGrant) -> dict[str, object]:
    """Compare the rebuilt KRX partition of a broker-sealed session with its panel; never raises."""
    import polars as pl

    from src.config import load_runtime_config
    from src.data import broker_daily_panel as panel
    from src.data import broker_seal_eligibility as seal
    from src.data.dataset_registry import DatasetRegistry
    from src.data.receipt_catalog import ReceiptCatalog
    from src.data.runtime import resolve_data_runtime

    iso = grant.session.isoformat()
    try:
        runtime = resolve_data_runtime(data_root=Path(data_root))
        workspace = runtime.workspace
        policy = seal.load_broker_seal_policy(load_runtime_config().broker_seal)
        dataset_id = DatasetRegistry(workspace.state_root).require("daily_market")
        krx = _silver_session_frame(workspace.silver_root, dataset_id, grant.session)
        if krx is None:
            raise PITDataError(f"KRX daily-market partition is missing for {iso}")
        report = panel.reconcile_broker_session(
            broker=pl.read_parquet(grant.panel_path), krx=krx,
            catalog=ReceiptCatalog(workspace.bronze_root / "catalog"),
            session=grant.session, previous=grant.universe_carry_from,
        )
        panel.write_broker_reconciled(report, state_root=workspace.state_root, session=grant.session)
    except Exception as exc:
        _LOG.warning("[DATA] stage=broker_reconcile status=FAILED session=%s error=%s", iso, type(exc).__name__)
        return {"broker_reconcile_error": type(exc).__name__}
    close_eq, base_eq = report["close_eq_rate"], report["base_eq_rate"]
    _LOG.info(
        "[DATA] stage=broker_reconcile session=%s close_eq=%s base_eq=%s new_listing_excluded=%s",
        iso, close_eq, base_eq, report["new_listing_excluded"],
    )
    failed = _reconcile_failures(report, policy)
    result: dict[str, object] = {"broker_reconciled": iso, "new_listing_excluded": report["new_listing_excluded"]}
    if failed:
        result.update({"broker_krx_mismatch": True, "broker_mismatch_fields": failed})
        _LOG.warning("[DATA] stage=broker_reconcile status=MISMATCH session=%s fields=%s", iso, ",".join(failed))
    return result


_EXACT_RATE: Final = 1.0


def _reconcile_failures(report: Mapping[str, object], policy: BrokerSealPolicy) -> list[str]:
    """Equality fields below their minimum; a missing rate (nothing compared) counts as a failure."""
    minima: tuple[tuple[str, float], ...] = (
        ("base_eq_rate", _EXACT_RATE),
        ("close_eq_rate", _EXACT_RATE),
        ("high_eq_rate", policy.ohlc_eq_min),
        ("low_eq_rate", policy.ohlc_eq_min),
        ("price_state_eq_rate", policy.ohlc_eq_min),
    )
    failed: list[str] = []
    for field, minimum in minima:
        rate = report.get(field)
        if not isinstance(rate, (int, float)) or rate < minimum:
            failed.append(field)
    return failed


def _run_catchup(data_root: Path, today: date, moment: datetime) -> dict[str, object]:
    """Close a Silver lag before evening collection: collect the lagging KRX session once, then rebuild; never raises."""
    lag = _silver_lag_session(data_root, today)
    if lag is None:
        return {}
    lag_iso = lag.isoformat()
    broker_grant = _active_broker_grant(data_root)
    metrics: dict[str, object] = {"lag_session": lag_iso}
    try:
        if not _data_session_present(data_root, lag):
            if not _poll_krx_once(data_root, lag, moment):
                metrics["krx_collect"] = "ABSENT"
                _LOG.warning("[OPS] stage=catchup_krx status=ABSENT lag_session=%s", lag_iso)
                return metrics
            metrics["krx_collect"] = "OK"
            _LOG.info("[OPS] stage=catchup_krx status=OK lag_session=%s", lag_iso)
    except Exception as exc:
        metrics["krx_collect_error"] = type(exc).__name__
        _LOG.warning("[OPS] stage=catchup_krx status=FAILED lag_session=%s error=%s", lag_iso, type(exc).__name__)
        return metrics
    try:
        _catchup_build(data_root, decision_time=moment)
    except Exception as exc:
        _LOG.warning("[OPS] stage=catchup_build status=FAILED lag_session=%s error=%s", lag_iso, type(exc).__name__)
        return {**metrics, "catchup_build_error": type(exc).__name__}
    _LOG.info("[OPS] stage=catchup_build status=OK lag_session=%s", lag_iso)
    result: dict[str, object] = {**metrics, "catchup_build": "OK"}
    if broker_grant is not None and broker_grant.session == lag:
        result.update(_reconcile_broker(data_root, broker_grant))
    return result


def _catchup_unresolved(catchup: Mapping[str, object]) -> str | None:
    """The DEGRADED reason when a detected Silver lag was not closed or a broker session was not reconciled, else None."""
    if catchup.get("broker_krx_mismatch"):
        return "broker_krx_mismatch"
    if "broker_reconcile_error" in catchup:
        return "broker_reconcile_error"
    if not catchup or catchup.get("catchup_build") == "OK":
        return None
    if "krx_collect_error" in catchup:
        return f"catchup_unresolved:{catchup['krx_collect_error']}"
    if catchup.get("krx_collect", "OK") != "OK":
        return f"catchup_unresolved:{catchup['krx_collect']}"
    return f"catchup_unresolved:{catchup.get('catchup_build_error', 'unknown')}"


def _poll_krx_once(
    data_root: Path, session: date, decision_time: datetime, *, failures: list[CollectionStepReport] | None = None,
    remaining_seconds: Callable[[], float] | None = None,
) -> bool:
    from dataclasses import replace

    from src.data.pipeline_graph import _default_collection_steps, build_refresh_context, run_collection_jobs
    from src.data.runtime import resolve_data_runtime

    ctx = build_refresh_context(resolve_data_runtime(data_root=Path(data_root)), decision_time=_aware(decision_time))
    ctx = replace(ctx, retry_krx_session=session, krx_remaining_seconds=remaining_seconds)
    steps = tuple(step for step in _default_collection_steps() if step[0] in KRX_COLLECT_STEPS)
    report = run_collection_jobs(ctx, dry_run=False, emit=lambda payload: None, steps=steps)
    if failures is not None:
        failures.extend(step for step in report.steps if step.unit_failures > 0 or step.last_error is not None)
    return _data_session_present(Path(data_root), session)


def _unit_failure_summary(steps: Sequence[CollectionStepReport]) -> tuple[Counter[str], str | None]:
    """Signature counts and the latest unit error across one poll's failing steps."""
    counts: Counter[str] = Counter()
    last_error: str | None = None
    for step in steps:
        counts.update(dict(step.failure_types))
        if step.last_error is not None:
            last_error = step.last_error
    return counts, last_error


def _unit_failure_metrics(counts: Mapping[str, int], last_error: str | None) -> dict[str, object]:
    return {
        "unit_failures": sum(counts.values()),
        "unit_failure_types": dict(sorted(counts.items())),
        "last_unit_error": last_error,
    }


def _collect_kis_master(data_root: Path, *, now: datetime) -> dict[str, object]:
    """Capture the KIS stock-master zips into Bronze; a failure is reported in the result, never raised."""
    from src.data.pipeline_graph import _default_collection_steps, build_refresh_context, run_collection_jobs
    from src.data.runtime import resolve_data_runtime

    try:
        ctx = build_refresh_context(resolve_data_runtime(data_root=Path(data_root)), decision_time=_aware(now))
        steps = tuple(step for step in _default_collection_steps() if step[0] in KIS_MASTER_COLLECT_STEPS)
        report = run_collection_jobs(ctx, dry_run=False, emit=lambda payload: None, steps=steps)
    except Exception as exc:
        _log_job_failure("kis_stock_master", exc)
        return {"status": "error", "error": type(exc).__name__}
    if not report.steps:
        return {"status": "missing", "done": 0}
    return {"status": report.steps[-1].status, "done": report.steps[-1].done}


class KrxPollDeadlineError(TimeoutError):
    """The isolated poll exhausted the morning collection budget."""


class KrxPollWorkerFailedError(RuntimeError):
    """The isolated poll failed and reported its exception class."""


class KrxPollWorkerUnreapedError(RuntimeError):
    """The worker may still own a writer lock after termination."""


def _isolated_krx_worker(
    connection: Connection, root: Path, session: date, decision_time: datetime, deadline: datetime,
) -> None:
    configure_job_logging()

    def remaining() -> float:
        return (deadline - datetime.now(KRX_TZ)).total_seconds()

    try:
        failures: list[CollectionStepReport] = []
        present = _poll_krx_once(root, session, decision_time, failures=failures, remaining_seconds=remaining)
    except Exception as exc:
        connection.send((False, [], type(exc).__name__))
    else:
        connection.send((present, failures, None))
    finally:
        connection.close()


def _isolated_krx_poll(
    root: Path, session: date, decision_time: datetime, deadline: datetime,
    *, timeout: float, failures: list[CollectionStepReport],
) -> bool:
    context = multiprocessing.get_context("spawn")
    expires = time.monotonic() + timeout
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_isolated_krx_worker, args=(sender, root, session, decision_time, deadline))
    try:
        process.start()
        sender.close()
        process.join(timeout=max(0.0, expires - time.monotonic()))
        if process.is_alive():
            raise KrxPollDeadlineError
        try:
            present, steps, error = receiver.recv()
        except EOFError as exc:
            raise RuntimeError("krx_worker_no_result") from exc
        failures.extend(steps)
        if error is not None:
            raise KrxPollWorkerFailedError(error)
        return bool(present)
    finally:
        sender.close()
        receiver.close()
        if process.is_alive():
            process.kill()
            process.join(timeout=1)
            if process.is_alive():
                raise KrxPollWorkerUnreapedError
        process.close()


@dataclass(frozen=True, slots=True)
class KrxWait:
    present: bool
    polls: int
    poll_errors: int
    last_error: str | None
    last_poll_raised: bool
    unit_failures: int = 0
    unit_failure_types: tuple[tuple[str, int], ...] = ()
    last_unit_error: str | None = None


def _wait_for_krx(
    data_root: Path, session: date, *, now: Callable[[], datetime], sleep: Callable[[float], None], deadline: datetime,
) -> KrxWait:
    """Poll KRX until the session is present or ``deadline``; a poll exception counts as not yet present."""
    polls = 0
    poll_errors = 0
    last_error: str | None = None
    last_poll_raised = False
    failure_counts: Counter[str] = Counter()
    last_unit_error: str | None = None

    def outcome(present: bool) -> KrxWait:
        return KrxWait(
            present, polls, poll_errors, last_error, last_poll_raised,
            sum(failure_counts.values()), tuple(sorted(failure_counts.items())), last_unit_error,
        )

    expires = time.monotonic() + (deadline - _aware(now())).total_seconds()

    def remaining() -> float:
        return min((deadline - _aware(now())).total_seconds(), expires - time.monotonic())

    while (budget := remaining()) > 0:
        decision_time = _aware(now())
        poll_failures: list[CollectionStepReport] = []
        polls += 1
        try:
            present = _isolated_krx_poll(
                Path(data_root), session, decision_time, deadline, timeout=budget, failures=poll_failures,
            )
        except KrxPollWorkerUnreapedError:
            raise
        except KrxPollDeadlineError:
            # A timed-out child may have committed this receipt before a later endpoint stalled.
            poll_errors += 1
            last_error = "krx_poll_deadline"
            last_poll_raised = False
            return outcome(_data_session_present(Path(data_root), session))
        except Exception as exc:
            poll_errors += 1
            last_error = str(exc) if isinstance(exc, KrxPollWorkerFailedError) else type(exc).__name__
            last_poll_raised = True
            _log_job_failure("krx_poll", exc)
        else:
            counts, latest = _unit_failure_summary(poll_failures)
            last_poll_raised = False
            if counts:
                poll_errors += 1
                last_error = latest
                last_unit_error = latest
                failure_counts.update(counts)
            if present:
                return outcome(True)
        pause = min(POLL_INTERVAL_S, remaining())
        if pause > 0:
            sleep(pause)
    return outcome(False)


def _build_all(data_root: Path, *, decision_time: datetime) -> object:
    return _run_refresh(data_root, decision_time=decision_time, collect=False, collect_steps=None)


def _relay_failure_summary(job: str, exc: BaseException) -> dict[str, object]:
    _LOG.warning("[DATA] stage=relay_import job=%s status=failed error=%s", job, type(exc).__name__, exc_info=exc)
    return {
        "job": job,
        "status": "failed",
        "imported": 0,
        "unchanged": 0,
        "rejected": 0,
        "pending_left": 0,
        "fetched_at": None,
    }


def _import_kind_relay(data_root: Path, *, now: datetime) -> list[dict[str, object]]:
    """Import the inbox KIND relay bundle file-only for each relay job; never raises, returns per-job summaries."""
    from datetime import UTC

    from src.config import load_provider_policy, load_runtime_config
    from src.data.kind_relay_import import import_relay_bundle
    from src.data.runtime import resolve_data_runtime

    try:
        runtime = resolve_data_runtime(data_root=Path(data_root))
        provider = load_provider_policy(load_runtime_config())
    except Exception as exc:
        return [_relay_failure_summary(job, exc) for job in MORNING_RELAY_JOBS]
    summaries: list[dict[str, object]] = []
    for job in MORNING_RELAY_JOBS:
        try:
            report = import_relay_bundle(
                runtime=runtime, provider=provider, job=job, now=now.astimezone(UTC), dry_run=False
            )
        except Exception as exc:
            summaries.append(_relay_failure_summary(job, exc))
            continue
        summaries.append(
            {
                "job": report.job,
                "status": report.status,
                "imported": report.imported,
                "unchanged": report.unchanged,
                "rejected": report.rejected,
                "pending_left": report.pending_left,
                "fetched_at": (
                    report.fetched_at.astimezone(UTC).isoformat() if report.fetched_at is not None else None
                ),
            }
        )
    return summaries


def _research_paths(data_root: Path) -> SimpleNamespace:
    from src.config.runtime import load_runtime_config
    from src.data.runtime import resolve_data_runtime

    runtime = resolve_data_runtime(data_root=Path(data_root))
    state_root = runtime.workspace.state_root
    return SimpleNamespace(
        runtime=runtime,
        state_root=state_root,
        spec=load_runtime_config().champion_file,
        state=state_root / "operate" / "state.json",
        decisions=state_root / "decisions",
        shadow=state_root / "shadow",
    )


def _models_base(spec_path: Path, state_root: Path) -> Path:
    from src.research.cli import _load_spec
    from src.research.pipeline import _scores_identity

    identity = _scores_identity(_load_spec(Path(spec_path)))
    return Path(state_root) / "research" / "models" / identity[:16]


def _production_spec_refusal(root: Path, job: str, today: date, now: datetime) -> bool:
    """True when the champion spec may drive decisions; otherwise records the refusal as DEGRADED."""
    from src.config.errors import ConfigError
    from src.research.strategy_file import require_production_spec

    try:
        require_production_spec(_research_paths(root).spec)
    except ConfigError as exc:
        _log_job_failure(job, exc)
        _record(root, job, "DEGRADED", today, _aware(now), reason=type(exc).__name__)
        return True
    return False


def _decide_phase(
    data_root: Path, *, resolved: Any | None = None, deadline: datetime | None = None,
    now: Callable[[], datetime] | None = None,
) -> list[str]:
    from src.research.cli import _run_decide
    from src.research.strategy_file import require_production_spec

    paths = _research_paths(Path(data_root))
    require_production_spec(paths.spec)
    args = argparse.Namespace(
        scope_config=None, data_root=Path(data_root), spec=paths.spec, state=paths.state,
        models_dir=_models_base(paths.spec, paths.state_root), decisions_dir=paths.decisions,
        tail_sessions=_SEAL_TAIL_SESSIONS, capital=None, decision_deadline=deadline, decision_clock=now,
    )
    result = dict(_run_decide(args, resolved=resolved))
    sealed = result.get("sealed", [])
    items = sealed if isinstance(sealed, list) else []
    return [str(item) for item in items]


def _shadow_phase(data_root: Path, *, resolved: Any | None = None) -> None:
    from src.research.cli import _run_shadow
    from src.research.operate import read_chain
    from src.research.strategy_file import require_production_spec

    paths = _research_paths(Path(data_root))
    require_production_spec(paths.spec)
    chain = read_chain(paths.decisions)
    if chain and min(item.execution_session for item in chain) > max(item.data_session for item in chain):
        return
    args = argparse.Namespace(
        scope_config=None, data_root=Path(data_root), spec=paths.spec, decisions_dir=paths.decisions,
        shadow_dir=paths.shadow, tail_sessions=_SEAL_TAIL_SESSIONS, capital=None,
    )
    _run_shadow(args, resolved=resolved)


def _sealed_at_for(paths_decisions: Path, execution: date) -> datetime | None:
    from src.research.operate import read_chain

    stamps = [item.sealed_at for item in read_chain(Path(paths_decisions)) if item.execution_session == execution]
    return max(stamps) if stamps else None


def _prune_unreferenced_datasets(root: Path, *, created_before_ts: float | None = None) -> dict[str, object]:
    """Delete unreferenced dataset generations; never raises so a prune fault cannot fail its job."""
    from src.data.dataset_maintenance import prune_datasets
    from src.data.dataset_registry import DatasetRegistry
    from src.data.runtime import resolve_data_runtime

    try:
        runtime = resolve_data_runtime(data_root=root)
        summary = prune_datasets(
            runtime, DatasetRegistry(runtime.workspace.state_root), apply=True, emit=lambda payload: None,
            created_before_ts=created_before_ts,
        )
    except Exception as exc:
        return {"prune_error": type(exc).__name__}
    return {
        "pruned": _as_int(summary.get("deleted")),
        "prune_failed": _as_int(summary.get("failed")),
        "prune_unreadable": _as_int(summary.get("unreadable")),
        "prune_kept_recent": _as_int(summary.get("kept_recent")),
    }


def collect_eve(data_root: Path, *, today: date, now: datetime) -> int:
    """Evening collection and build of everything except the KRX-derived nodes; returns the process exit code."""
    root = Path(data_root)
    moment = _aware(now)
    if not trading_day(today):
        _record(root, "collect_eve", "SKIPPED", today, moment, reason="non_trading_day")
        return 0
    refused = _guard_headroom(root)
    if refused is not None:
        _record(root, "collect_eve", "DEGRADED", today, moment, reason=str(refused)[:300],
                metrics={"guard": "headroom", "available_mb": refused.available_mb, "free_disk_gb": refused.free_disk_gb})
        return 1
    catchup = _run_catchup(root, today, moment)
    try:
        report = _run_refresh(root, decision_time=moment, collect=True, collect_steps=EVENING_COLLECT_STEPS)
    except Exception as exc:
        _log_job_failure("collect_eve", exc)
        _record(root, "collect_eve", "DEGRADED", today, moment, reason=type(exc).__name__,
                metrics=catchup or None)
        return 1
    blocking = getattr(report, "blocking_job", None)
    degraded = list(getattr(report, "degraded_jobs", ()) or ())
    industry = _collection_step_metrics(report, "kis_industry")
    backlog = _collection_pending(report)
    pending: dict[str, object] = {"collection_pending": backlog} if backlog else {}
    if blocking is not None:
        _record(
            root, "collect_eve", "DEGRADED", today, moment, reason=f"blocked on {blocking}"[:300],
            metrics={"blocking_job": str(blocking), "degraded_jobs": degraded, **industry, **pending, **catchup},
        )
        return 1
    planned = list(getattr(report, "planned", ()))
    built = list(getattr(report, "built", ()))
    node_peaks = _node_peak_metrics(report)
    from src.data.pipeline_graph import build_refresh_context, warm_daily_flag_cache
    from src.data.runtime import resolve_data_runtime

    try:
        warm_ctx = build_refresh_context(resolve_data_runtime(data_root=root), decision_time=moment)
        count, missing = warm_daily_flag_cache(warm_ctx)
        warm_metrics: dict[str, object] = {"flag_cache_sessions": count, "flag_cache_missing_sessions": list(missing)}
        warm_error: str | None = None
    except Exception as exc:
        warm_metrics = {"flag_cache_error": type(exc).__name__}
        warm_error = type(exc).__name__
    unresolved = _catchup_unresolved(catchup)
    if unresolved is not None:
        _record(
            root, "collect_eve", "DEGRADED", today, moment, reason=unresolved[:300],
            metrics={"planned": len(planned), "built": len(built), "peak_rss_mb": _peak_rss_mb(),
                      "node_peak_rss_mb": node_peaks, **warm_metrics, **industry, **pending, **catchup},
        )
        return 1
    if degraded:
        _record(
            root, "collect_eve", "DEGRADED", today, moment,
            reason=f"optional:{','.join(degraded)}"[:300],
            metrics={"degraded_jobs": degraded, "planned": len(planned), "built": len(built),
                      "peak_rss_mb": _peak_rss_mb(), "node_peak_rss_mb": node_peaks,
                      **warm_metrics, **industry, **pending, **catchup},
        )
        return 0
    if warm_error is not None:
        _record(
            root, "collect_eve", "DEGRADED", today, moment, reason="flag_cache_warm_failed",
            metrics={"planned": len(planned), "built": len(built),
                      "peak_rss_mb": _peak_rss_mb(), "node_peak_rss_mb": node_peaks,
                      **warm_metrics, **industry, **pending, **catchup},
        )
        return 0
    if backlog:
        _record(
            root, "collect_eve", "DEGRADED", today, moment,
            reason=f"incomplete:{','.join(backlog)}"[:300],
            metrics={"planned": len(planned), "built": len(built),
                      "peak_rss_mb": _peak_rss_mb(), "node_peak_rss_mb": node_peaks,
                      **warm_metrics, **industry, **pending, **catchup},
        )
        return 0
    _record(
        root, "collect_eve", "OK", today, moment,
        metrics={"planned": len(planned), "built": len(built), "peak_rss_mb": _peak_rss_mb(),
                 "node_peak_rss_mb": node_peaks, **warm_metrics, **industry, **catchup},
    )
    return 0


def prebuild(data_root: Path, *, today: date, now: datetime) -> int:
    """Pre-build stale non-KRX nodes for today's seal without collecting; returns the process exit code."""
    root = Path(data_root)
    moment = _aware(now)
    if not trading_day(today):
        _record(root, PREBUILD_JOB, "SKIPPED", today, moment, reason="non_trading_day")
        return 0
    started = time.monotonic()
    with exclusive_run_lock(root / MORNING_LOCK_RELPATH) as held:
        if not held:
            _record(root, PREBUILD_JOB, "DEGRADED", today, moment, reason="morning_lock_held")
            return 1
        refused = _guard_headroom(root)
        if refused is not None:
            _record(root, PREBUILD_JOB, "DEGRADED", today, moment, reason=str(refused)[:300],
                    metrics={"guard": "headroom", "available_mb": refused.available_mb,
                             "free_disk_gb": refused.free_disk_gb})
            return 1
        try:
            report = _run_refresh(root, decision_time=moment, collect=False, collect_steps=frozenset(),
                                  deferred_build_kinds=EVENING_DEFERRED_BUILD_KINDS)
        except Exception as exc:
            _log_job_failure(PREBUILD_JOB, exc)
            _record(root, PREBUILD_JOB, "DEGRADED", today, moment, reason=type(exc).__name__)
            return 1
        planned = list(getattr(report, "planned", ()))
        built = list(getattr(report, "built", ()))
        _record(root, PREBUILD_JOB, "OK", today, moment,
                metrics={"planned": planned, "built": len(built), "peak_rss_mb": _peak_rss_mb(),
                         "node_peak_rss_mb": _node_peak_metrics(report),
                         "elapsed_s": time.monotonic() - started})
    return 0


def _silver_session_frame(silver_root: Path, dataset_id: str, session: date) -> pl.DataFrame | None:
    import polars as pl

    part = Path(silver_root) / dataset_id / f"session={session.isoformat()}" / "part.parquet"
    try:
        if part.is_file() and not part.is_symlink():
            return pl.read_parquet(part)
    except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
        raise PITDataError(f"unreadable daily-market partition for {session.isoformat()}") from exc
    return None


def _krx_partition_sourced(catalog: ReceiptCatalog, session: date, krx: pl.DataFrame) -> bool:
    """Whether every row of a Silver partition was built from the session's successful KRX receipt."""
    from src.data.evidence_sources import KRX_DAILY_MARKET_SOURCE
    from src.data.receipt_catalog import EvidenceStatus

    iso = session.isoformat()
    receipt = catalog.latest(source=KRX_DAILY_MARKET_SOURCE, natural_keys={iso}).get(iso)
    if receipt is None or receipt.status is not EvidenceStatus.SUCCESS or "source_hash" not in krx.columns:
        return False
    return all(value == receipt.content_hash for value in krx.get_column("source_hash").to_list())


def _reconcile_dbsec_sessions(
    runtime: DataRuntime, *, now: datetime,
) -> tuple[list[dict[str, object]], bool]:
    from src.config import load_provider_policy, load_runtime_config
    from src.data import dbsec_reconcile as reconcile
    from src.data.dataset_registry import DatasetRegistry
    from src.data.evidence_sources import (
        DBSEC_CLOSING_BAR_SOURCE,
        DBSEC_DAILY_CHART_SOURCE,
        DBSEC_TICKER_MASTER_SOURCE,
    )
    from src.data.jobs import dbsec as dbsec_jobs
    from src.data.payload_store import read_payload
    from src.data.receipt_catalog import EvidenceStatus, ReceiptCatalog

    provider = load_provider_policy(load_runtime_config())
    policy = provider.dbsec
    workspace = runtime.workspace
    catalog = ReceiptCatalog(workspace.bronze_root / "catalog")
    sessions = dbsec_jobs.dbsec_final_sessions(
        now=now,
        final_time_kst=datetime.strptime(policy.session_final_time_kst, "%H:%M").time(),
        lookback=int(policy.lookback_sessions),
    )
    report_root = workspace.state_root / "dbsec_reconcile"
    try:
        dataset_id = DatasetRegistry(workspace.state_root).require("daily_market")
    except PITDataError:
        dataset_id = None
    entries: list[dict[str, object]] = []
    for day in sessions:
        if (report_root / f"{day.isoformat()}.json").exists():
            continue
        master = catalog.latest(
            source=DBSEC_TICKER_MASTER_SOURCE, natural_keys={day.isoformat()}
        ).get(day.isoformat())
        if master is None or master.status is not EvidenceStatus.SUCCESS:
            continue
        krx = _silver_session_frame(workspace.silver_root, dataset_id, day) if dataset_id is not None else None
        if krx is None or krx.height == 0:
            continue
        if not _krx_partition_sourced(catalog, day, krx):
            _LOG.info("[DATA] stage=dbsec_reconcile session=%s status=SKIPPED reason=non_krx_partition", day.isoformat())
            continue
        tickers = dbsec_jobs.dbsec_master_tickers(
            read_payload(Path(master.payload_path)),
            market_names=policy.equity_market_names,
        )
        # A report is never rewritten, so a session whose bar collection is unfinished must wait rather
        # than freeze an absent receipt as a permanent FAIL; EMPTY receipts are answers and do not defer.
        keys = {f"{day.isoformat()}:{ticker}" for ticker in tickers}
        answered = (EvidenceStatus.SUCCESS, EvidenceStatus.EMPTY)
        if any(
            {key for key, entry in catalog.latest(source=source, natural_keys=keys).items() if entry.status in answered}
            != keys
            for source in (DBSEC_DAILY_CHART_SOURCE, DBSEC_CLOSING_BAR_SOURCE)
        ):
            continue
        report = reconcile.reconcile_session(
            session=day,
            krx=krx,
            db=reconcile.load_dbsec_session_rows(catalog, day, tickers),
            min_match_rate=float(policy.reconcile_min_match_rate),
            min_coverage=float(policy.reconcile_min_coverage),
            sample_limit=int(policy.reconcile_sample_limit),
        )
        reconcile.write_reconciliation(report, root=report_root)
        entries.append(
            {
                "session": day.isoformat(),
                "verdict": report.verdict.value,
                "coverage": report.coverage,
                "close_match_rate": report.close_match_rate,
                "volume_match_rate": report.volume_match_rate,
            }
        )
        _LOG.info(
            "[DATA] stage=dbsec_reconcile session=%s verdict=%s coverage=%.6f close=%.6f volume=%.6f missing_close=%d",
            day.isoformat(),
            report.verdict.value,
            report.coverage,
            report.close_match_rate,
            report.volume_match_rate,
            report.missing_closing_bar,
        )
    history = reconcile.read_reconciliation_history(report_root)
    return entries, reconcile.fallback_readiness(
        history, ready_sessions=int(policy.reconcile_ready_sessions)
    )


def _series_payload_rows(entry: ReceiptIndexEntry) -> list[dict[str, object]]:
    """Rows of one retained DB series receipt, hash-checked against the catalog entry."""
    import hashlib
    import json

    from src.data.payload_store import read_payload

    raw = read_payload(Path(entry.payload_path))
    if hashlib.sha256(raw).hexdigest() != entry.content_hash:
        raise PITDataError("retained DB series payload hash mismatch")
    document = json.loads(raw)
    rows = document.get("rows") if isinstance(document, dict) else None
    if not isinstance(rows, list):
        raise PITDataError("DB series payload carries no rows list")
    return [dict(row) for row in rows if isinstance(row, dict)]


def _krx_series_row(
    silver_root: Path, dataset_id: str | None, session: date, identity: Mapping[str, str]
) -> dict[str, object] | None:
    if dataset_id is None:
        return None
    frame = _silver_session_frame(silver_root, dataset_id, session)
    if frame is None or frame.height == 0:
        return None
    return {**frame.row(0, named=True), **identity}


def _series_shadow(runtime: DataRuntime, *, sessions: Sequence[date], now: datetime) -> dict[str, object]:
    """Shadow series compare per lookback session, then one fail-closed seal eligibility verdict."""
    from src.config import load_runtime_config
    from src.data import broker_seal_eligibility as seal
    from src.data.cash_series_silver import load_cash_series_config
    from src.data.dataset_registry import DatasetRegistry
    from src.data.evidence_sources import DBSEC_SERIES_CHART_SOURCE
    from src.data.hedge_series_silver import load_hedge_series_config
    from src.data.receipt_catalog import EvidenceStatus, ReceiptCatalog

    config = load_runtime_config()
    policy = seal.load_broker_seal_policy(config.broker_seal)
    hedge_cfg = load_hedge_series_config(config.hedge_series)
    trend_cfg = load_hedge_series_config(config.trend_series)
    cash_cfg = load_cash_series_config(config.cash_series)
    workspace = runtime.workspace
    catalog = ReceiptCatalog(workspace.bronze_root / "catalog")
    registry = DatasetRegistry(workspace.state_root)

    def _dataset(kind: str) -> str | None:
        try:
            return registry.require(kind)
        except PITDataError:
            return None

    hedge_ds, trend_ds, cash_ds = _dataset("hedge_series"), _dataset("trend_series"), _dataset("cash_series")
    compared: list[str] = []
    error: str | None = None
    try:
        for day in sessions:
            iso = day.isoformat()
            entry = catalog.latest(source=DBSEC_SERIES_CHART_SOURCE, natural_keys={iso}).get(iso)
            if entry is None or entry.status is not EvidenceStatus.SUCCESS:
                continue
            hedge = _krx_series_row(
                workspace.silver_root,
                hedge_ds,
                day,
                {"index_name": hedge_cfg.index_name, "ticker": hedge_cfg.inverse_ticker},
            )
            trend = _krx_series_row(
                workspace.silver_root,
                trend_ds,
                day,
                {"index_name": trend_cfg.index_name, "ticker": trend_cfg.inverse_ticker},
            )
            cash = _krx_series_row(workspace.silver_root, cash_ds, day, {"ticker": cash_cfg.ticker})
            if hedge is None or trend is None or cash is None:
                continue
            report = seal.compare_series_session(
                payload={"session": iso, "rows": _series_payload_rows(entry)},
                hedge=hedge,
                trend=trend,
                cash=cash,
                policy=policy,
                session=day,
            )
            if seal.write_series_compare(report, state_root=workspace.state_root, session=day) is None:
                continue
            compared.append(iso)
            _LOG.info("[DATA] stage=broker_series_compare session=%s missing=%d", iso, len(report["missing"]))  # type: ignore[arg-type]
    except Exception as exc:
        error = type(exc).__name__
        _LOG.error("[DATA] stage=broker_series_compare status=FAILED error=%s", error)
    verdict = seal.evaluate_seal_eligibility(state_root=workspace.state_root, policy=policy, now=now)
    _LOG.info(
        "[DATA] stage=broker_seal_eligibility eligible=%s reasons=%s",
        verdict.eligible,
        ",".join(verdict.reasons) or "-",
    )
    result: dict[str, object] = {
        "series_compared": compared,
        "eligible": verdict.eligible,
        "eligibility_reasons": list(verdict.reasons),
    }
    if error is not None:
        result["series_error"] = error
    return result


def _listing_comparison(catalog: ReceiptCatalog, session: date) -> dict[str, object] | None:
    """KRX master page against the KIS and LS listings of one session; None unless all three exist."""
    from src.data.kis_listing import session_kis_rows, session_ls_listing
    from src.data.ordinary_universe import catalog_master_receipts, listing_comparison, ordinary_universe_snapshot

    kis = session_kis_rows(catalog, session)
    if kis is None:
        return None
    try:
        ls = session_ls_listing(catalog, session)
        if ls is None:
            return None
        receipt = catalog_master_receipts(catalog, sessions=(session,))[0]
        return listing_comparison(ordinary_universe_snapshot(receipt), kis=kis[0], ls=ls[0])
    except PITDataError as exc:
        # Informational only: damaged evidence of one session must not stop the nightly panel build.
        _LOG.warning("[DATA] stage=broker_listing status=COMPARE_SKIPPED session=%s reason=%s", session.isoformat(), exc)
        return None


def _broker_shadow(runtime: DataRuntime, *, now: datetime) -> dict[str, object]:
    """Shadow-only broker daily panel: build the newest final session and compare every lookback session once."""
    import polars as pl

    from src.config import load_provider_policy, load_runtime_config
    from src.data import broker_daily_panel as panel
    from src.data.dataset_registry import DatasetRegistry
    from src.data.evidence_sources import DBSEC_TICKER_MASTER_SOURCE, LS_QUOTE_MASTER_SOURCE
    from src.data.jobs import dbsec as dbsec_jobs
    from src.data.payload_store import read_payload
    from src.data.receipt_catalog import EvidenceStatus, ReceiptCatalog

    policy = load_provider_policy(load_runtime_config()).dbsec
    workspace = runtime.workspace
    catalog = ReceiptCatalog(workspace.bronze_root / "catalog")
    sessions = dbsec_jobs.dbsec_final_sessions(
        now=now,
        final_time_kst=datetime.strptime(policy.session_final_time_kst, "%H:%M").time(),
        lookback=int(policy.lookback_sessions),
    )
    if not sessions:
        return {"panel": [], "compared": [], "missed": []}
    try:
        dataset_id: str | None = DatasetRegistry(workspace.state_root).require("daily_market")
    except PITDataError:
        dataset_id = None
    newest = sessions[-1]
    built: list[str] = []
    compared: list[str] = []
    missed: list[str] = []
    for day in sessions:
        iso = day.isoformat()
        master = catalog.latest(source=DBSEC_TICKER_MASTER_SOURCE, natural_keys={iso}).get(iso)
        if master is not None and master.status is EvidenceStatus.SUCCESS:
            if day == newest:
                tickers = dbsec_jobs.dbsec_master_tickers(
                    read_payload(Path(master.payload_path)), market_names=policy.equity_market_names
                )
                frame = panel.build_broker_session_frame(
                    catalog=catalog,
                    silver_root=workspace.silver_root,
                    daily_market_id=dataset_id,
                    session=day,
                    tickers=tickers,
                )
                if frame is not None:
                    panel.write_broker_panel(frame, state_root=workspace.state_root, session=day)
                    built.append(iso)
            else:
                ls_master = catalog.latest(source=LS_QUOTE_MASTER_SOURCE, natural_keys={iso}).get(iso)
                if ls_master is None or ls_master.status is not EvidenceStatus.SUCCESS:
                    written = panel.write_broker_compare(
                        {"session": iso, "missed": True}, state_root=workspace.state_root, session=day
                    )
                    if written is not None:
                        missed.append(iso)
                        _LOG.info("[DATA] stage=ls_quote_master status=MISSED session=%s", iso)
        panel_path = workspace.state_root / panel.BROKER_PANEL_DIR / f"session={iso}" / "part.parquet"
        if not panel_path.is_file() or dataset_id is None:
            continue
        krx = _silver_session_frame(workspace.silver_root, dataset_id, day)
        if krx is None or krx.height == 0:
            continue
        report = panel.compare_broker_session(broker=pl.read_parquet(panel_path), krx=krx, session=day)
        listing = _listing_comparison(catalog, day)
        if listing is not None:
            report["listing"] = listing
        if panel.write_broker_compare(report, state_root=workspace.state_root, session=day) is None:
            continue
        compared.append(iso)
        _LOG.info(
            "[DATA] stage=broker_shadow_compare session=%s base_eq=%s close_eq=%s volume_eq=%s value_p99=%s "
            "krx_only=%s broker_only=%s",
            iso,
            report["base_eq_rate"],
            report["close_eq_rate"],
            report["volume_eq_rate"],
            report["value_rel_p99"],
            report["krx_only"],
            report["broker_only"],
        )
    series = _series_shadow(runtime, sessions=sessions, now=now)
    return {"panel": built, "compared": compared, "missed": missed, **series}


# Matched by name: the ops layer may not import the integrations contract module.
_BROKER_DIR_ERROR_NAME: Final = "HostBrokerDirNotSharedError"


def _surface_config_errors(step: Callable[..., Any], sink: list[Exception]) -> Callable[..., Any]:
    """Wrap a collection step so config/broker-dir errors are recorded before the runner downgrades them to 'failed'."""
    from src.config.errors import ConfigError

    def run(*args: Any, **kwargs: Any) -> Any:
        try:
            return step(*args, **kwargs)
        except Exception as exc:
            if isinstance(exc, ConfigError) or any(
                cls.__name__ == _BROKER_DIR_ERROR_NAME for cls in type(exc).__mro__
            ):
                sink.append(exc)
            raise

    return run


def collect_close(data_root: Path, *, today: date, now: datetime) -> int:
    """Collect the regular-session close snapshot only; returns the process exit code."""
    from src.data.pipeline_graph import _default_collection_steps, build_refresh_context, run_collection_jobs
    from src.data.runtime import resolve_data_runtime

    root = Path(data_root)
    moment = _aware(now)
    config_errors: list[Exception] = []
    if not trading_day(today):
        _record(root, "collect_close", "SKIPPED", today, moment, reason="non_trading_day")
        return 0
    try:
        runtime = resolve_data_runtime(data_root=root)
        ctx = build_refresh_context(runtime, decision_time=moment)
        steps = tuple(
            (name, _surface_config_errors(step, config_errors))
            for name, step in _default_collection_steps()
            if name in CLOSE_COLLECT_STEPS
        )
        report = run_collection_jobs(
            ctx, dry_run=False, emit=lambda payload: _LOG.debug("refresh %s", dict(payload)), steps=steps,
        )
    except Exception as exc:
        _log_job_failure("collect_close", exc)
        _record(root, "collect_close", "DEGRADED", today, moment, reason=type(exc).__name__)
        return 1
    if config_errors:
        _log_job_failure("collect_close", config_errors[0])
        _record(root, "collect_close", "DEGRADED", today, moment, reason=f"config:{type(config_errors[0]).__name__}")
        return 1
    metrics = {
        step.job: {
            "status": step.status,
            "done": step.done,
            "pending_left": step.pending_left,
            "requests_used": step.requests_used,
        }
        for step in report.steps
    }
    incomplete = [
        f"{step.job}={step.status}" for step in report.steps if step.status != "complete" or step.pending_left > 0
    ]
    if incomplete:
        _record(
            root, "collect_close", "DEGRADED", today, moment,
            reason=f"incomplete:{','.join(incomplete)}"[:300], metrics=metrics,
        )
        return 1
    _record(root, "collect_close", "OK", today, moment, metrics=metrics)
    return 0


def collect_dbsec(data_root: Path, *, today: date, now: datetime) -> int:
    """Collect DB Securities fallback evidence only; returns the process exit code."""
    from src.data.pipeline_graph import _default_collection_steps, build_refresh_context, run_collection_jobs
    from src.data.runtime import resolve_data_runtime

    root = Path(data_root)
    moment = _aware(now)
    config_errors: list[Exception] = []
    if not trading_day(today):
        _record(root, "collect_dbsec", "SKIPPED", today, moment, reason="non_trading_day")
        return 0
    try:
        runtime = resolve_data_runtime(data_root=root)
        ctx = build_refresh_context(runtime, decision_time=moment)
        steps = tuple(
            (name, _surface_config_errors(step, config_errors))
            for name, step in _default_collection_steps()
            if name in DBSEC_COLLECT_STEPS
        )
        report = run_collection_jobs(
            ctx, dry_run=False, emit=lambda payload: _LOG.debug("refresh %s", dict(payload)), steps=steps,
        )
    except Exception as exc:
        _log_job_failure("collect_dbsec", exc)
        _record(root, "collect_dbsec", "DEGRADED", today, moment, reason=type(exc).__name__)
        return 1
    if config_errors:
        _log_job_failure("collect_dbsec", config_errors[0])
        _record(root, "collect_dbsec", "DEGRADED", today, moment, reason=f"config:{type(config_errors[0]).__name__}")
        return 1
    metrics = {
        step.job: {
            "status": step.status,
            "done": step.done,
            "pending_left": step.pending_left,
            "requests_used": step.requests_used,
        }
        for step in report.steps
    }
    incomplete = [
        f"{step.job}={step.status}" for step in report.steps if step.status != "complete" or step.pending_left > 0
    ]
    try:
        reconciled, fallback_ready = _reconcile_dbsec_sessions(runtime, now=moment)
    except Exception as exc:
        _log_job_failure("collect_dbsec", exc)
        _record(
            root, "collect_dbsec", "DEGRADED", today, moment,
            reason=f"reconcile:{type(exc).__name__}"[:300],
            metrics={**metrics, "reconciled": [], "fallback_ready": False},
        )
        return 0
    try:
        shadow: dict[str, object] = _broker_shadow(runtime, now=moment)
    except Exception as exc:
        _LOG.warning("[DATA] stage=broker_shadow status=FAILED error=%s", type(exc).__name__)
        shadow = {"status": "FAILED", "error": type(exc).__name__}
    reconcile_metrics: dict[str, object] = {
        "reconciled": reconciled, "fallback_ready": fallback_ready, "broker_shadow": shadow,
    }
    if incomplete:
        _record(
            root, "collect_dbsec", "DEGRADED", today, moment,
            reason=f"incomplete:{','.join(incomplete)}"[:300], metrics={**metrics, **reconcile_metrics},
        )
        return 0
    _record(root, "collect_dbsec", "OK", today, moment, metrics={**metrics, **reconcile_metrics})
    return 0


@dataclass(frozen=True, slots=True)
class SealRun:
    outcome: Literal["SEALED", "NO_DECISION", "DEGRADED"]
    reason: str
    metrics: dict[str, object]
    sealed_at: datetime | None


def _note_phase_peak(peaks: dict[str, float], phase: str) -> None:
    """Record the RSS watermark a finished phase reached, when the platform reports one."""
    from src.data.pipeline_graph import node_peak_rss_mb  # lazy: keeps polars out of the small ops jobs

    value = node_peak_rss_mb()
    if value is not None:
        peaks[phase] = round(value, 1)


def _run_seal_phases(
    root: Path, *, today: date, data_session: date, now: Callable[[], datetime],
    base_metrics: Mapping[str, object], deadline: datetime | None = None,
) -> SealRun:
    """Relay import, build, decide and shadow for ``today``; maps every failure to a (outcome, reason, metrics) triple."""
    if deadline is not None and _aware(now()) >= deadline:
        return SealRun("NO_DECISION", "decision_deadline", dict(base_metrics), None)
    kis_master = _collect_kis_master(root, now=_aware(now()))
    if deadline is not None and _aware(now()) >= deadline:
        return SealRun("NO_DECISION", "decision_deadline", {**base_metrics, "kis_master": kis_master}, None)
    mark = time.monotonic()
    relay = _import_kind_relay(root, now=_aware(now()))
    relay_s = time.monotonic() - mark
    _log_morning_phase("relay", mark)
    phase = "build"
    build_report: object = None
    phase_peaks: dict[str, float] = {}
    from src.data.investor_flow_freshness import StaleInvestorFlowError
    from src.data.pipeline_graph import reset_peak_rss

    try:
        if deadline is not None and _aware(now()) >= deadline:
            raise PITDataError("decision_deadline")
        mark = time.monotonic()
        reset_peak_rss()
        build_report = _build_all(root, decision_time=_aware(now()))
        _note_phase_peak(phase_peaks, "build")
        build_s = time.monotonic() - mark
        _log_morning_phase("build", mark)
        mark = time.monotonic()
        reset_peak_rss()
        from src.research.cli import _decide_context

        if deadline is not None and _aware(now()) >= deadline:
            raise PITDataError("decision_deadline")
        resolved = _decide_context(argparse.Namespace(scope_config=None, data_root=root), _SEAL_TAIL_SESSIONS)
        _log_morning_phase("decide_context", mark)
        if deadline is not None and _aware(now()) >= deadline:
            raise PITDataError("decision_deadline")
        sealed = _decide_phase(root, resolved=resolved, deadline=deadline, now=now)
        _note_phase_peak(phase_peaks, "decide")
        decide_s = time.monotonic() - mark
        _log_morning_phase("decide", mark)
        sealed_at = _sealed_at_for(_research_paths(root).decisions, today)
        if sealed_at is None:
            raise PITDataError("no sealed decision for today's execution session")
        phase = "shadow"
        mark = time.monotonic()
        reset_peak_rss()
        _shadow_phase(root, resolved=resolved)
        _note_phase_peak(phase_peaks, "shadow")
        shadow_s = time.monotonic() - mark
        _log_morning_phase("shadow", mark)
    except StaleInvestorFlowError as exc:
        from dataclasses import asdict

        return SealRun(
            "NO_DECISION", exc.reason,
            {"data_session": data_session.isoformat(), **dict(base_metrics),
             "peak_rss_mb": _peak_rss_mb(), "node_peak_rss_mb": _node_peak_metrics(build_report),
             "phase_peak_rss_mb": dict(phase_peaks),
             "kind_relay": relay, "kis_master": kis_master,
             "flow_freshness": [{**asdict(item), "source_session": item.source_session.isoformat()}
                                for item in exc.freshness]},
            None,
        )
    except PITDataError as exc:
        outcome: Literal["SEALED", "NO_DECISION", "DEGRADED"] = "DEGRADED" if phase == "shadow" else "NO_DECISION"
        return SealRun(
            outcome, "decision_deadline" if str(exc) == "decision_deadline" else type(exc).__name__,
            {"data_session": data_session.isoformat(), **dict(base_metrics),
             "peak_rss_mb": _peak_rss_mb(), "node_peak_rss_mb": _node_peak_metrics(build_report),
             "phase_peak_rss_mb": dict(phase_peaks),
             "kind_relay": relay, "kis_master": kis_master},
            None,
        )
    except Exception as exc:
        _log_job_failure("morning", exc)
        return SealRun(
            "DEGRADED", type(exc).__name__,
            {"data_session": data_session.isoformat(), **dict(base_metrics),
             "peak_rss_mb": _peak_rss_mb(), "node_peak_rss_mb": _node_peak_metrics(build_report),
             "phase_peak_rss_mb": dict(phase_peaks),
             "kind_relay": relay, "kis_master": kis_master},
            None,
        )
    return SealRun(
        "SEALED", "",
        {"data_session": data_session.isoformat(), **dict(base_metrics),
         "sealed": sealed, "sealed_at": _aware(sealed_at).astimezone(KRX_TZ).isoformat(),
         "peak_rss_mb": _peak_rss_mb(), "node_peak_rss_mb": _node_peak_metrics(build_report),
         "phase_peak_rss_mb": dict(phase_peaks),
         "build_s": build_s, "decide_s": decide_s, "shadow_s": shadow_s,
         "relay_s": relay_s, "kind_relay": relay, "kis_master": kis_master},
        sealed_at,
    )


@dataclass(frozen=True)
class BrokerSealCheck:
    allowed: bool
    reason: str
    grant: BrokerGrant | None


_REGULAR_OPEN: Final = (9, 0, 0)


def _verified_open(day: date) -> datetime:
    from src.core.krx_calendar import verified_session_open, xkrx_calendar_through

    for moment in xkrx_calendar_through(day).sessions:
        local = moment.astimezone(KRX_TZ)
        if local.date() == day:
            return verified_session_open(day, local)
    raise PITDataError(f"{day.isoformat()} is not an XKRX session")


def _at_regular_open(moment: datetime) -> bool:
    return (moment.hour, moment.minute, moment.second) == _REGULAR_OPEN


def _eligibility_document(state_root: Path) -> Mapping[str, object] | None:
    from src.data.broker_seal_eligibility import BROKER_SEAL_ELIGIBILITY_FILE

    try:
        document = json.loads((Path(state_root) / BROKER_SEAL_ELIGIBILITY_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return document if isinstance(document, dict) else None


def _string_list(value: object) -> list[str]:
    return [str(item) for item in value] if isinstance(value, list) else []


def _broker_seal_check(root: Path, *, today: date, data_session: date, now: datetime) -> BrokerSealCheck:
    """Whether a KRX-absent session may be sealed from broker evidence; never raises, any failure refuses."""
    try:
        return _broker_seal_check_unguarded(root, today=today, data_session=data_session, now=now)
    except Exception as exc:
        _LOG.warning("[OPS] stage=broker_seal_check status=FAILED error=%s", type(exc).__name__)
        return BrokerSealCheck(allowed=False, reason=f"check_error:{type(exc).__name__}", grant=None)


def _broker_seal_check_unguarded(root: Path, *, today: date, data_session: date, now: datetime) -> BrokerSealCheck:
    """Whether a KRX-absent session may be sealed from broker evidence; ``reason`` is the first failing item."""
    import polars as pl

    from src.config import load_runtime_config
    from src.data import broker_daily_panel as panel
    from src.data import broker_seal_eligibility as seal
    from src.data.broker_grant import BrokerGrant, load_active_grant, load_active_grants
    from src.data.daily_market_silver import PriceState
    from src.data.dataset_registry import DatasetRegistry
    from src.data.datasets import file_sha256
    from src.data.evidence_sources import DBSEC_SERIES_CHART_SOURCE, DBSEC_TICKER_MASTER_SOURCE, KRX_DAILY_MARKET_SOURCE
    from src.data.kis_listing import session_listing_digest
    from src.data.receipt_catalog import EvidenceStatus, ReceiptCatalog
    from src.data.runtime import resolve_data_runtime

    def _refused(reason: str) -> BrokerSealCheck:
        return BrokerSealCheck(allowed=False, reason=reason, grant=None)

    def _success(entry: ReceiptIndexEntry | None) -> bool:
        return entry is not None and entry.status is EvidenceStatus.SUCCESS

    workspace = resolve_data_runtime(data_root=Path(root)).workspace
    state_root = workspace.state_root
    policy = seal.load_broker_seal_policy(load_runtime_config().broker_seal)
    primary = seal.is_broker_primary(policy, today)
    eligibility = _eligibility_document(state_root)
    if eligibility is None:
        return _refused("no_eligibility")
    if eligibility.get("eligible") is not True:
        return _refused("ineligible")
    try:
        evaluated = _aware(datetime.fromisoformat(str(eligibility.get("evaluated_at"))))
    except ValueError:
        return _refused("stale_eligibility")
    age_days = (now.astimezone(KRX_TZ).date() - evaluated.astimezone(KRX_TZ).date()).days
    if age_days < 0 or (not primary and age_days > policy.max_eligibility_age_days):
        return _refused("stale_eligibility")
    try:
        opens_regular = _at_regular_open(_verified_open(today)) and _at_regular_open(_verified_open(data_session))
    except PITDataError:
        opens_regular = False
    if not opens_regular:
        return _refused("shifted_session")
    try:
        previous = _previous_session(today)
    except PITDataError:
        previous = None
    if data_session != previous:
        return _refused("not_previous_session")
    try:
        before_data = _previous_session(data_session)
    except PITDataError:
        return _refused("consecutive_broker_session")
    catalog = ReceiptCatalog(workspace.bronze_root / "catalog")
    if primary:
        try:
            active_grants = load_active_grants(state_root=state_root, catalog=catalog)
        except PITDataError:
            return _refused("consecutive_broker_session")
        if any(grant.session == data_session for grant in active_grants):
            return _refused("consecutive_broker_session")
    else:
        try:
            active = load_active_grant(state_root=state_root, catalog=catalog)
        except PITDataError:
            return _refused("consecutive_broker_session")
        before_entry = catalog.latest(source=KRX_DAILY_MARKET_SOURCE, natural_keys={before_data.isoformat()}).get(
            before_data.isoformat()
        )
        if active is not None or not _success(before_entry):
            return _refused("consecutive_broker_session")

    iso = data_session.isoformat()
    panel_path = Path(state_root) / panel.BROKER_PANEL_DIR / f"session={iso}" / "part.parquet"
    try:
        dataset_id = DatasetRegistry(state_root).require("daily_market")
        krx_before = _silver_session_frame(workspace.silver_root, dataset_id, before_data)
        broker_frame = pl.read_parquet(panel_path) if panel_path.is_file() else None
    except (PITDataError, OSError, pl.exceptions.PolarsError):
        return _refused("panel_incomplete")
    if broker_frame is None or krx_before is None:
        return _refused("panel_incomplete")
    if set(broker_frame.get_column("policy_version").unique().to_list()) != {panel.BROKER_PANEL_REVISION}:
        return _refused("panel_incomplete")
    tradable = PriceState.TRADABLE.value
    broker_tradable = int((broker_frame.get_column("price_state") == tradable).sum())
    krx_tradable = int((krx_before.get_column("price_state") == tradable).sum())
    if broker_tradable < policy.min_tradable_share * krx_tradable:
        return _refused("panel_incomplete")

    series = catalog.latest(source=DBSEC_SERIES_CHART_SOURCE, natural_keys={iso}).get(iso)
    if series is None or not _success(series):
        return _refused("series_missing")
    master = catalog.latest(source=DBSEC_TICKER_MASTER_SOURCE, natural_keys={iso}).get(iso)
    if master is None or not _success(master):
        return _refused("master_missing")
    grant = BrokerGrant(
        session=data_session,
        panel_path=str(panel_path),
        panel_sha256=file_sha256(panel_path),
        series_content_hash=series.content_hash,
        universe_carry_from=before_data,
        created_at=_aware(now).isoformat(),
        listing_digest=session_listing_digest(
            catalog, data_session, min_tickers=int(policy.min_tradable_share * krx_before.height)
        ),
    )
    return BrokerSealCheck(allowed=True, reason="", grant=grant)


def _seal_from_broker(
    root: Path, *, job: str, source: str, today: date, data_session: date, now: Callable[[], datetime],
    started: float, base_metrics: Mapping[str, object], grant: BrokerGrant,
    decision_deadline: datetime,
) -> int:
    """Write the grant, seal the session from broker evidence and record it as DEGRADED sealed_from_broker."""
    from src.data.broker_grant import write_broker_grant
    from src.data.runtime import resolve_data_runtime

    if _aware(now()) >= decision_deadline:
        _record(root, job, "NO_DECISION", today, _aware(now()), reason="decision_deadline", metrics=dict(base_metrics))
        return DEFERRED_EXIT
    state_root = resolve_data_runtime(data_root=Path(root)).workspace.state_root
    try:
        write_broker_grant(grant, state_root=state_root)
    except PITDataError as exc:
        _record(root, job, "DEGRADED", today, _aware(now()), reason=type(exc).__name__, metrics=dict(base_metrics))
        return 1
    result = _run_seal_phases(root, today=today, data_session=data_session, now=now, base_metrics=base_metrics, deadline=decision_deadline)
    if result.outcome != "SEALED" or result.sealed_at is None:
        _record(root, job, result.outcome, today, _aware(now()), reason=result.reason, metrics=result.metrics)
        return DEFERRED_EXIT if result.reason == "decision_deadline" else 1
    eligibility = _eligibility_document(state_root) or {}
    metrics: dict[str, object] = {
        **result.metrics,
        "elapsed_s": time.monotonic() - started,
        "broker_grant": grant.created_at,
        "eligibility_sessions": _string_list(eligibility.get("evidence_sessions")),
    }
    _record(root, job, "DEGRADED", today, _aware(now()), reason="sealed_from_broker", metrics=metrics)
    _resolve_after_seal(root, today=today, now=now, sealed_at=result.sealed_at, source=source)
    return 0


def _decision_deadline(today: date) -> datetime:
    return datetime(today.year, today.month, today.day, _DEADLINE_HOUR, _DEADLINE_MINUTE, tzinfo=KRX_TZ)


def _morning_impl(
    root: Path, *, today: date, data_session: date, now: Callable[[], datetime],
    started: float, wait: KrxWait, wait_s: float,
) -> int:
    decision_deadline = _decision_deadline(today)
    base_metrics: dict[str, object] = {
        "data_session": data_session.isoformat(), "wait_s": wait_s,
        "polls": wait.polls, "poll_errors": wait.poll_errors, "last_poll_error": wait.last_error,
        "decision_deadline": decision_deadline.isoformat(),
        "krx_poll_cutoff": (decision_deadline - _SEAL_RESERVE).isoformat(),
        **_unit_failure_metrics(dict(wait.unit_failure_types), wait.last_unit_error),
    }
    if _aware(now()) >= decision_deadline:
        _record(root, "morning", "NO_DECISION", today, _aware(now()), reason="decision_deadline", metrics=base_metrics)
        return DEFERRED_EXIT
    if not wait.present:
        reason = (
            f"krx_poll_error_at_deadline:{wait.last_error}"
            if wait.last_poll_raised and wait.last_error is not None
            else "krx_absent_at_deadline"
        )
        check = _broker_seal_check(root, today=today, data_session=data_session, now=_aware(now()))
        if check.grant is not None:
            return _seal_from_broker(root, job="morning", source="morning", today=today, data_session=data_session,
                                     now=now, started=started, base_metrics=base_metrics, grant=check.grant,
                                     decision_deadline=decision_deadline)
        _record(
            root, "morning", "NO_DECISION", today, _aware(now()), reason=reason,
            metrics={**base_metrics, "peak_rss_mb": _peak_rss_mb(), "node_peak_rss_mb": {},
                      "broker_seal_refused": check.reason},
        )
        # KRX simply had no T-1 bars: expected no-action (one NO_SEAL page via the unit hook); a raising poll pages.
        return DEFERRED_EXIT if reason == "krx_absent_at_deadline" else 1
    result = _run_seal_phases(root, today=today, data_session=data_session, now=now, base_metrics=base_metrics, deadline=decision_deadline)
    if result.outcome != "SEALED" or result.sealed_at is None:
        _record(root, "morning", result.outcome, today, _aware(now()),
                reason=result.reason, metrics=result.metrics)
        return DEFERRED_EXIT if result.reason == "decision_deadline" else 1
    elapsed_s = time.monotonic() - started
    metrics: dict[str, object] = {**result.metrics, "elapsed_s": elapsed_s}
    opened = datetime(today.year, today.month, today.day, _LATE_SEAL_HOUR, tzinfo=KRX_TZ)
    if _aware(result.sealed_at).astimezone(KRX_TZ) >= opened:
        _record(root, "morning", "DEGRADED", today, _aware(now()), reason="late_seal", metrics=metrics)
        _resolve_after_seal(root, today=today, now=now, sealed_at=result.sealed_at, source="morning")
        return 1
    _record(root, "morning", "OK", today, _aware(now()), metrics=metrics)
    _resolve_after_seal(root, today=today, now=now, sealed_at=result.sealed_at, source="morning")
    return 0


def morning(data_root: Path, *, today: date, now: Callable[[], datetime], sleep: Callable[[float], None]) -> int:
    """Wait for yesterday's KRX bars, refresh the KRX-derived nodes, seal the decision, update the shadow ledger."""
    root = Path(data_root)
    if not trading_day(today):
        _record(root, "morning", "SKIPPED", today, _aware(now()), reason="non_trading_day")
        return 0
    if _production_spec_refusal(root, "morning", today, now()):
        return 1
    with exclusive_run_lock(root / MORNING_LOCK_RELPATH) as held:
        if not held:
            _record(root, "morning", "DEGRADED", today, _aware(now()), reason="morning_lock_held")
            return 1
        refused = _guard_headroom(root)
        if refused is not None:
            _record(root, "morning", "DEGRADED", today, _aware(now()), reason=str(refused)[:300],
                    metrics={"guard": "headroom", "available_mb": refused.available_mb,
                             "free_disk_gb": refused.free_disk_gb,
                             "peak_rss_mb": _peak_rss_mb(), "node_peak_rss_mb": {}})
            return 1
        try:
            data_session = _previous_session(today)
        except PITDataError as exc:
            _record(root, "morning", "DEGRADED", today, _aware(now()), reason=type(exc).__name__)
            return 1
        started = time.monotonic()
        deadline = _decision_deadline(today)
        try:
            wait = _wait_for_krx(root, data_session, now=now, sleep=sleep, deadline=deadline - _SEAL_RESERVE)
        except KrxPollWorkerUnreapedError:
            _record(root, "morning", "NO_DECISION", today, _aware(now()), reason="krx_worker_not_reaped")
            return DEFERRED_EXIT
        except Exception as exc:
            _log_job_failure("morning", exc)
            outcome = "NO_DECISION" if isinstance(exc, PITDataError) else "DEGRADED"
            _record(root, "morning", outcome, today, _aware(now()), reason=type(exc).__name__)
            return 1
        wait_s = time.monotonic() - started
        return _morning_impl(root, today=today, data_session=data_session, now=now,
                             started=started, wait=wait, wait_s=wait_s)


def morning_late(data_root: Path, *, today: date, now: Callable[[], datetime]) -> int:
    """Retry a missed morning seal with available evidence before the decision deadline."""
    from src.ops.run_outcome import load_run_outcomes

    root = Path(data_root)
    if not trading_day(today):
        _record(root, MORNING_LATE_JOB, "SKIPPED", today, _aware(now()), reason="non_trading_day")
        return 0
    if today != _aware(now()).astimezone(KRX_TZ).date():
        _record(root, MORNING_LATE_JOB, "DEGRADED", today, _aware(now()), reason="date_not_current")
        return 1
    if _production_spec_refusal(root, MORNING_LATE_JOB, today, now()):
        return 1
    with exclusive_run_lock(root / MORNING_LOCK_RELPATH) as held:
        if not held:
            _record(root, MORNING_LATE_JOB, "DEGRADED", today, _aware(now()), reason="morning_lock_held")
            return 1
        started = _aware(now())
        mono_start = time.monotonic()
        try:
            already = _sealed_at_for(_research_paths(root).decisions, today)
        except (ValueError, PITDataError) as exc:
            _record(root, MORNING_LATE_JOB, "DEGRADED", today, _aware(now()), reason=type(exc).__name__)
            return 1
        if already is not None:
            _record(root, MORNING_LATE_JOB, "SKIPPED", today, _aware(now()), reason="already_sealed",
                    metrics={"sealed_at": _aware(already).astimezone(KRX_TZ).isoformat()})
            _resolve_after_seal(root, today=today, now=now, sealed_at=already, source="morning_late")
            return 0
        refused = _guard_headroom(root)
        if refused is not None:
            _record(root, MORNING_LATE_JOB, "DEGRADED", today, _aware(now()), reason=str(refused)[:300],
                    metrics={"guard": "headroom", "available_mb": refused.available_mb,
                             "free_disk_gb": refused.free_disk_gb,
                             "peak_rss_mb": _peak_rss_mb(), "node_peak_rss_mb": {}})
            return 1
        try:
            data_session = _previous_session(today)
        except PITDataError as exc:
            _record(root, MORNING_LATE_JOB, "DEGRADED", today, _aware(now()), reason=type(exc).__name__)
            return 1
        try:
            rerun_of: object = load_run_outcomes(root / "ops" / "events", today).get("morning")
        except Exception:
            rerun_of = None
        decision_deadline = _decision_deadline(today)
        if _aware(now()) >= decision_deadline:
            _record(root, MORNING_LATE_JOB, "NO_DECISION", today, _aware(now()), reason="decision_deadline")
            return DEFERRED_EXIT
        evidence_check_started = time.monotonic()
        poll_failures: list[CollectionStepReport] = []
        cutoff = decision_deadline - _SEAL_RESERVE
        try:
            decision_time = _aware(now())
            if decision_time < cutoff:
                present = _isolated_krx_poll(
                    root, data_session, decision_time, cutoff,
                    timeout=(cutoff - decision_time).total_seconds(), failures=poll_failures,
                )
            else:
                present = _data_session_present(root, data_session)
        except KrxPollWorkerUnreapedError:
            _record(root, MORNING_LATE_JOB, "NO_DECISION", today, _aware(now()), reason="krx_worker_not_reaped")
            return DEFERRED_EXIT
        except KrxPollDeadlineError:
            present = _data_session_present(root, data_session)
        except Exception as exc:
            outcome = "NO_DECISION" if isinstance(exc, PITDataError) else "DEGRADED"
            _record(root, MORNING_LATE_JOB, outcome, today, _aware(now()), reason=type(exc).__name__,
                    metrics={"data_session": data_session.isoformat(), "late": True, "rerun_of": rerun_of})
            return 1
        base_metrics: dict[str, object] = {
            "data_session": data_session.isoformat(), "rerun_of": rerun_of, "late": True,
            "wait_s": time.monotonic() - evidence_check_started,
            "decision_deadline": decision_deadline.isoformat(),
            **_unit_failure_metrics(*_unit_failure_summary(poll_failures)),
        }
        if not present:
            check = _broker_seal_check(root, today=today, data_session=data_session, now=_aware(now()))
            if check.grant is not None:
                return _seal_from_broker(
                    root, job=MORNING_LATE_JOB, source="morning_late", today=today, data_session=data_session,
                    now=now, started=mono_start, decision_deadline=decision_deadline,
                    base_metrics=base_metrics, grant=check.grant,
                )
            _record(root, MORNING_LATE_JOB, "NO_DECISION", today, _aware(now()), reason="krx_absent_late",
                    metrics={**base_metrics, "peak_rss_mb": _peak_rss_mb(), "node_peak_rss_mb": {},
                             "broker_seal_refused": check.reason})
            return DEFERRED_EXIT
        result = _run_seal_phases(root, today=today, data_session=data_session, now=now,
                                  base_metrics=base_metrics, deadline=decision_deadline)
        if result.outcome != "SEALED" or result.sealed_at is None:
            _record(root, MORNING_LATE_JOB, result.outcome, today, _aware(now()),
                    reason=result.reason, metrics=result.metrics)
            return 1
        sealed_at = _aware(result.sealed_at).astimezone(KRX_TZ)
        if sealed_at < started:
            _record(root, MORNING_LATE_JOB, "DEGRADED", today, _aware(now()),
                    reason="sealed_at_before_start", metrics=result.metrics)
            return 1
        opened = datetime(today.year, today.month, today.day, _LATE_SEAL_HOUR, tzinfo=KRX_TZ)
        elapsed_s = time.monotonic() - mono_start
        metrics: dict[str, object] = {
            **result.metrics, "elapsed_s": elapsed_s, "late": True,
            "sealed_at": sealed_at.isoformat(), "rerun_of": rerun_of,
            "sealed_before_open": sealed_at < opened, "data_session": data_session.isoformat(),
        }
        _record(root, MORNING_LATE_JOB, "DEGRADED", today, _aware(now()), reason="late_seal",
                metrics=metrics)
        _resolve_after_seal(root, today=today, now=now, sealed_at=sealed_at, source="morning_late")
        return 0


def _tool_path() -> Path:
    return Path(__file__).resolve().parents[2] / "tools" / "devops" / "lake_backup.py"


def _backup_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "config" / "data" / "lake_backup.toml"


def _confirmed_bronze_paths(*, config_path: Path, work_root: Path) -> set[str]:
    import shutil
    import tomllib

    from src.data import lake_backup as lake

    config = tomllib.loads(Path(config_path).read_text(encoding="utf-8"))
    rclone = shutil.which("rclone") or str(Path.home() / ".local" / "bin" / "rclone")
    store = lake.RcloneStore(str(config["remote"]).rstrip("/") + "/bronze", rclone_bin=rclone)
    work = Path(work_root) / "bronze-index"
    work.mkdir(parents=True, exist_ok=True)
    try:
        return {entry.path for entry in lake._load_index(store, work)}  # noqa: SLF001
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _is_older_than(path: Path, cutoff_ts: float) -> bool:
    return path.is_file() and path.stat().st_mtime < cutoff_ts


def _prune_bronze(data_root: Path, *, now: datetime, confirmed: set[str] | None = None) -> dict[str, object]:
    from src.data.payload_store import pack_loose
    from src.data.runtime import resolve_data_runtime

    runtime = resolve_data_runtime(data_root=Path(data_root))
    bronze_root = runtime.workspace.bronze_root
    offsite = set(confirmed) if confirmed is not None else _confirmed_bronze_paths(
        config_path=_backup_config_path(), work_root=Path(data_root) / "state" / "lake_tmp"
    )
    cutoff = _aware(now).timestamp() - BRONZE_PRUNE_AFTER.total_seconds()
    eligible: set[str] = set()
    for rel in offsite:
        try:
            if _is_older_than(bronze_root / rel, cutoff):
                eligible.add(rel)
        except OSError:
            continue
    kinds = sorted(
        item.name
        for item in bronze_root.iterdir()
        if item.is_dir() and not item.is_symlink() and item.name not in ("catalog", "_packs")
    ) if bronze_root.is_dir() else []
    report = pack_loose(bronze_root, kinds=kinds, offsite_paths=eligible, remove=True, paths=eligible)
    return {
        "packed": report.packed,
        "removed": report.removed,
        "skipped_unverified": report.skipped_unverified,
        "raw_bytes": report.raw_bytes,
        "packed_bytes": report.packed_bytes,
    }


def daily_push_sources(config_path: Path) -> tuple[str, ...]:
    """Names of the backup sources marked ``daily = true`` in the lake backup config, in config order.

    Raises:
        PITDataError: no source is marked daily.
    """
    import tomllib

    config = tomllib.loads(Path(config_path).read_text(encoding="utf-8"))
    names = tuple(str(row["name"]) for row in config.get("source", ()) if row.get("daily") is True)
    if not names:
        raise PITDataError(f"lake backup config marks no daily source: {config_path}")
    return names


_BACKUP_PUSH_TIMEOUT_S: Final = 2 * 3600 + 30 * 60


def _push_backup_sources(*, status_path: Path, no_lock: bool) -> dict[str, object]:
    command = [sys.executable, str(_tool_path()), "push", "--status", str(status_path),
               "--data-root", str(status_path.parent.parent)]
    for name in daily_push_sources(_backup_config_path()):
        command += ["--source", name]
    if no_lock:
        command += ["--no-lock"]
    # stderr is inherited so the tool's progress lines reach journald; only the JSON report on stdout is captured.
    try:
        completed = subprocess.run(  # noqa: S603
            command, stdout=subprocess.PIPE, text=True, timeout=_BACKUP_PUSH_TIMEOUT_S, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise PITDataError(f"lake backup push timed out: {exc}") from exc
    if completed.returncode != 0:
        raise PITDataError(f"lake backup push failed rc={completed.returncode}")
    try:
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError) as exc:
        raise PITDataError(f"lake backup push returned no report: {exc}") from exc
    return {str(key): value for key, value in dict(payload).items()}


def _as_int(value: object) -> int:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0


def _ensure_backup_failure_status(path: Path, moment: datetime) -> None:
    from datetime import UTC

    previous: dict[str, object] = {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            previous = payload
    except (OSError, ValueError):
        previous = {}
    if previous.get("rc") not in (None, 0):
        return
    last_ok = previous.get("last_ok_at")
    if last_ok is None and previous.get("rc") == 0:
        last_ok = previous.get("finished_at")
    failed = {"finished_at": _aware(moment).astimezone(UTC).isoformat(), "rc": 1,
              "last_ok_at": last_ok, "sources": {}}
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".backup-status.", suffix=".tmp", delete=False) as handle:
        handle.write(json.dumps(failed) + "\n")
        handle.flush()
        temporary = Path(handle.name)
    temporary.replace(path)


def _failure_detail(exc: BaseException) -> str:
    from src.config.secrets import environment_snapshot
    from src.ops.alerts import collect_secret_values, redact

    return redact(str(exc), collect_secret_values(environment_snapshot()))[:300]


def _prune_datasets_after_push(
    root: Path, *, sources: dict[str, object], push_started_ts: float,
) -> dict[str, object]:
    if "silver" not in sources or "gold" not in sources:
        return {"dataset_prune": "skipped_no_push"}
    try:
        with exclusive_run_lock(root / MORNING_LOCK_RELPATH) as held:
            if not held:
                return {"dataset_prune": "skipped_lock_held"}
            return _prune_unreferenced_datasets(root, created_before_ts=push_started_ts)
    except Exception as exc:
        return {"prune_error": type(exc).__name__}


@contextlib.contextmanager
def _timed_stage(stage: str, elapsed: dict[str, float]) -> Iterator[None]:
    started = time.monotonic()
    try:
        yield
    finally:
        elapsed[stage] = time.monotonic() - started
        _LOG.info("[OPS] command=backup stage=%s elapsed_s=%.1f", stage, elapsed[stage])


def _stage_elapsed(elapsed: Mapping[str, float]) -> dict[str, object]:
    return {"elapsed_s": {stage: round(seconds, 1) for stage, seconds in elapsed.items()}}


def backup(data_root: Path, *, now: datetime, no_lock: bool = False) -> int:
    """Push the config's daily sources to Drive, then prune Bronze and superseded datasets that were pushed."""
    root = Path(data_root)
    moment = _aware(now)
    run_date = moment.astimezone(KRX_TZ).date()
    refused = _guard_headroom(root)
    if refused is not None:
        _record(root, "backup", "DEGRADED", run_date, moment, reason=str(refused)[:300],
                metrics={"guard": "headroom", "available_mb": refused.available_mb, "free_disk_gb": refused.free_disk_gb})
        return 1
    status_path = root / "state" / "lake_backup_status.json"
    push_started_ts = moment.timestamp()
    elapsed: dict[str, float] = {}
    try:
        with _timed_stage("push", elapsed):
            sources = _push_backup_sources(status_path=status_path, no_lock=no_lock)
    except Exception as exc:
        _log_job_failure("backup", exc)
        _ensure_backup_failure_status(status_path, moment)
        _record(root, "backup", "DEGRADED", run_date, moment, reason=type(exc).__name__,
                metrics={"detail": _failure_detail(exc), **_stage_elapsed(elapsed)})
        return 1
    try:
        with _timed_stage("prune_bronze", elapsed):
            pruned = _prune_bronze(root, now=moment)
    except Exception as exc:
        _log_job_failure("backup", exc)
        _record(root, "backup", "DEGRADED", run_date, moment, reason=type(exc).__name__,
                metrics={"sources": sorted(sources), "detail": _failure_detail(exc), **_stage_elapsed(elapsed)})
        return 1
    with _timed_stage("prune_datasets", elapsed):
        dataset_prune = _prune_datasets_after_push(root, sources=sources, push_started_ts=push_started_ts)
    _record(root, "backup", "OK", run_date, moment,
            metrics={"sources": sorted(sources), "removed": _as_int(pruned.get("removed")), **dataset_prune,
                     **_stage_elapsed(elapsed)})
    return 0


_BACKUP_GC_KEEP_DAILY: Final = 14
_BACKUP_GC_KEEP_MONTHLY: Final = 120
_BACKUP_GC_LOCK_FILE: Final = "/run/quant-gdrive.lock"
_BACKUP_GC_LOCK_WAIT_S: Final = 3600
_BACKUP_GC_TIMEOUT_S: Final = 2 * 3600
# Exit code the backup tool returns when the shared Drive lock wait expires.
_BACKUP_LOCK_TIMEOUT_RC: Final = 75


def _run_backup_gc_tool(data_root: Path) -> tuple[int, dict[str, dict[str, object]]]:
    command = [sys.executable, str(_tool_path()), "gc", "--apply", "--lock-file", _BACKUP_GC_LOCK_FILE,
               "--keep-daily", str(_BACKUP_GC_KEEP_DAILY), "--keep-monthly", str(_BACKUP_GC_KEEP_MONTHLY),
               "--lock-wait-s", str(_BACKUP_GC_LOCK_WAIT_S), "--data-root", str(data_root)]
    for name in daily_push_sources(_backup_config_path()):
        command += ["--source", name]
    # stderr is inherited so the tool's progress lines reach journald; only the JSON report on stdout is captured.
    try:
        completed = subprocess.run(  # noqa: S603
            command, stdout=subprocess.PIPE, text=True, timeout=_BACKUP_GC_TIMEOUT_S, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise PITDataError(f"lake backup gc timed out: {exc}") from exc
    try:
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError) as exc:
        raise PITDataError(f"lake backup gc returned no report: {exc}") from exc
    report = {str(name): dict(value) for name, value in dict(payload).items() if isinstance(value, dict)}
    return completed.returncode, report


def _gc_source_metrics(value: dict[str, object]) -> dict[str, object]:
    retained = value.get("retained")
    return {
        "delete": _as_int(value.get("delete")),
        "delete_mib": value.get("delete_mib"),
        "orphans": _as_int(value.get("orphans")),
        "keep": _as_int(value.get("keep")),
        "retained": len(retained) if isinstance(retained, list) else 0,
        "applied": value.get("applied") is True,
        "error": value.get("error"),
    }


def backup_gc(data_root: Path, *, now: datetime) -> int:
    """Delete Drive archives that no retained lake state needs, holding the shared Drive lock."""
    root = Path(data_root)
    moment = _aware(now)
    run_date = moment.astimezone(KRX_TZ).date()
    try:
        returncode, report = _run_backup_gc_tool(root)
    except Exception as exc:
        _log_job_failure("backup-gc", exc)
        _record(root, "backup-gc", "DEGRADED", run_date, moment, reason=type(exc).__name__,
                metrics={"detail": _failure_detail(exc)})
        return 1
    sources = {name: _gc_source_metrics(value) for name, value in report.items()}
    if returncode == _BACKUP_LOCK_TIMEOUT_RC:
        _record(root, "backup-gc", "DEGRADED", run_date, moment, reason="lock_timeout", metrics={"sources": sources})
        return DEFERRED_EXIT
    failed = sorted(name for name, value in report.items() if "error" in value)
    if returncode != 0 or failed:
        reason = "source_error" if failed else f"rc_{returncode}"
        _record(root, "backup-gc", "DEGRADED", run_date, moment, reason=reason,
                metrics={"sources": sources, "failed": failed})
        return 1
    _record(root, "backup-gc", "OK", run_date, moment, metrics={"sources": sources})
    return 0


def _alerts_dir(data_root: Path) -> Path:
    return Path(data_root) / "ops" / "alerts"


def _heartbeat_critical(data_root: Path, today: date) -> list[str]:
    """Critical incidents of today's audit heartbeat; empty when missing, stale or malformed."""
    from src.ops.audit import AUDIT_HEARTBEAT_RELPATH

    try:
        payload = json.loads((Path(data_root) / AUDIT_HEARTBEAT_RELPATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(payload, dict) or payload.get("snapshot_date") != today.isoformat():
        return []
    raw = payload.get("critical_incidents")
    return [str(item) for item in raw] if isinstance(raw, list) else []


def _alert_sender() -> tuple[AlertSender | None, frozenset[str]]:
    from src.config.secrets import environment_snapshot
    from src.ops.alerts import collect_secret_values, sender_from_env

    return sender_from_env(), collect_secret_values(environment_snapshot())


def _drain_best_effort(
    sender: AlertSender | None, alerts_dir: Path, secrets: frozenset[str], now: datetime,
) -> None:
    from src.ops.alerts import drain_outbox

    try:
        drain_outbox(sender=sender, alerts_dir=alerts_dir, secret_values=secrets, now=now)
    except OSError:
        _LOG.debug("[OPS] alert drain best-effort failed")


def _page(
    data_root: Path,
    kinds: tuple[IncidentKind, ...],
    *,
    sender: AlertSender | None,
    secrets: frozenset[str],
    today: date,
    moment: datetime,
) -> bool:
    """Mail each critical incident once per day; True when any page could only be queued."""
    from src.ops.alert_policy import build_page, load_open_incidents, save_open_incidents
    from src.ops.alerts import DispatchOutcome, dispatch

    alerts_dir = _alerts_dir(data_root)
    queued = False
    opened = load_open_incidents(data_root)
    for kind in kinds:
        outcome = dispatch(build_page(kind, today), sender=sender, alerts_dir=alerts_dir, now=moment,
                           secret_values=secrets)
        queued = queued or outcome is DispatchOutcome.QUEUED
        opened.setdefault(kind, today.isoformat())
        _LOG.info("[OPS] command=page incident=%s outcome=%s", kind.value, outcome.name)
    if kinds:
        try:
            save_open_incidents(data_root, opened)
        except OSError:
            _LOG.debug("[OPS] incident state write failed")
    return queued


_AUDIT_RESOLVED_EVIDENCE: Final = "일일 감사(21:40)에서 해당 위험 항목 없음"


def _announce_resolved(
    data_root: Path,
    kinds: Collection[IncidentKind],
    *,
    today: date,
    moment: datetime,
    evidence: str,
    sender: AlertSender | None,
    secrets: frozenset[str],
) -> list[IncidentKind]:
    """Mail ``해결됨`` for each open incident in ``kinds`` and drop it from the open map; returns those kinds."""
    from src.ops.alert_policy import build_resolved, load_open_incidents, save_open_incidents
    from src.ops.alerts import dispatch

    alerts_dir = _alerts_dir(data_root)
    opened = load_open_incidents(data_root)
    resolved = [kind for kind in opened if kind in kinds]
    for kind in resolved:
        dispatch(build_resolved(kind, today, evidence=evidence), sender=sender, alerts_dir=alerts_dir,
                 now=moment, secret_values=secrets)
        del opened[kind]
    if resolved:
        try:
            save_open_incidents(data_root, opened)
        except OSError:
            _LOG.debug("[OPS] incident state write failed")
    return resolved


def _resolve_after_seal(
    root: Path, *, today: date, now: Callable[[], datetime], sealed_at: datetime, source: str,
) -> None:
    """Announce that a decision seal now clears no_seal and preseal_blocked; never raises."""
    from src.ops.alert_policy import IncidentKind

    try:
        sender, secrets = _alert_sender()
        seal_kst = _aware(sealed_at).astimezone(KRX_TZ)
        _announce_resolved(
            root, (IncidentKind.NO_SEAL, IncidentKind.PRESEAL_BLOCKED), today=today, moment=_aware(now()),
            evidence=f"{seal_kst:%H:%M} 장전 결정 봉인 완료({source})", sender=sender, secrets=secrets,
        )
    except Exception as exc:
        _LOG.warning("[OPS] command=resolve_after_seal status=FAILED reason=%s", type(exc).__name__)


_CREDENTIAL_NOTICES: Final[dict[str, tuple[str, str]]] = {
    "credential_expiry_notice": (
        "[알림][kse] 자격증명 갱신 필요",
        "api-manager에서 check --consumer kse로 확인하고 포털 갱신 뒤 renew --publish 하세요.",
    ),
    "credential_registry": (
        "[알림][kse] 자격증명 등록부 확인 필요",
        "api-manager에서 publish로 등록부를 VPS에 다시 올리세요.",
    ),
}


def _credential_notices(
    issues: list[object],
    *,
    sender: AlertSender | None,
    secrets: frozenset[str],
    alerts_dir: Path,
    today: date,
    moment: datetime,
) -> None:
    """Mail one plain notice per credential warning per day; never opens an incident or raises."""
    from src.ops.alerts import AlertMessage, dispatch

    for issue in issues:
        if not isinstance(issue, dict) or issue.get("key") not in _CREDENTIAL_NOTICES:
            continue
        key = str(issue["key"])
        subject, action = _CREDENTIAL_NOTICES[key]
        message = AlertMessage(
            subject=subject,
            body=f"무슨 일: {issue.get('text', '')}\n지금 할 일: {action}",
            key=f"credential_notice|{key}|{today.isoformat()}",
        )
        try:
            outcome = dispatch(message, sender=sender, alerts_dir=alerts_dir, now=moment, secret_values=secrets)
        except OSError:
            _LOG.debug("[OPS] credential notice dispatch failed")
            continue
        _LOG.info("[OPS] command=notice issue=%s outcome=%s", key, outcome.name)


def alert(data_root: Path, *, unit: str, result: str, exit_status: str, journal_tail: str, now: datetime) -> int:
    """Record one unit failure and page only critical incidents; 1 only when a page could just be queued."""
    from src.ops.alert_policy import record_unit_failure, unit_incidents
    from src.ops.alerts import failure_cause, redact

    root = Path(data_root)
    moment = _aware(now)
    today = moment.astimezone(KRX_TZ).date()
    sender, secrets = _alert_sender()
    _drain_best_effort(sender, _alerts_dir(root), secrets, moment)
    if exit_status != str(DEFERRED_EXIT):
        # A deferral (host contract C1) is expected no-action, so it never enters the failure ledger or a streak.
        try:
            record_unit_failure(root, unit=unit, result=result, exit_status=exit_status,
                                cause=failure_cause(redact(journal_tail, secrets)), now=moment)
        except OSError:
            _LOG.debug("[OPS] failure ledger append failed")
    critical = _heartbeat_critical(root, today) if unit == "kse-daily-audit.service" else []
    kinds = unit_incidents(unit, today=today, data_root=root, audit_critical=critical, exit_status=exit_status)
    if not kinds:
        _LOG.info("[OPS] command=alert unit=%s class=SILENT result=%s", unit, result)
        return 0
    return 1 if _page(root, kinds, sender=sender, secrets=secrets, today=today, moment=moment) else 0


def audit(data_root: Path, *, today: date, now: datetime) -> int:
    """Run the daily audit, page critical incidents and announce resolved ones; 1 only when a page was queued."""
    from src.ops.alert_policy import IncidentKind, evaluated_kinds, load_open_incidents
    from src.ops.alerts import count_undelivered

    root = Path(data_root)
    moment = _aware(now)
    alerts_dir = _alerts_dir(root)
    sender, secrets = _alert_sender()
    _drain_best_effort(sender, alerts_dir, secrets, moment)
    registry = read_secret("KSE_CREDENTIAL_REGISTRY", default="")
    heartbeat = run_daily_audit(
        root, today=today, now=moment, undelivered_alerts=count_undelivered(alerts_dir),
        registry_path=Path(registry) if registry else None,
    )
    raw = heartbeat.get("critical_incidents")
    kinds = tuple(IncidentKind(value) for value in raw) if isinstance(raw, list) else ()
    queued = _page(root, kinds, sender=sender, secrets=secrets, today=today, moment=moment)
    opened = load_open_incidents(root)
    checked = evaluated_kinds(str(heartbeat.get("day_kind", "")))
    resolved = _announce_resolved(
        root, [kind for kind in opened if kind in checked and kind not in kinds],
        today=today, moment=moment, evidence=_AUDIT_RESOLVED_EVIDENCE, sender=sender, secrets=secrets,
    )
    issues = heartbeat.get("open_issues")
    open_issues = issues if isinstance(issues, list) else []
    _credential_notices(open_issues, sender=sender, secrets=secrets, alerts_dir=alerts_dir, today=today, moment=moment)
    _LOG.info("[OPS] command=audit severity=%s issues=%d critical=%d resolved=%d queued=%s",
              str(heartbeat.get("severity", "")), len(open_issues),
              len(kinds), len(resolved), queued)
    return 1 if queued else 0


def alert_drain(data_root: Path, *, now: datetime) -> int:
    """Re-deliver queued alerts without waiting for a new incident; always 0 so a drain never pages."""
    from src.ops.alerts import count_undelivered

    root = Path(data_root)
    sender, secrets = _alert_sender()
    _drain_best_effort(sender, _alerts_dir(root), secrets, _aware(now))
    _LOG.info("[OPS] command=alert-drain undelivered=%d", count_undelivered(_alerts_dir(root)))
    return 0


def weekly_report(data_root: Path, *, today: date, now: datetime) -> int:
    """Aggregate the last seven days of outcomes into a weekly report file."""
    from datetime import timedelta

    from src.ops.run_outcome import load_run_outcomes

    root = Path(data_root)
    moment = _aware(now)
    days = [today - timedelta(days=offset) for offset in range(7)]
    summary = {day.isoformat(): load_run_outcomes(_events_root(root), day) for day in days}
    report = {
        "week_ending": today.isoformat(),
        "generated_at": moment.astimezone(KRX_TZ).isoformat(),
        "days": summary,
    }
    target = root / "ops" / "reports" / f"weekly-{today.isoformat()}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=str(target.parent), prefix=".weekly.", suffix=".tmp", delete=False
    ) as handle:
        handle.write(json.dumps(report, sort_keys=True, ensure_ascii=False) + "\n")
        handle.flush()
        temporary = Path(handle.name)
    temporary.replace(target)
    sys.stdout.write(json.dumps(report, sort_keys=True, ensure_ascii=False) + "\n")
    return 0


def _default_data_root() -> Path:
    from src.config.runtime import load_runtime_config

    return Path(load_runtime_config().data_root)


def _read_journal_tail(limit: int = 65536) -> str:
    try:
        stream = getattr(sys.stdin, "buffer", sys.stdin)
        data = stream.read(limit)
    except OSError:
        return ""
    raw = data.encode("utf-8", errors="replace") if isinstance(data, str) else bytes(data)
    if len(raw) > limit:
        raw = raw[:limit]
    return raw.decode("utf-8", errors="replace")


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="src.ops.jobs")
    parser.add_argument("--data-root", type=Path, required=False, default=None)
    parser.add_argument("--date", type=str, required=False, default=None)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("collect-eve")
    sub.add_parser("collect-dbsec")
    sub.add_parser("collect-close")
    sub.add_parser("morning")
    sub.add_parser("morning-late")
    sub.add_parser("prebuild")
    sub.add_parser("preseal")
    prune = sub.add_parser("backup")
    prune.add_argument("--no-lock", action="store_true")
    sub.add_parser("backup-gc")
    sub.add_parser("audit")
    sub.add_parser("weekly-report")
    failure = sub.add_parser("alert")
    failure.add_argument("--unit", required=True)
    failure.add_argument("--result", default="unknown")
    failure.add_argument("--exit-status", default="unknown")
    sub.add_parser("alert-drain")
    return parser.parse_args(argv)


_TERMINATION_JOBS: Final[Mapping[str, str]] = MappingProxyType({
    "collect-eve": "collect_eve", "collect-dbsec": "collect_dbsec", "collect-close": "collect_close",
    "morning": "morning", "morning-late": MORNING_LATE_JOB, "prebuild": PREBUILD_JOB,
    "preseal": "preseal", "backup": "backup", "backup-gc": "backup-gc",
})


def _dispatch(args: argparse.Namespace, data_root: Path, today: date, moment: datetime) -> int:
    if args.command == "collect-eve":
        return collect_eve(data_root, today=today, now=moment)
    if args.command == "collect-dbsec":
        return collect_dbsec(data_root, today=today, now=moment)
    if args.command == "collect-close":
        return collect_close(data_root, today=today, now=moment)
    if args.command == "preseal":
        from src.ops.preseal import preseal_check

        return preseal_check(data_root, today=today, now=moment)
    if args.command == "morning":
        return morning(data_root, today=today, now=lambda: datetime.now(KRX_TZ), sleep=time.sleep)
    if args.command == "morning-late":
        return morning_late(data_root, today=today, now=lambda: datetime.now(KRX_TZ))
    if args.command == "prebuild":
        return prebuild(data_root, today=today, now=moment)
    if args.command == "backup":
        return backup(data_root, now=moment, no_lock=args.no_lock)
    if args.command == "backup-gc":
        return backup_gc(data_root, now=moment)
    if args.command == "audit":
        return audit(data_root, today=today, now=moment)
    if args.command == "weekly-report":
        return weekly_report(data_root, today=today, now=moment)
    if args.command == "alert":
        return alert(
            data_root, unit=str(args.unit), result=str(args.result),
            exit_status=str(args.exit_status), journal_tail=_read_journal_tail(), now=moment,
        )
    if args.command == "alert-drain":
        return alert_drain(data_root, now=moment)
    raise SystemExit(f"unknown command {args.command}")  # pragma: no cover - argparse rejects unknown commands


def main(argv: list[str] | None = None) -> int:
    """Dispatch one scheduled operations command; returns the process exit code."""
    configure_job_logging()
    install_termination_handler()
    args = _parse_args(argv)
    data_root = Path(args.data_root) if args.data_root is not None else _default_data_root()
    today = date.fromisoformat(args.date) if args.date else datetime.now(KRX_TZ).date()
    moment = datetime.now(KRX_TZ)
    try:
        return _dispatch(args, data_root, today, moment)
    except JobTerminated as exc:
        _LOG.error("[SYS] command=%s status=TERMINATED signal=%s", args.command, exc.signal_name)
        job = _TERMINATION_JOBS.get(args.command)
        if job is not None:
            try:
                _record(data_root, job, "DEGRADED", today, datetime.now(KRX_TZ),
                        reason=f"terminated:{exc.signal_name}")
            except Exception as record_exc:
                _LOG.error("[SYS] command=%s status=record_failed error=%s", args.command,
                           type(record_exc).__name__, exc_info=record_exc)
        return 128 + exc.signum


if __name__ == "__main__":  # pragma: no cover - entrypoint glue
    raise SystemExit(main())
