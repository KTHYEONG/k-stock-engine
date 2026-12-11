"""LS evening evidence jobs: full listing with base prices, then full-day quotes for the same session.

Both jobs are due only for the current KST session, once it is past ``quote_final_time_kst``. A live snapshot
cannot be taken retroactively, so a missed evening stays a permanent gap instead of being back-filled.
"""

from __future__ import annotations

import hashlib
import json
import time as _time_module
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Final

from src.config.providers import ProviderPolicy
from src.core.krx_calendar import xkrx_session_calendar
from src.core.pit import EvidenceKind, PITDataError
from src.core.time import KRX_TZ
from src.data.evidence_sources import (
    LS_DAILY_QUOTE_SOURCE,
    LS_QUOTE_MASTER_SOURCE,
    raw_rows_envelope,
    source_contract,
)
from src.data.jobs.runner import JobContext, JobSpec, JobUnit
from src.data.payload_store import read_payload
from src.data.receipt_catalog import EvidenceStatus, ReceiptCatalog, ReceiptIndexEntry
from src.data.runtime import DataRuntime
from src.data.scoped_ingestion import ScopedBronzeWriter, ScopedRawPayload
from src.integrations.errors import ProviderRetryableError
from src.integrations.ls.client import LsClient
from src.integrations.quota import ProviderQuotaStateStore

__all__ = [
    "LS_QUOTE_CHUNK_UNITS",
    "LS_QUOTE_JOBS",
    "LsDailyQuoteJob",
    "LsQuoteMasterJob",
    "build_ls_quote_job_context",
    "resolve_ls_quote_job",
]

_ANSWERED: Final = frozenset({EvidenceStatus.SUCCESS, EvidenceStatus.EMPTY})
_EQUITY_GUBUNS: Final = frozenset({"1", "2"})
_ORDINARY_ETFGUBUN: Final = "0"
_MASTER_GUBUN: Final = "0"
# One session per runner chunk: each daily unit already fans out into batched t8407 calls.
LS_QUOTE_CHUNK_UNITS: Final = 1
_PROVIDER_LABEL: Final = "LS"


def _due_session(ctx: JobContext) -> date | None:
    """Current KST session once its evening snapshot window has opened; None otherwise."""
    moment = ctx.now()
    moment = (moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)).astimezone(KRX_TZ)
    day = moment.date()
    try:
        xkrx_session_calendar(start=day, end=day)
    except ValueError:  # the XKRX calendar raises for a day with no session
        return None
    final = datetime.combine(day, time.fromisoformat(ctx.provider.ls.quote_final_time_kst), KRX_TZ)
    return day if moment >= final else None


def _answered(ctx: JobContext, source: str, key: str) -> bool:
    entry = ctx.catalog.latest(source=source, natural_keys={key}).get(key)
    return entry is not None and entry.status in _ANSWERED


def _master_entry(ctx: JobContext, key: str) -> ReceiptIndexEntry | None:
    entry = ctx.catalog.latest(source=LS_QUOTE_MASTER_SOURCE, natural_keys={key}).get(key)
    if entry is None or entry.status is not EvidenceStatus.SUCCESS:
        return None
    return entry


def _master_rows(entry: ReceiptIndexEntry) -> list[Mapping[str, object]]:
    try:
        raw = read_payload(Path(entry.payload_path))
    except (OSError, PITDataError) as exc:
        raise PITDataError(f"retained LS master payload is missing for {entry.natural_key}") from exc
    if hashlib.sha256(raw).hexdigest() != entry.content_hash:
        raise PITDataError(f"retained LS master payload hash mismatch for {entry.natural_key}")
    try:
        document = json.loads(raw)
    except ValueError as exc:
        raise PITDataError("LS master payload is not valid JSON") from exc
    rows = document.get("rows") if isinstance(document, Mapping) else None
    if not isinstance(rows, list):
        raise PITDataError("LS master payload carries no rows list")
    return [row for row in rows if isinstance(row, Mapping)]


def _series_etf_tickers() -> frozenset[str]:
    """Inverse and cash ETFs that feed the hedge, trend and cash series, whatever their listing class."""
    from src.config import load_runtime_config
    from src.data.cash_series_silver import load_cash_series_config
    from src.data.hedge_series_silver import load_hedge_series_config

    runtime = load_runtime_config()
    return frozenset(
        {
            load_hedge_series_config(runtime.hedge_series).inverse_ticker,
            load_hedge_series_config(runtime.trend_series).inverse_ticker,
            load_cash_series_config(runtime.cash_series).ticker,
        }
    )


def _shcode(row: Mapping[str, object]) -> str:
    return str(row.get("shcode", "")).strip()


def _quote_tickers(rows: Sequence[Mapping[str, object]]) -> tuple[str, ...]:
    """Sorted equity tickers plus the series ETFs that the master lists."""
    listed = {_shcode(row) for row in rows}
    equities = {
        _shcode(row)
        for row in rows
        if str(row.get("gubun", "")).strip() in _EQUITY_GUBUNS
        and str(row.get("etfgubun", "")).strip() == _ORDINARY_ETFGUBUN
        and len(_shcode(row)) == 6
    }
    series = {ticker for ticker in _series_etf_tickers() if ticker in listed}
    return tuple(sorted(equities | series))


def _batches(tickers: Sequence[str], size: int) -> tuple[tuple[str, ...], ...]:
    return tuple(tuple(tickers[start : start + size]) for start in range(0, len(tickers), size))


def _scoped_payload(
    *,
    kind: EvidenceKind,
    source: str,
    session: date,
    query: Mapping[str, str],
    rows: Sequence[Mapping[str, object]],
    retrieved_at: datetime,
) -> ScopedRawPayload:
    natural_key = session.isoformat()
    payload = raw_rows_envelope(source_contract(source), query=query, rows=rows)
    return ScopedRawPayload(
        kind=kind,
        source=source,
        natural_key=natural_key,
        as_of=session,
        fiscal_period=None,
        status=EvidenceStatus.SUCCESS if rows else EvidenceStatus.EMPTY,
        payload=payload,
        retrieved_at=retrieved_at,
        source_label=f"ls:{source}:{natural_key}",
    )


class LsQuoteMasterJob:
    """t8436 full listing with exchange base prices, taken once per session after the evening snapshot time."""

    name = "ls_quote_master"
    source = LS_QUOTE_MASTER_SOURCE
    kind = EvidenceKind.SECURITY_MASTER

    def pending(self, ctx: JobContext) -> Sequence[JobUnit]:
        session = _due_session(ctx)
        if session is None:
            return ()
        key = session.isoformat()
        if _answered(ctx, self.source, key):
            return ()
        return (JobUnit(source=self.source, natural_key=key, payload={"session": key}, max_requests=1),)

    def fetch(self, ctx: JobContext, units: Sequence[JobUnit]) -> Sequence[ScopedRawPayload]:
        retrieved_at = ctx.now()
        out: list[ScopedRawPayload] = []
        for unit in units:
            session = date.fromisoformat(unit.payload["session"])
            rows = [dict(row) for row in ctx.collector.inquire_stock_master()]
            out.append(
                _scoped_payload(
                    kind=self.kind,
                    source=self.source,
                    session=session,
                    query={"gubun": _MASTER_GUBUN, "session": session.isoformat()},
                    rows=rows,
                    retrieved_at=retrieved_at,
                )
            )
        return out

    def health_check(self, ctx: JobContext) -> None:
        ctx.collector.health_check()


class LsDailyQuoteJob:
    """t8407 full-day volume and value for every listed ticker, after the same session's master receipt exists."""

    name = "ls_daily_quote"
    source = LS_DAILY_QUOTE_SOURCE
    kind = EvidenceKind.DAILY_MARKET

    def pending(self, ctx: JobContext) -> Sequence[JobUnit]:
        session = _due_session(ctx)
        if session is None:
            return ()
        key = session.isoformat()
        if _answered(ctx, self.source, key):
            return ()
        master = _master_entry(ctx, key)
        if master is None:
            return ()
        batches = _batches(
            _quote_tickers(_master_rows(master)), int(ctx.provider.ls.quote_batch)
        )
        return (
            JobUnit(
                source=self.source,
                natural_key=key,
                payload={"session": key},
                max_requests=max(1, len(batches)),
            ),
        )

    def fetch(self, ctx: JobContext, units: Sequence[JobUnit]) -> Sequence[ScopedRawPayload]:
        retrieved_at = ctx.now()
        out: list[ScopedRawPayload] = []
        for unit in units:
            session = date.fromisoformat(unit.payload["session"])
            key = session.isoformat()
            master = _master_entry(ctx, key)
            if master is None:
                raise PITDataError(f"LS daily quote for {key} requires a SUCCESS master receipt")
            tickers = _quote_tickers(_master_rows(master))
            batches = _batches(tickers, int(ctx.provider.ls.quote_batch))
            rows: list[dict[str, object]] = []
            for batch in batches:
                rows.extend(dict(row) for row in ctx.collector.inquire_multi_quote(batch))
            if tickers and not rows:
                raise ProviderRetryableError(
                    "LS t8407 returned no rows for a non-empty ticker set",
                    provider=_PROVIDER_LABEL,
                    endpoint="t8407",
                )
            out.append(
                _scoped_payload(
                    kind=self.kind,
                    source=self.source,
                    session=session,
                    query={
                        "session": key,
                        "batches": str(len(batches)),
                        "tickers_sha256": hashlib.sha256("".join(tickers).encode()).hexdigest(),
                    },
                    rows=rows,
                    retrieved_at=retrieved_at,
                )
            )
        return out

    def health_check(self, ctx: JobContext) -> None:
        ctx.collector.health_check()


LS_QUOTE_JOBS: Mapping[str, JobSpec] = {
    LsQuoteMasterJob.name: LsQuoteMasterJob(),
    LsDailyQuoteJob.name: LsDailyQuoteJob(),
}


def resolve_ls_quote_job(name: str) -> JobSpec:
    """Return the LS evening job registered under ``name``; raises PITDataError when unknown."""
    try:
        return LS_QUOTE_JOBS[str(name)]
    except KeyError:
        raise PITDataError(f"unknown LS quote job {name!r}: expected one of {sorted(LS_QUOTE_JOBS)}") from None


def build_ls_quote_job_context(
    *,
    runtime: DataRuntime,
    provider: ProviderPolicy,
    collector: LsClient | None = None,
    now: Callable[[], datetime] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> JobContext:
    """Build the execution context for one LS quote job without issuing any provider request."""
    quota_store = ProviderQuotaStateStore(runtime.workspace.state_root / "quota")
    catalog = ReceiptCatalog(runtime.workspace.bronze_root / "catalog")
    return JobContext(
        runtime=runtime,
        catalog=catalog,
        writer=ScopedBronzeWriter(runtime=runtime, catalog=catalog),
        provider=provider,
        quota_store=quota_store,
        runner=provider.runner("ls"),
        key_env=provider.ls.app_key_env,
        collector=collector,
        now=now or (lambda: datetime.now(UTC)),
        sleep=sleep or _time_module.sleep,
    )
