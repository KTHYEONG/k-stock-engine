"""DB Securities index and series-ETF daily chart job for the broker seal evidence (shadow)."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import date
from typing import Final

from src.core.pit import EvidenceKind, PITDataError
from src.data.broker_seal_eligibility import BrokerSealPolicy, load_broker_seal_policy
from src.data.evidence_sources import DBSEC_SERIES_CHART_SOURCE, raw_rows_envelope, source_contract
from src.data.jobs.dbsec import _parse_hhmm, dbsec_final_sessions
from src.data.jobs.runner import JobContext, JobSpec, JobUnit
from src.data.receipt_catalog import EvidenceStatus
from src.data.scoped_ingestion import ScopedRawPayload

__all__ = ["DBSEC_SERIES_JOBS", "DbsecSeriesChartJob", "resolve_dbsec_series_job"]

_LOG = logging.getLogger(__name__)
_INDEX_MARKET_DIV: Final = "U"
_STOCK_MARKET_DIV: Final = "J"
# CHARTDAY daily volume is AcmlVol (as in DBSEC_DAILY_CHART_SOURCE); "U" (index) rows carry no volume at all
# (measured 2026-12-11: 3001/2203 rows have Date/Prpr/Oprc/Hprc/Lprc only).
_PRICE_FIELDS: Final = ("Date", "Prpr", "Oprc", "Hprc", "Lprc")
_ROW_FIELDS: Final[Mapping[str, tuple[str, ...]]] = {
    _INDEX_MARKET_DIV: _PRICE_FIELDS,
    _STOCK_MARKET_DIV: (*_PRICE_FIELDS, "AcmlVol"),
}


def _seal_policy() -> BrokerSealPolicy:
    from src.config import load_runtime_config

    return load_broker_seal_policy(load_runtime_config().broker_seal)


class DbsecSeriesChartJob:
    """Per pending final session: one CHARTDAY row for every index code and series ETF (all or nothing)."""

    name = "dbsec_series_chart"
    source = DBSEC_SERIES_CHART_SOURCE
    kind = EvidenceKind.DAILY_MARKET

    def __init__(self, policy: BrokerSealPolicy | None = None) -> None:
        self._policy = policy

    def _resolved_policy(self) -> BrokerSealPolicy:
        return self._policy if self._policy is not None else _seal_policy()

    def _codes(self, policy: BrokerSealPolicy) -> tuple[tuple[str, str], ...]:
        indices = tuple((code, _INDEX_MARKET_DIV) for code in policy.index_codes.values())
        etfs = tuple((ticker, _STOCK_MARKET_DIV) for ticker in policy.series_etfs)
        return indices + etfs

    def pending(self, ctx: JobContext) -> Sequence[JobUnit]:
        policy = ctx.provider.dbsec
        sessions = tuple(
            day
            for day in dbsec_final_sessions(
                now=ctx.now(),
                final_time_kst=_parse_hhmm(policy.session_final_time_kst),
                lookback=int(policy.lookback_sessions),
            )
            if day >= ctx.runtime.scope.evidence_start
        )
        if not sessions:
            return ()
        keys = {day.isoformat() for day in sessions}
        answered = ctx.catalog.latest(source=self.source, natural_keys=keys)
        seal = self._resolved_policy()
        width = len(self._codes(seal))
        return tuple(
            JobUnit(source=self.source, natural_key=iso, payload={"session": iso}, max_requests=width)
            for iso in sorted(keys)
            if (entry := answered.get(iso)) is None or entry.status is not EvidenceStatus.SUCCESS
        )

    def fetch(self, ctx: JobContext, units: Sequence[JobUnit]) -> Sequence[ScopedRawPayload]:
        seal = self._resolved_policy()
        retrieved_at = ctx.now()
        out: list[ScopedRawPayload] = []
        for unit in units:
            session = date.fromisoformat(unit.payload["session"])
            stamp = session.strftime("%Y%m%d")
            rows: list[dict[str, object]] = []
            complete = True
            for code, market_div in self._codes(seal):
                matched = [
                    row
                    for row in ctx.collector.fetch_daily_chart(
                        code, session, session, adjusted=False, market_div=market_div
                    )
                    if isinstance(row, Mapping) and str(row.get("Date", "")) == stamp
                ]
                fields = _ROW_FIELDS[market_div]
                missing = [field for field in fields if field not in matched[0]] if len(matched) == 1 else []
                if len(matched) != 1 or missing:
                    _LOG.warning(
                        "[DATA] job=%s status=incomplete session=%s code=%s market_div=%s matched_rows=%d missing=%s",
                        self.name, unit.natural_key, code, market_div, len(matched), ",".join(missing) or "-",
                    )
                    complete = False
                    break
                rows.append({"code": code, "market_div": market_div, **{field: matched[0][field] for field in fields}})
            if not complete:
                continue
            contract = source_contract(self.source)
            out.append(
                ScopedRawPayload(
                    kind=self.kind,
                    source=self.source,
                    natural_key=unit.natural_key,
                    as_of=session,
                    fiscal_period=None,
                    status=EvidenceStatus.SUCCESS,
                    payload=raw_rows_envelope(contract, query={"session": session.isoformat()}, rows=rows),
                    retrieved_at=retrieved_at,
                    source_label=f"dbsec:{self.source}:{unit.natural_key}",
                )
            )
        return out

    def health_check(self, ctx: JobContext) -> None:
        ctx.collector.health_check()


DBSEC_SERIES_JOBS: Mapping[str, JobSpec] = {DbsecSeriesChartJob.name: DbsecSeriesChartJob()}


def resolve_dbsec_series_job(name: str) -> JobSpec:
    """Return the DB series job registered under ``name``; raises PITDataError when unknown."""
    try:
        return DBSEC_SERIES_JOBS[str(name)]
    except KeyError:
        raise PITDataError(f"unknown DB series job {name!r}: expected one of {sorted(DBSEC_SERIES_JOBS)}") from None
