"""Session calendar that bounds investor-flow identity, shared by preview, build and guards."""

from __future__ import annotations

from datetime import date

from src.core.krx_calendar import xkrx_calendar_through
from src.core.time import KRX_TZ
from src.data.evidence_sources import KRX_DAILY_MARKET_SOURCE
from src.data.receipt_catalog import EvidenceStatus, ReceiptCatalog

__all__ = ["flow_session_calendar"]


def flow_session_calendar(catalog: ReceiptCatalog, *, through: date) -> tuple[date, ...]:
    """XKRX sessions through ``through`` minus exchange-closed sessions.

    A session counts as exchange-closed only when its latest daily-market receipt is EMPTY and a later session has a
    SUCCESS receipt: KRX can answer EMPTY for a not-yet-published newest session in the morning window, and dropping that
    session would reject its flow rows. Reads catalog index columns only, so previews can call it without payloads.
    """
    sessions = tuple(
        session.astimezone(KRX_TZ).date() for session in xkrx_calendar_through(through).sessions
    )
    latest = catalog.latest(source=KRX_DAILY_MARKET_SOURCE, natural_keys={day.isoformat() for day in sessions})
    traded = [day for day in sessions if (entry := latest.get(day.isoformat())) is not None
              and entry.status == EvidenceStatus.SUCCESS]
    last_traded = max(traded) if traded else None
    return tuple(
        day
        for day in sessions
        if (entry := latest.get(day.isoformat())) is None
        or entry.status != EvidenceStatus.EMPTY
        or last_traded is None
        or day > last_traded
    )
