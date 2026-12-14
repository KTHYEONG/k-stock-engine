"""Flow calendar excludes exchange-closed sessions, and the realized-calendar guard follows it."""

from __future__ import annotations

import hashlib
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from src.core.pit import PITDataError
from src.data.evidence_sources import KRX_DAILY_MARKET_SOURCE
from src.data.flow_calendar import flow_session_calendar
from src.data.investor_flow_silver import flow_availability_frame
from src.data.receipt_catalog import EvidenceStatus, ReceiptCatalog, ReceiptIndexEntry
from tests.fixtures import seed_receipts

CLOSED = date(2026, 7, 17)
BEFORE = date(2026, 7, 16)
AFTER = date(2026, 7, 20)


def _receipt(tmp_path: Path, day: date, status: EvidenceStatus) -> ReceiptIndexEntry:
    payload = tmp_path / f"{day.isoformat()}.json"
    raw = b"{}"
    payload.write_bytes(raw)
    return ReceiptIndexEntry(
        source=KRX_DAILY_MARKET_SOURCE,
        natural_key=day.isoformat(),
        as_of=day,
        fiscal_period=None,
        status=status,
        content_hash=hashlib.sha256(raw).hexdigest(),
        retrieved_at=datetime(2026, 7, 18, tzinfo=UTC),
        payload_path=payload,
    )


def test_exchange_closed_session_excluded(tmp_path: Path) -> None:
    catalog = ReceiptCatalog(tmp_path / "catalog")
    seed_receipts(catalog, [
        _receipt(tmp_path, BEFORE, EvidenceStatus.SUCCESS),
        _receipt(tmp_path, CLOSED, EvidenceStatus.EMPTY),
        _receipt(tmp_path, AFTER, EvidenceStatus.SUCCESS),
    ])
    calendar = flow_session_calendar(catalog, through=date(2026, 12, 14))

    assert CLOSED not in calendar
    assert BEFORE in calendar
    assert AFTER in calendar
    frame = flow_availability_frame(calendar, lag=1)
    mapping = dict(zip(frame["session"].to_list(), frame["available_session"].to_list(), strict=True))
    assert mapping[BEFORE] == AFTER


def test_guard_passes_for_realized_sessions_without_closed_day(tmp_path: Path) -> None:
    from src.data.investor_flow_kis_supplement import _assert_realized_matches_flow_calendar

    catalog = ReceiptCatalog(tmp_path / "catalog")
    seed_receipts(catalog, [
        _receipt(tmp_path, CLOSED, EvidenceStatus.EMPTY),
        _receipt(tmp_path, AFTER, EvidenceStatus.SUCCESS),
    ])
    realized = (date(2026, 7, 15), BEFORE, AFTER)
    _assert_realized_matches_flow_calendar(realized, catalog)
    with pytest.raises(PITDataError, match="2026-07-17"):
        _assert_realized_matches_flow_calendar((date(2026, 7, 15), BEFORE, CLOSED, AFTER), catalog)


def test_trailing_empty_session_is_not_treated_as_closed(tmp_path: Path) -> None:
    catalog = ReceiptCatalog(tmp_path / "catalog")
    seed_receipts(catalog, [
        _receipt(tmp_path, BEFORE, EvidenceStatus.SUCCESS),
        _receipt(tmp_path, CLOSED, EvidenceStatus.EMPTY),
    ])
    calendar = flow_session_calendar(catalog, through=date(2026, 12, 14))

    assert CLOSED in calendar
