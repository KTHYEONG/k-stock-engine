"""Session listing from the evening KIS stock-master captures and the LS quote master, both read from Bronze."""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import logging
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any, Final

from src.core.digest import dataset_digest
from src.core.pit import PITDataError
from src.core.time import KRX_TZ
from src.data.evidence_sources import KIS_STOCK_MASTER_SOURCE, LS_QUOTE_MASTER_SOURCE
from src.data.payload_store import read_payload
from src.data.receipt_catalog import EvidenceStatus, ReceiptCatalog, ReceiptIndexEntry

__all__ = [
    "MAX_LISTING_GAPS",
    "KisListingRow",
    "listing_digest",
    "parse_kis_master_payload",
    "session_kis_listing",
    "session_kis_rows",
    "session_listing_digest",
    "session_ls_listing",
]

_LOG = logging.getLogger(__name__)
MAX_LISTING_GAPS: Final = 5
_HEAD_LEN: Final = 21
_CODE_END: Final = 9
_EVENING_START: Final = time(16, 0)
_MARKET_ORDER: Final = ("kospi", "kosdaq")
_LS_EQUITY_GUBUNS: Final = frozenset({"1", "2"})
_LS_ORDINARY_ETFGUBUN: Final = "0"
_LS_BU12_EQUITY: Final = frozenset({"01", "03", "04", "06", "10", "12", "14"})

_REST_A: Final = (9, 5, 5, 1, 1, 1, 2, 1, 1, 1, 2, 2, 2, 3, 1, 3, 12, 12, 8, 15, 21, 2, 7)
_REST_B: Final = (9, 9, 9, 5, 9, 8, 9, 3, 1, 1, 1)
_KOSPI_WIDTHS: Final = (2, 1, 4, 4, 4) + (1,) * 26 + _REST_A + (1,) * 5 + _REST_B
_KOSDAQ_WIDTHS: Final = (2, 1, 4, 4, 4) + (1,) * 21 + _REST_A + (1,) * 4 + _REST_B
_FIELD_ADMIN: Final = 5
_FIELD_LISTED_ON: Final = 18
_FIELD_LISTED_SHARES: Final = 19


@dataclass(frozen=True, slots=True)
class _Layout:
    widths: tuple[int, ...]
    offset: int


_LAYOUTS: Final = {
    "KOSPI": _Layout(widths=_KOSPI_WIDTHS, offset=31),
    "KOSDAQ": _Layout(widths=_KOSDAQ_WIDTHS, offset=26),
}


@dataclass(frozen=True, slots=True)
class KisListingRow:
    ticker: str
    isin: str
    name: str
    market: str
    group: str
    administrative: bool
    listed_on: date | None
    listed_shares_thousands: int | None


def listing_digest(kis_digest: str, ls_hash: str) -> str:
    """Identity of one session listing: the KIS capture pair and the LS master content."""
    return dataset_digest([kis_digest, ls_hash])


def _text(field: bytes, *, what: str) -> str:
    try:
        return field.decode("cp949").strip()
    except UnicodeDecodeError as exc:
        raise PITDataError(f"KIS master {what} is not cp949") from exc


def _split(tail: bytes, widths: tuple[int, ...]) -> list[bytes]:
    fields: list[bytes] = []
    cursor = 0
    for width in widths:
        fields.append(tail[cursor : cursor + width])
        cursor += width
    return fields


def _listed_on(text: str) -> date | None:
    if text in ("", "0" * 8):
        return None
    try:
        return datetime.strptime(text, "%Y%m%d").date()
    except ValueError as exc:
        raise PITDataError(f"KIS master listing date is malformed: {text!r}") from exc


def _listed_shares(text: str) -> int | None:
    if not text:
        return None
    try:
        shares = int(text)
    except ValueError as exc:
        raise PITDataError(f"KIS master listed shares are malformed: {text!r}") from exc
    if shares < 0:
        raise PITDataError(f"KIS master listed shares are negative: {text!r}")
    return shares or None


def _parse_member(member: bytes, *, market: str) -> dict[str, KisListingRow]:
    layout = _LAYOUTS[market]
    tail_len = sum(layout.widths)
    rows: dict[str, KisListingRow] = {}
    for raw_line in member.split(b"\n"):
        line = raw_line.strip(b"\r\n")
        if not line:
            continue
        if len(line) <= _HEAD_LEN + tail_len:
            raise PITDataError(f"KIS master {market} row is shorter than its fixed layout")
        head = line[:_HEAD_LEN]
        name = _text(line[_HEAD_LEN:-tail_len], what="name")
        fields = _split(line[-tail_len:], layout.widths)
        ticker = _text(head[:_CODE_END], what="short code")
        if not ticker or not name:
            raise PITDataError(f"KIS master {market} row lacks a short code or name")
        if ticker in rows:
            raise PITDataError(f"KIS master {market} repeats ticker {ticker}")
        admin = _text(fields[layout.offset + _FIELD_ADMIN], what="administrative flag")
        if admin not in ("Y", "N"):
            raise PITDataError(f"KIS master administrative flag is not Y/N for {ticker}")
        rows[ticker] = KisListingRow(
            ticker=ticker,
            isin=_text(head[_CODE_END:_HEAD_LEN], what="ISIN"),
            name=name,
            market=market,
            group=_text(fields[0], what="group code"),
            administrative=admin == "Y",
            listed_on=_listed_on(_text(fields[layout.offset + _FIELD_LISTED_ON], what="listing date")),
            listed_shares_thousands=_listed_shares(
                _text(fields[layout.offset + _FIELD_LISTED_SHARES], what="listed shares")
            ),
        )
    if not rows:
        raise PITDataError(f"KIS master {market} has no rows")
    return rows


def parse_kis_master_payload(raw: bytes) -> dict[str, KisListingRow]:
    """Rows of one KIS master capture envelope; the zip digest and every row must verify or the whole capture fails."""
    try:
        document = json.loads(raw)
    except ValueError as exc:
        raise PITDataError("KIS master envelope is not valid JSON") from exc
    if not isinstance(document, Mapping):
        raise PITDataError("KIS master envelope root must be an object")
    market = str(document.get("market", "")).upper()
    if market not in _LAYOUTS:
        raise PITDataError(f"unknown KIS master market: {market!r}")
    try:
        zip_bytes = base64.b64decode(str(document["zip_b64"]), validate=True)
    except (KeyError, binascii.Error, ValueError) as exc:
        raise PITDataError("KIS master envelope zip is malformed") from exc
    if hashlib.sha256(zip_bytes).hexdigest() != document.get("zip_sha256"):
        raise PITDataError(f"KIS master zip hash mismatch for {market}")
    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
            members = archive.namelist()
            if len(members) != 1:
                raise PITDataError(f"KIS master zip must hold one member for {market}")
            member = archive.read(members[0])
    except zipfile.BadZipFile as exc:
        raise PITDataError(f"KIS master zip is unreadable for {market}") from exc
    return _parse_member(member, market=market)


def _as_kst(moment: datetime) -> datetime:
    aware = moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)
    return aware.astimezone(KRX_TZ)


def _verified_payload(entry: ReceiptIndexEntry, *, label: str) -> bytes:
    try:
        raw = read_payload(Path(entry.payload_path))
    except (OSError, PITDataError) as exc:
        raise PITDataError(f"{label} payload is unreadable for {entry.natural_key}") from exc
    if hashlib.sha256(raw).hexdigest() != entry.content_hash:
        raise PITDataError(f"{label} payload hash mismatch for {entry.natural_key}")
    return raw


def _evening_capture(entry: ReceiptIndexEntry, session: date) -> bool:
    if entry.status is not EvidenceStatus.SUCCESS or entry.as_of != session:
        return False
    retrieved = _as_kst(entry.retrieved_at)
    return retrieved.date() == session and retrieved.time() >= _EVENING_START


def session_kis_listing(
    catalog: ReceiptCatalog, session: date
) -> tuple[dict[str, KisListingRow], str] | None:
    """Rows of the latest evening KIS capture per market of ``session``, with their digest; None unless both exist."""
    newest: dict[str, ReceiptIndexEntry] = {}
    for entry in catalog.entries(source=KIS_STOCK_MASTER_SOURCE):
        if not _evening_capture(entry, session):
            continue
        market = entry.natural_key.partition(":")[0]
        if market not in _MARKET_ORDER:
            continue
        held = newest.get(market)
        if held is None or _as_kst(entry.retrieved_at) > _as_kst(held.retrieved_at):
            newest[market] = entry
    if set(newest) != set(_MARKET_ORDER):
        return None
    listing: dict[str, KisListingRow] = {}
    for market in _MARKET_ORDER:
        entry = newest[market]
        for ticker, row in parse_kis_master_payload(_verified_payload(entry, label="KIS master")).items():
            if ticker in listing:
                raise PITDataError(f"KIS masters repeat ticker {ticker} for {session.isoformat()}")
            listing[ticker] = row
    digest = dataset_digest([newest[market].content_hash for market in _MARKET_ORDER])
    return listing, digest


def session_ls_listing(
    catalog: ReceiptCatalog, session: date
) -> tuple[dict[str, Mapping[str, Any]], str] | None:
    """Ordinary-equity rows of the LS master of ``session`` keyed by short code, with the master content hash."""
    iso = session.isoformat()
    entry = catalog.latest(source=LS_QUOTE_MASTER_SOURCE, natural_keys={iso}).get(iso)
    if entry is None or entry.status is not EvidenceStatus.SUCCESS:
        return None
    try:
        document = json.loads(_verified_payload(entry, label="LS master"))
    except ValueError as exc:
        raise PITDataError(f"LS master payload is not valid JSON for {iso}") from exc
    rows = document.get("rows") if isinstance(document, Mapping) else None
    if not isinstance(rows, list):
        raise PITDataError(f"LS master payload carries no rows list for {iso}")
    listing: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise PITDataError(f"LS master row is not an object for {iso}")
        if str(row.get("gubun", "")).strip() not in _LS_EQUITY_GUBUNS:
            continue
        if str(row.get("etfgubun", "")).strip() != _LS_ORDINARY_ETFGUBUN:
            continue
        if str(row.get("bu12gubun", "")).strip() not in _LS_BU12_EQUITY:
            continue
        ticker = str(row.get("shcode", "")).strip()
        if not ticker:
            raise PITDataError(f"LS master equity row lacks a short code for {iso}")
        if ticker in listing:
            raise PITDataError(f"LS master repeats ticker {ticker} for {iso}")
        listing[ticker] = row
    if not listing:
        raise PITDataError(f"LS master has no ordinary equity rows for {iso}")
    return listing, entry.content_hash


def _warn_unusable(session: date, exc: PITDataError) -> None:
    _LOG.warning("[DATA] stage=broker_listing status=UNUSABLE session=%s reason=%s", session.isoformat(), exc)


def session_kis_rows(catalog: ReceiptCatalog, session: date) -> tuple[dict[str, KisListingRow], str] | None:
    """``session_kis_listing``, but an unusable capture is logged and read as absent so callers can carry values."""
    try:
        return session_kis_listing(catalog, session)
    except PITDataError as exc:
        _warn_unusable(session, exc)
        return None


def session_listing_digest(catalog: ReceiptCatalog, session: date, *, min_tickers: int = 0) -> str:
    """Listing identity of ``session``; empty when a listing is absent, unusable or implausibly short.

    An empty digest makes the grant carry the previous universe instead of blocking the seal.
    """
    kis = session_kis_rows(catalog, session)
    if kis is None:
        return ""
    try:
        ls = session_ls_listing(catalog, session)
        if ls is None:
            return ""
        gaps = len(set(ls[0]) - set(kis[0]))
        if gaps > MAX_LISTING_GAPS:
            raise PITDataError(f"KIS master lacks {gaps} listed tickers")
        if len(ls[0]) < min_tickers:
            raise PITDataError(f"LS master lists {len(ls[0])} tickers, below {min_tickers}")
    except PITDataError as exc:
        _warn_unusable(session, exc)
        return ""
    return listing_digest(kis[1], ls[1])
