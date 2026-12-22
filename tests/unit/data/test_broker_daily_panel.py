from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from src.core.pit import PITDataError
from src.core.time import KRX_TZ
from src.data import broker_daily_panel as panel
from src.data import dbsec_reconcile, kis_listing
from src.data.kis_listing import KisListingRow
from src.data.daily_market_silver import _SCHEMA, PriceState, _classify
from src.data.evidence_sources import (
    KIS_STOCK_MASTER_SOURCE,
    DBSEC_CLOSING_BAR_SOURCE,
    DBSEC_DAILY_CHART_SOURCE,
    LS_CLOSE_QUOTE_SOURCE,
    LS_DAILY_QUOTE_SOURCE,
    LS_QUOTE_MASTER_SOURCE,
)
from src.data.receipt_catalog import EvidenceStatus, ReceiptIndexEntry
from tests.fixtures.kis_listing_fixtures import kis_envelope, kis_line, kis_member

SESSION = date(2026, 12, 10)
PREVIOUS = date(2026, 12, 9)
ISO = SESSION.isoformat()


class FakeCatalog:
    def __init__(self) -> None:
        self.table: dict[str, dict[str, ReceiptIndexEntry]] = {}
        self.payloads: dict[str, bytes] = {}

    def put(self, source: str, key: str, rows: list[dict[str, Any]] | None, *, status: EvidenceStatus | None = None) -> None:
        raw = json.dumps({"rows": rows or []}, sort_keys=True).encode("utf-8")
        path = f"/fake/{source}/{key}.json"
        self.payloads[path] = raw
        state = status or (EvidenceStatus.SUCCESS if rows else EvidenceStatus.EMPTY)
        entry = ReceiptIndexEntry(
            source=source,
            natural_key=key,
            as_of=SESSION,
            fiscal_period=None,
            status=state,
            content_hash=hashlib.sha256(raw).hexdigest(),
            retrieved_at=datetime(2026, 12, 10, 21, 0, tzinfo=KRX_TZ),
            payload_path=Path(path),
        )
        self.table.setdefault(source, {})[key] = entry

    def put_raw(self, source: str, key: str, raw: bytes, *, retrieved: datetime) -> None:
        path = f"/fake/{source}/{key}.json"
        self.payloads[path] = raw
        self.table.setdefault(source, {})[key] = ReceiptIndexEntry(
            source=source,
            natural_key=key,
            as_of=retrieved.date(),
            fiscal_period=None,
            status=EvidenceStatus.SUCCESS,
            content_hash=hashlib.sha256(raw).hexdigest(),
            retrieved_at=retrieved,
            payload_path=Path(path),
        )

    def latest(self, *, source: str, natural_keys: Any) -> dict[str, ReceiptIndexEntry]:
        table = self.table.get(source, {})
        return {key: table[key] for key in natural_keys if key in table}

    def entries(self, *, source: str) -> list[ReceiptIndexEntry]:
        return list(self.table.get(source, {}).values())


@pytest.fixture
def payloads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeCatalog:
    catalog = FakeCatalog()

    def _read(path: Path) -> bytes:
        return catalog.payloads[str(path)]

    monkeypatch.setattr(panel, "read_payload", _read)
    monkeypatch.setattr(dbsec_reconcile, "read_payload", _read)
    monkeypatch.setattr(kis_listing, "read_payload", _read)
    return catalog


def _put_kis(catalog: FakeCatalog, *, kospi: tuple[str, str] | None = None, kosdaq: tuple[str, str] | None = None) -> None:
    """Evening KIS captures of ``SESSION``; each argument is (ticker, listed thousands) for that market."""
    retrieved = datetime(2026, 12, 10, 18, 35, tzinfo=KRX_TZ)
    for market, pair in (("kospi", kospi), ("kosdaq", kosdaq)):
        if pair is None:
            continue
        ticker, thousands = pair
        line = kis_line(market, ticker=ticker, isin=f"KR7{ticker}003", name="테스트", thousands=thousands)
        raw = kis_envelope(market, kis_member([line]))
        catalog.put_raw(KIS_STOCK_MASTER_SOURCE, f"{market}:{retrieved:%Y-%m-%dT%H%M}", raw, retrieved=retrieved)


def _populate(catalog: FakeCatalog, *, base: int = 1000, value_tickers: tuple[str, ...] = ("000001", "000002")) -> None:
    catalog.put(
        LS_QUOTE_MASTER_SOURCE,
        ISO,
        [
            {"shcode": "000001", "gubun": "1", "recprice": str(base)},
            {"shcode": "000002", "gubun": "2", "recprice": "2000"},
        ],
    )
    daily_rows = [
        {"shcode": ticker, "volume": 500, "value": 2 if ticker == "000001" else 3} for ticker in value_tickers
    ]
    catalog.put(LS_DAILY_QUOTE_SOURCE, ISO, daily_rows)
    catalog.put(
        LS_CLOSE_QUOTE_SOURCE,
        ISO,
        [
            {"shcode": "000001", "price": "1050", "high": "1100", "low": "990"},
            {"shcode": "000002", "price": "1900", "high": "1950", "low": "1800"},
        ],
    )
    for ticker, close, volume, opened, high, low in (
        ("000001", "1050", "500", "1010", "1100", "990"),
        ("000002", "1900", "700", "1910", "1950", "1800"),
    ):
        key = f"{ISO}:{ticker}"
        catalog.put(
            DBSEC_DAILY_CHART_SOURCE,
            key,
            [{"Date": "20261210", "Oprc": opened, "Hprc": high, "Lprc": low, "Prpr": close, "AcmlVol": volume}],
        )
        catalog.put(
            DBSEC_CLOSING_BAR_SOURCE,
            key,
            [{"Date": "20261210", "Hour": "153000", "Oprc": "1", "Hprc": "1", "Lprc": "1", "Prpr": close, "CntgVol": "10"}],
        )


def _silver_root(tmp_path: Path, *, listed: dict[str, int]) -> Path:
    root = tmp_path / "silver"
    part = root / "ds_daily" / f"session={PREVIOUS.isoformat()}" / "part.parquet"
    part.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {"ticker": list(listed), "listed_shares": list(listed.values())},
        schema={"ticker": pl.String, "listed_shares": pl.Int64},
    ).write_parquet(part)
    return root


def _build(catalog: FakeCatalog, silver: Path, tickers: tuple[str, ...] = ("000001", "000002")) -> pl.DataFrame | None:
    return panel.build_broker_session_frame(
        catalog=catalog,  # type: ignore[arg-type]
        silver_root=silver,
        daily_market_id="ds_daily",
        session=SESSION,
        tickers=tickers,
    )


def test_full_evidence_builds_schema_plus_source(payloads: FakeCatalog, tmp_path: Path) -> None:
    _populate(payloads)
    silver = _silver_root(tmp_path, listed={"000001": 1000, "000002": 300})

    frame = _build(payloads, silver)

    assert frame is not None
    assert frame.columns == [*_SCHEMA, "source"]
    first = frame.filter(pl.col("ticker") == "000001").row(0, named=True)
    assert first["base_price"] == 1000
    assert first["close"] == 1050
    assert first["change"] == 50
    assert first["fluc_rate"] == 5.0
    assert first["volume"] == 500
    assert first["trading_value"] == 2 * 1_000_000
    assert first["market_cap"] == 1050 * 1000
    assert first["market"] == "KOSPI"
    assert first["source"] == "broker"
    assert first["price_state"] == PriceState.TRADABLE.value
    assert first["available_at"] == datetime.combine(SESSION, time(18, 0), tzinfo=KRX_TZ)


def test_missing_receipt_returns_none(payloads: FakeCatalog, tmp_path: Path) -> None:
    _populate(payloads)
    payloads.table.pop(LS_DAILY_QUOTE_SOURCE)
    silver = _silver_root(tmp_path, listed={"000001": 1000})

    assert _build(payloads, silver) is None


def test_requires_close_snapshot_receipt(payloads: FakeCatalog, tmp_path: Path) -> None:
    _populate(payloads)
    payloads.table.pop(LS_CLOSE_QUOTE_SOURCE)

    assert _build(payloads, _silver_root(tmp_path, listed={"000001": 1000})) is None


def _set_close_row(payloads: FakeCatalog, shcode: str, **fields: str) -> None:
    _mutate_row(payloads, LS_CLOSE_QUOTE_SOURCE, ISO, lambda row: row.update(fields) if row["shcode"] == shcode else None)


def _set_closing_bar_empty(payloads: FakeCatalog, ticker: str) -> None:
    payloads.put(DBSEC_CLOSING_BAR_SOURCE, f"{ISO}:{ticker}", [])


def test_panel_close_from_snapshot_without_closing_bar(payloads: FakeCatalog, tmp_path: Path) -> None:
    _populate(payloads)
    _set_close_row(payloads, "000001", price="1055", high="1100", low="990")
    _set_closing_bar_empty(payloads, "000001")

    frame = _build(payloads, _silver_root(tmp_path, listed={"000001": 1000, "000002": 300}))

    assert frame is not None
    row = frame.filter(pl.col("ticker") == "000001").row(0, named=True)
    assert (row["close"], row["high"], row["low"]) == (1055, 1100, 990)
    assert row["price_state"] == PriceState.TRADABLE.value
    assert row["invalid_reason"] is None


def test_panel_close_conflict_with_closing_bar(payloads: FakeCatalog, tmp_path: Path) -> None:
    _populate(payloads)
    _set_close_row(payloads, "000001", price="1055")

    frame = _build(payloads, _silver_root(tmp_path, listed={"000001": 1000, "000002": 300}))

    assert frame is not None
    row = frame.filter(pl.col("ticker") == "000001").row(0, named=True)
    assert row["price_state"] == PriceState.INVALID.value
    assert row["invalid_reason"] == "close_conflict"


def test_panel_range_conflict_when_snapshot_exceeds_day_range(payloads: FakeCatalog, tmp_path: Path) -> None:
    _populate(payloads)
    _set_close_row(payloads, "000001", high="1101")

    frame = _build(payloads, _silver_root(tmp_path, listed={"000001": 1000, "000002": 300}))

    assert frame is not None
    row = frame.filter(pl.col("ticker") == "000001").row(0, named=True)
    assert row["invalid_reason"] == "range_conflict"


def test_panel_zero_volume_matches_krx_convention(payloads: FakeCatalog, tmp_path: Path) -> None:
    _populate(payloads)
    _set_closing_bar_empty(payloads, "000001")
    _mutate_row(payloads, DBSEC_DAILY_CHART_SOURCE, f"{ISO}:000001", lambda row: row.update(AcmlVol="0"))
    _set_close_row(payloads, "000001", price="1000", high="1000", low="1000")

    frame = _build(payloads, _silver_root(tmp_path, listed={"000001": 1000, "000002": 300}))

    assert frame is not None
    row = frame.filter(pl.col("ticker") == "000001").row(0, named=True)
    assert (row["close"], row["open"], row["high"], row["low"]) == (1000, 0, 0, 0)
    assert row["change"] == 0
    assert row["price_state"] == PriceState.ZERO_VOLUME.value
    assert row["invalid_reason"] is None


def test_panel_zero_volume_price_conflict(payloads: FakeCatalog, tmp_path: Path) -> None:
    _populate(payloads)
    _mutate_row(payloads, DBSEC_DAILY_CHART_SOURCE, f"{ISO}:000001", lambda row: row.update(AcmlVol="0"))
    _set_close_row(payloads, "000001", price="1001")

    frame = _build(payloads, _silver_root(tmp_path, listed={"000001": 1000, "000002": 300}))

    assert frame is not None
    row = frame.filter(pl.col("ticker") == "000001").row(0, named=True)
    assert row["price_state"] == PriceState.INVALID.value
    assert row["invalid_reason"] == "zero_volume_price_conflict"


def test_ticker_without_value_is_invalid_not_dropped(payloads: FakeCatalog, tmp_path: Path) -> None:
    _populate(payloads, value_tickers=("000001",))
    silver = _silver_root(tmp_path, listed={"000001": 1000, "000002": 300})

    frame = _build(payloads, silver)

    assert frame is not None
    assert frame.height == 2
    missing = frame.filter(pl.col("ticker") == "000002").row(0, named=True)
    assert missing["price_state"] == "invalid"
    assert missing["invalid_reason"] == "missing_value"
    assert missing["trading_value"] is None


def test_missing_listed_shares_is_invalid(payloads: FakeCatalog, tmp_path: Path) -> None:
    _populate(payloads)
    silver = _silver_root(tmp_path, listed={"000001": 1000})

    frame = _build(payloads, silver)

    assert frame is not None
    row = frame.filter(pl.col("ticker") == "000002").row(0, named=True)
    assert row["invalid_reason"] == "missing_listed_shares"
    assert row["market_cap"] is None


def test_classify_is_reused(payloads: FakeCatalog, tmp_path: Path) -> None:
    _populate(payloads, base=0)
    silver = _silver_root(tmp_path, listed={"000001": 1000, "000002": 300})

    frame = _build(payloads, silver)

    assert frame is not None
    row = frame.filter(pl.col("ticker") == "000001").row(0, named=True)
    state, reason = _classify(
        open_price=1010,
        high_price=1100,
        low_price=990,
        close=1050,
        change=1050,
        base_price=0,
        volume=500,
        fluc_rate=0.0,
        tolerance=0.01,
    )
    assert row["price_state"] == state.value
    assert row["invalid_reason"] == reason
    assert row["fluc_rate"] is None


def test_write_is_atomic_and_overwrites(tmp_path: Path) -> None:
    first = pl.DataFrame({"ticker": ["000001"], "close": [1]})
    second = pl.DataFrame({"ticker": ["000001", "000002"], "close": [1, 2]})

    target = panel.write_broker_panel(first, state_root=tmp_path, session=SESSION)
    replaced = panel.write_broker_panel(second, state_root=tmp_path, session=SESSION)

    assert target == replaced
    assert target == tmp_path / panel.BROKER_PANEL_DIR / f"session={ISO}" / "part.parquet"
    assert pl.read_parquet(target).height == 2
    assert sorted(p.name for p in target.parent.iterdir()) == ["part.parquet"]


def _compare_row(ticker: str, **overrides: object) -> dict[str, Any]:
    row: dict[str, Any] = {
        "ticker": ticker,
        "price_state": "tradable",
        "base_price": 1000,
        "close": 1050,
        "open": 1010,
        "high": 1100,
        "low": 990,
        "volume": 500,
        "trading_value": 2_000_000,
        "market_cap": 1_050_000,
        "listed_shares": 1000,
    }
    row.update(overrides)
    return row


def test_compare_rates_exact(tmp_path: Path) -> None:
    krx = pl.DataFrame(
        [
            _compare_row("A"),
            _compare_row("B"),
            _compare_row("C"),
            _compare_row("D"),
        ]
    )
    broker = pl.DataFrame(
        [
            _compare_row("A"),
            _compare_row("B", close=1051, trading_value=2_200_000),
            _compare_row("C", base_price=999),
            _compare_row("E"),
        ]
    )

    report = panel.compare_broker_session(broker=broker, krx=krx, session=SESSION)

    assert report["n_krx"] == 4
    assert report["n_broker"] == 4
    assert report["krx_only"] == 1
    assert report["broker_only"] == 1
    assert report["n_compared"] == 3
    assert report["base_eq_rate"] == pytest.approx(2 / 3)
    assert report["close_eq_rate"] == pytest.approx(2 / 3)
    assert report["open_eq_rate"] == 1.0
    assert report["volume_eq_rate"] == 1.0
    assert report["value_rel_p50"] == 0.0
    assert report["value_rel_p99"] == 0.0
    assert report["mcap_rel_p99"] == 0.0
    assert report["samples"]["close"] == ["B"]  # type: ignore[index]
    assert report["samples"]["base_price"] == ["C"]  # type: ignore[index]
    assert report["samples"]["open"] == []  # type: ignore[index]


def test_compare_value_slack_is_one_reporting_unit() -> None:
    krx = pl.DataFrame([_compare_row("A", trading_value=317_413_000), _compare_row("B", trading_value=10_000_000)])
    broker = pl.DataFrame(
        [_compare_row("A", trading_value=317_000_000), _compare_row("B", trading_value=12_000_000)]
    )

    report = panel.compare_broker_session(broker=broker, krx=krx, session=SESSION)

    assert report["value_rel_p50"] == pytest.approx(0.0)
    assert report["value_rel_p99"] == pytest.approx(0.1)


def test_compare_written_once(tmp_path: Path) -> None:
    report = {"session": ISO, "missed": False, "n_compared": 1}

    first = panel.write_broker_compare(report, state_root=tmp_path, session=SESSION)
    assert first is not None
    before = first.read_text(encoding="utf-8")
    second = panel.write_broker_compare({**report, "n_compared": 9}, state_root=tmp_path, session=SESSION)

    assert second is None
    assert first.read_text(encoding="utf-8") == before
    assert json.loads(before)["n_compared"] == 1


def test_reconciliation_written_once(tmp_path: Path) -> None:
    report = {"session": ISO, "new_listing_excluded": 0}

    first = panel.write_broker_reconciled(report, state_root=tmp_path, session=SESSION)
    assert first == tmp_path / panel.BROKER_RECONCILED_DIR / f"{ISO}.json"
    assert panel.write_broker_reconciled({**report, "new_listing_excluded": 3}, state_root=tmp_path, session=SESSION) is None
    assert json.loads(first.read_text(encoding="utf-8"))["new_listing_excluded"] == 0


def _mutate_row(payloads: FakeCatalog, source: str, key: str, mutate: Any) -> None:
    entry = payloads.table[source][key]
    document = json.loads(payloads.payloads[str(entry.payload_path)])
    mutate(document["rows"][0])
    raw = json.dumps(document, sort_keys=True).encode("utf-8")
    payloads.payloads[str(entry.payload_path)] = raw
    payloads.table[source][key] = replace(entry, content_hash=hashlib.sha256(raw).hexdigest())


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, None), (True, None), (7, 7), (7.0, 7), (7.5, None), (" 1,000 ", 1000), ("  ", None), ("x", None), ([], None)],
)
def test_optional_int_accepts_only_plain_integers(value: object, expected: int | None) -> None:
    assert panel._optional_int(value) == expected


@pytest.mark.parametrize("raw", [b"{", b'{"rows": 1}', b'{"rows": [1]}'])
def test_malformed_broker_envelope_fails_closed(payloads: FakeCatalog, tmp_path: Path, raw: bytes) -> None:
    _populate(payloads)
    entry = payloads.table[LS_QUOTE_MASTER_SOURCE][ISO]
    payloads.payloads[str(entry.payload_path)] = raw
    payloads.table[LS_QUOTE_MASTER_SOURCE][ISO] = replace(entry, content_hash=hashlib.sha256(raw).hexdigest())

    with pytest.raises(PITDataError):
        _build(payloads, _silver_root(tmp_path, listed={"000001": 1000}))


def test_envelope_hash_mismatch_fails_closed(payloads: FakeCatalog, tmp_path: Path) -> None:
    _populate(payloads)
    entry = payloads.table[LS_DAILY_QUOTE_SOURCE][ISO]
    payloads.table[LS_DAILY_QUOTE_SOURCE][ISO] = replace(entry, content_hash="0" * 64)

    with pytest.raises(PITDataError):
        _build(payloads, _silver_root(tmp_path, listed={"000001": 1000}))


def test_incomplete_evidence_returns_none(payloads: FakeCatalog, tmp_path: Path) -> None:
    _populate(payloads)
    payloads.table[LS_QUOTE_MASTER_SOURCE].pop(ISO)
    assert _build(payloads, _silver_root(tmp_path, listed={"000001": 1000})) is None

    _populate(payloads)
    payloads.table[DBSEC_CLOSING_BAR_SOURCE].pop(f"{ISO}:000002")
    assert _build(payloads, _silver_root(tmp_path, listed={"000001": 1000})) is None


@pytest.mark.parametrize(
    ("source", "key", "mutate", "reason"),
    [
        (LS_QUOTE_MASTER_SOURCE, ISO, lambda row: row.update(gubun="9"), "missing_market"),
        (LS_QUOTE_MASTER_SOURCE, ISO, lambda row: row.pop("recprice"), "missing_base"),
        (LS_CLOSE_QUOTE_SOURCE, ISO, lambda row: row.update(price=""), "missing_close"),
        (DBSEC_DAILY_CHART_SOURCE, f"{ISO}:000001", lambda row: row.update(Oprc=""), "missing_daily"),
    ],
)
def test_missing_field_is_named_not_dropped(
    payloads: FakeCatalog, tmp_path: Path, source: str, key: str, mutate: Any, reason: str,
) -> None:
    _populate(payloads)
    _mutate_row(payloads, source, key, mutate)

    frame = _build(payloads, _silver_root(tmp_path, listed={"000001": 1000, "000002": 300}))

    assert frame is not None
    row = frame.filter(pl.col("ticker") == "000001").row(0, named=True)
    assert row["price_state"] == "invalid"
    assert row["invalid_reason"] == reason


def test_carry_uses_only_prior_partitions(payloads: FakeCatalog, tmp_path: Path) -> None:
    _populate(payloads)
    silver = _silver_root(tmp_path, listed={"000001": 1000})
    dataset = silver / "ds_daily"
    future = dataset / "session=2026-12-11"
    future.mkdir()
    pl.DataFrame({"ticker": ["000002"], "listed_shares": [5]}, schema={"ticker": pl.String, "listed_shares": pl.Int64}).write_parquet(
        future / "part.parquet"
    )
    (dataset / "session=not-a-date").mkdir()
    (dataset / "session=2026-12-08").mkdir()

    frame = _build(payloads, silver)

    assert frame is not None
    listed = dict(zip(frame["ticker"].to_list(), frame["listed_shares"].to_list(), strict=True))
    assert listed == {"000001": 1000, "000002": None}
    absent = panel.build_broker_session_frame(
        catalog=payloads,  # type: ignore[arg-type]
        silver_root=silver,
        daily_market_id=None,
        session=SESSION,
        tickers=("000001",),
    )
    assert absent is not None
    assert absent["invalid_reason"].to_list() == ["missing_listed_shares"]


def test_compare_with_no_tradable_overlap_has_no_rates(tmp_path: Path) -> None:
    krx = pl.DataFrame([_compare_row("A")])
    broker = pl.DataFrame([_compare_row("A", price_state="invalid")])

    report = panel.compare_broker_session(broker=broker.head(0), krx=krx, session=SESSION)

    assert report["base_eq_rate"] is None
    assert report["value_rel_p99"] is None
    assert report["krx_only"] == 1


def test_carry_scan_stops_once_all_tickers_are_carried(payloads: FakeCatalog, tmp_path: Path) -> None:
    silver = _silver_root(tmp_path, listed={"000001": 1000})
    (silver / "ds_daily" / "session=2026-12-08").mkdir()

    assert panel._carried_listed_shares(silver, "ds_daily", SESSION, ["000001"]) == {"000001": 1000}
    assert panel._carried_listed_shares(silver, None, SESSION, ["000001"]) == {}
    assert panel._carried_listed_shares(tmp_path / "absent", "ds_daily", SESSION, ["000001"]) == {}


def _listing_row(thousands: int | None) -> KisListingRow:
    return KisListingRow(
        ticker="000001", isin="KR7000001003", name="테스트", market="KOSPI", group="ST",
        administrative=False, listed_on=None, listed_shares_thousands=thousands,
    )


def test_shares_keep_exact_value_when_thousands_match() -> None:
    assert panel._listed_shares(1234, _listing_row(1)) == 1234
    assert panel._listed_shares(None, None) is None


def test_capital_increase_updates_shares_and_cap(payloads: FakeCatalog, tmp_path: Path) -> None:
    _populate(payloads)
    silver = _silver_root(tmp_path, listed={"000001": 1000, "000002": 300})
    _put_kis(payloads, kospi=("000001", "2"), kosdaq=("000002", "300"))

    frame = _build(payloads, silver)

    assert frame is not None
    first = frame.filter(pl.col("ticker") == "000001").row(0, named=True)
    assert first["listed_shares"] == 2000
    assert first["market_cap"] == 1050 * 2000


def test_new_ticker_gets_shares(payloads: FakeCatalog, tmp_path: Path) -> None:
    _populate(payloads)
    silver = _silver_root(tmp_path, listed={"000001": 1000})
    _put_kis(payloads, kospi=("000001", "1"), kosdaq=("000002", "300"))

    frame = _build(payloads, silver)

    assert frame is not None
    second = frame.filter(pl.col("ticker") == "000002").row(0, named=True)
    assert second["listed_shares"] == 300_000
    assert second["market_cap"] == 1900 * 300_000


def test_listed_shares_within_1000_rate_is_informational() -> None:
    krx = pl.DataFrame([_compare_row("A", listed_shares=1000), _compare_row("B", listed_shares=5000)])
    broker = pl.DataFrame([_compare_row("A", listed_shares=2500), _compare_row("B", listed_shares=5000)])

    report = panel.compare_broker_session(broker=broker, krx=krx, session=SESSION)

    assert report["listed_shares_within_1000_rate"] == 0.5
