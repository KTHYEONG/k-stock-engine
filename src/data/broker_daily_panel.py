"""Broker-evidence daily-market shadow panel and its comparison with the KRX Silver partition."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Callable, Collection, Mapping, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any, Final

import polars as pl

from src.core.pit import PITDataError
from src.core.time import KRX_TZ
from src.data.daily_market_silver import _SCHEMA, DailyMarketSilverPolicy, PriceState, _classify
from src.data.dbsec_reconcile import load_dbsec_session_rows
from src.data.evidence_sources import (
    DBSEC_CLOSING_BAR_SOURCE,
    DBSEC_DAILY_CHART_SOURCE,
    LS_CLOSE_QUOTE_SOURCE,
    LS_DAILY_QUOTE_SOURCE,
    LS_QUOTE_MASTER_SOURCE,
)
from src.data.kis_listing import KisListingRow, session_kis_rows
from src.data.payload_store import read_payload
from src.data.receipt_catalog import EvidenceStatus, ReceiptCatalog, ReceiptIndexEntry

__all__ = [
    "BROKER_COMPARE_DIR",
    "BROKER_PANEL_DIR",
    "BROKER_PANEL_REVISION",
    "BROKER_RECONCILED_DIR",
    "build_broker_session_frame",
    "compare_broker_session",
    "quote_master_tickers",
    "reconcile_broker_session",
    "write_broker_compare",
    "write_broker_panel",
    "write_broker_reconciled",
]

BROKER_PANEL_DIR: Final = "broker_shadow/daily_market"
BROKER_COMPARE_DIR: Final = "broker_shadow/compare"
BROKER_RECONCILED_DIR: Final = "broker_shadow/reconciled"
BROKER_PANEL_REVISION: Final = "broker-daily-market-shadow-v2"

_ANSWERED: Final = frozenset({EvidenceStatus.SUCCESS, EvidenceStatus.EMPTY})
_MARKET_BY_GUBUN: Final = {"1": "KOSPI", "2": "KOSDAQ"}
_VALUE_UNIT_KRW: Final = 1_000_000
_SAMPLE_LIMIT: Final = 10
_EQUALITY_FIELDS: Final = (
    ("base_eq_rate", "base_price"),
    ("close_eq_rate", "close"),
    ("open_eq_rate", "open"),
    ("high_eq_rate", "high"),
    ("low_eq_rate", "low"),
    ("volume_eq_rate", "volume"),
)
_OUTPUT_SCHEMA: Final = {**_SCHEMA, "source": pl.String}
_POLICY: Final = DailyMarketSilverPolicy()


def _success(entry: ReceiptIndexEntry | None) -> bool:
    return entry is not None and entry.status is EvidenceStatus.SUCCESS


def _envelope_rows(entry: ReceiptIndexEntry, *, session: date) -> list[Mapping[str, Any]]:
    raw = read_payload(Path(entry.payload_path))
    if hashlib.sha256(raw).hexdigest() != entry.content_hash:
        raise PITDataError(f"broker payload hash mismatch for {entry.source} {session.isoformat()}")
    try:
        document = json.loads(raw)
    except ValueError as exc:
        raise PITDataError(f"broker payload is not valid JSON for {entry.source} {session.isoformat()}") from exc
    rows = document.get("rows") if isinstance(document, Mapping) else None
    if not isinstance(rows, list) or not all(isinstance(row, Mapping) for row in rows):
        raise PITDataError(f"broker payload carries no rows list for {entry.source} {session.isoformat()}")
    return rows


def _optional_int(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        text = value.strip().replace(",", "")
        if not text:
            return None
        try:
            return int(text)
        except ValueError:
            return None
    return None


def _text(row: Mapping[str, Any], field: str) -> str:
    return str(row.get(field, "")).strip()


def _carried_listed_shares(
    silver_root: Path, dataset_id: str | None, session: date, tickers: Collection[str]
) -> dict[str, int]:
    """Latest KRX Silver ``listed_shares`` strictly before ``session`` for each ticker that has one."""
    if dataset_id is None:
        return {}
    dataset_root = Path(silver_root) / dataset_id
    if not dataset_root.is_dir():
        return {}
    pending = set(tickers)
    carried: dict[str, int] = {}
    partitions = sorted(
        (path for path in dataset_root.glob("session=*") if path.is_dir() and not path.is_symlink()),
        reverse=True,
    )
    for partition in partitions:
        if not pending:
            break
        try:
            partition_day = date.fromisoformat(partition.name.removeprefix("session="))
        except ValueError:
            continue
        part = partition / "part.parquet"
        if partition_day >= session or not part.is_file() or part.is_symlink():
            continue
        frame = pl.read_parquet(part, columns=["ticker", "listed_shares"])
        for ticker, shares in zip(
            frame.get_column("ticker").to_list(), frame.get_column("listed_shares").to_list(), strict=True
        ):
            if ticker in pending and shares is not None:
                carried[ticker] = int(shares)
                pending.discard(ticker)
    return carried


def _listed_shares(carried: int | None, listing: KisListingRow | None) -> int | None:
    """Exact carried shares while they agree with the KIS capture in thousands, else the capture's value."""
    if listing is None or listing.listed_shares_thousands is None:
        return carried
    thousands = listing.listed_shares_thousands
    if carried is not None and carried // 1000 == thousands:
        return carried
    return thousands * 1000


def _missing_reason(
    *, base: int | None, market: str | None, close: int | None, daily: Sequence[int | None], value: int | None, listed: int | None
) -> str | None:
    if base is None:
        return "missing_base"
    if market is None:
        return "missing_market"
    if close is None:
        return "missing_close"
    if any(item is None for item in daily):
        return "missing_daily"
    if value is None:
        return "missing_value"
    if listed is None:
        return "missing_listed_shares"
    return None


def _snapshot_prices(
    *, snap: Mapping[str, Any] | None, db: Mapping[str, Any], base: int | None
) -> tuple[int | None, int | None, int | None, int | None, str | None]:
    """Close, open, high, low and conflict reason from the regular-session snapshot, cross-checked against DB evidence."""
    price = _optional_int(snap.get("price")) if snap is not None else None
    high = _optional_int(snap.get("high")) if snap is not None else None
    low = _optional_int(snap.get("low")) if snap is not None else None
    if price is None:
        return None, None, None, None, "missing_close"
    if db["db_volume"] == 0:
        # KRX convention for zero-volume names: close = base, O/H/L = 0.
        if base is None or price != base:
            return None, None, None, None, "zero_volume_price_conflict"
        return base, 0, 0, 0, None
    db_close_bar, db_high, db_low = db["db_close"], db["db_high"], db["db_low"]
    if db_close_bar is not None and db_close_bar != price:
        return price, db["db_open"], high, low, "close_conflict"
    if (high is not None and db_high is not None and high > db_high) or (
        low is not None and db_low is not None and low < db_low
    ):
        return price, db["db_open"], high, low, "range_conflict"
    return price, db["db_open"], high, low, None


def build_broker_session_frame(
    *,
    catalog: ReceiptCatalog,
    silver_root: Path,
    daily_market_id: str | None,
    session: date,
    tickers: Collection[str],
) -> pl.DataFrame | None:
    """Daily-market frame for ``session`` from broker receipts only; None while the evidence is incomplete."""
    iso = session.isoformat()
    ticker_list = sorted(set(tickers))
    quote_master = catalog.latest(source=LS_QUOTE_MASTER_SOURCE, natural_keys={iso}).get(iso)
    daily_quote = catalog.latest(source=LS_DAILY_QUOTE_SOURCE, natural_keys={iso}).get(iso)
    close_quote = catalog.latest(source=LS_CLOSE_QUOTE_SOURCE, natural_keys={iso}).get(iso)
    if quote_master is None or daily_quote is None or close_quote is None:
        return None
    if not all(_success(entry) for entry in (quote_master, daily_quote, close_quote)):
        return None
    keys = {f"{iso}:{ticker}" for ticker in ticker_list}
    db_receipts: list[ReceiptIndexEntry] = []
    for source in (DBSEC_DAILY_CHART_SOURCE, DBSEC_CLOSING_BAR_SOURCE):
        entries = catalog.latest(source=source, natural_keys=keys)
        if {key for key, entry in entries.items() if entry.status in _ANSWERED} != keys:
            return None
        db_receipts.extend(entries.values())

    master_rows = {_text(row, "shcode"): row for row in _envelope_rows(quote_master, session=session)}
    value_rows = {_text(row, "shcode"): row for row in _envelope_rows(daily_quote, session=session)}
    close_rows = {_text(row, "shcode"): row for row in _envelope_rows(close_quote, session=session)}
    db_rows = {
        str(row["ticker"]): row for row in load_dbsec_session_rows(catalog, session, ticker_list).iter_rows(named=True)
    }
    carried = _carried_listed_shares(silver_root, daily_market_id, session, ticker_list)
    kis_listing = session_kis_rows(catalog, session)
    kis_rows = kis_listing[0] if kis_listing is not None else {}
    receipt_hashes = sorted(
        [quote_master.content_hash, daily_quote.content_hash, close_quote.content_hash, *(e.content_hash for e in db_receipts)]
    )
    if kis_listing is not None:
        receipt_hashes = sorted([*receipt_hashes, kis_listing[1]])
    source_hash = hashlib.sha256("\n".join(receipt_hashes).encode("utf-8")).hexdigest()
    available_at = datetime.combine(session, _POLICY.available_time, tzinfo=KRX_TZ)

    rows: list[dict[str, Any]] = []
    for ticker in ticker_list:
        master = master_rows.get(ticker, {})
        value_row = value_rows.get(ticker, {})
        db = db_rows[ticker]
        base = _optional_int(master.get("recprice"))
        market = _MARKET_BY_GUBUN.get(_text(master, "gubun"))
        close, open_price, high_price, low_price, conflict = _snapshot_prices(
            snap=close_rows.get(ticker), db=db, base=base
        )
        volume = db["db_volume"]
        value = _optional_int(value_row.get("value"))
        listed = _listed_shares(carried.get(ticker), kis_rows.get(ticker))
        reason = conflict or _missing_reason(
            base=base,
            market=market,
            close=close,
            daily=(open_price, high_price, low_price, volume),
            value=value,
            listed=listed,
        )
        change = close - base if close is not None and base is not None else None
        fluc_rate = round((close / base - 1) * 100, 2) if close is not None and base is not None and base > 0 else None
        market_cap = close * listed if close is not None and listed is not None else None
        trading_value = value * _VALUE_UNIT_KRW if value is not None else None
        price_state = PriceState.INVALID.value
        if (
            reason is None
            and base is not None
            and close is not None
            and change is not None
            and open_price is not None
            and high_price is not None
            and low_price is not None
            and volume is not None
        ):
            state, reason = _classify(
                open_price=open_price,
                high_price=high_price,
                low_price=low_price,
                close=close,
                change=change,
                base_price=base,
                volume=volume,
                fluc_rate=fluc_rate if fluc_rate is not None else 0.0,
                tolerance=_POLICY.fluc_tolerance_pct,
            )
            price_state = state.value
        rows.append(
            {
                "session": session,
                "instrument_id": f"KRX:{ticker}",
                "ticker": ticker,
                "market": market,
                "open": open_price,
                "high": high_price,
                "low": low_price,
                "close": close,
                "change": change,
                "base_price": base,
                "volume": volume,
                "trading_value": trading_value,
                "market_cap": market_cap,
                "listed_shares": listed,
                "fluc_rate": fluc_rate,
                "price_state": price_state,
                "invalid_reason": reason,
                "available_at": available_at,
                "source_hash": source_hash,
                "policy_version": BROKER_PANEL_REVISION,
                "source": "broker",
            }
        )
    return pl.DataFrame(rows, schema=_OUTPUT_SCHEMA).sort("ticker")


def _atomic_write(target: Path, write: Callable[[str], None]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        write(temporary_name)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def write_broker_panel(frame: pl.DataFrame, *, state_root: Path, session: date) -> Path:
    """Atomically replace ``<state_root>/<BROKER_PANEL_DIR>/session=<iso>/part.parquet``."""
    target = Path(state_root) / BROKER_PANEL_DIR / f"session={session.isoformat()}" / "part.parquet"
    def _write(path: str) -> None:
        frame.write_parquet(path)

    _atomic_write(target, _write)
    return target


def _quantile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return ordered[index]


def compare_broker_session(*, broker: pl.DataFrame, krx: pl.DataFrame, session: date) -> dict[str, object]:
    """Field-level agreement of the broker panel with the KRX Silver partition of the same session."""
    krx_by = {str(row["ticker"]): row for row in krx.iter_rows(named=True)}
    broker_by = {str(row["ticker"]): row for row in broker.iter_rows(named=True)}
    joined = sorted(set(krx_by) & set(broker_by))
    tradable = [ticker for ticker in joined if krx_by[ticker]["price_state"] == PriceState.TRADABLE.value]

    report: dict[str, object] = {
        "session": session.isoformat(),
        "missed": False,
        "n_krx": len(krx_by),
        "n_broker": len(broker_by),
        "krx_only": len(set(krx_by) - set(broker_by)),
        "broker_only": len(set(broker_by) - set(krx_by)),
        "n_compared": len(tradable),
    }
    samples: dict[str, list[str]] = {}
    for rate_name, field in _EQUALITY_FIELDS:
        mismatches = sorted(t for t in tradable if krx_by[t][field] != broker_by[t][field])
        report[rate_name] = (len(tradable) - len(mismatches)) / len(tradable) if tradable else None
        samples[field] = mismatches[:_SAMPLE_LIMIT]
    # Vendor reports trading value in whole millions with unknown rounding, so one full unit of slack.
    for name, field, slack, quantiles in (
        ("value_rel", "trading_value", _VALUE_UNIT_KRW, (("p50", 0.5), ("p99", 0.99))),
        ("mcap_rel", "market_cap", 0, (("p99", 0.99),)),
    ):
        diffs = [
            max(0, abs(broker_by[t][field] - krx_by[t][field]) - slack) / krx_by[t][field]
            for t in tradable
            if krx_by[t][field] and broker_by[t][field] is not None
        ]
        for label, quantile in quantiles:
            report[f"{name}_{label}"] = _quantile(diffs, quantile)
    within = [
        abs(int(broker_by[t]["listed_shares"]) - int(krx_by[t]["listed_shares"])) < 1000
        for t in tradable
        if broker_by[t]["listed_shares"] is not None and krx_by[t]["listed_shares"] is not None
    ]
    report["listed_shares_within_1000_rate"] = sum(within) / len(within) if within else None
    report["samples"] = samples
    return report


def quote_master_tickers(catalog: ReceiptCatalog, *, session: date) -> frozenset[str]:
    """Tickers of the LS quote master of ``session``; a missing or unsuccessful master fails closed."""
    iso = session.isoformat()
    entry = catalog.latest(source=LS_QUOTE_MASTER_SOURCE, natural_keys={iso}).get(iso)
    if entry is None or not _success(entry):
        raise PITDataError(f"ls quote master is missing for {iso}")
    return frozenset(_text(row, "shcode") for row in _envelope_rows(entry, session=session))


def reconcile_broker_session(
    *, broker: pl.DataFrame, krx: pl.DataFrame, catalog: ReceiptCatalog, session: date, previous: date,
) -> dict[str, object]:
    """Compare as ``compare_broker_session`` does, excluding listings absent from the previous session's LS master."""
    known = quote_master_tickers(catalog, session=previous)
    listed = pl.col("ticker").is_in(sorted(known))
    universe = set(krx.get_column("ticker").to_list()) | set(broker.get_column("ticker").to_list())
    kept_krx = krx.filter(listed)
    kept_broker = broker.filter(listed)
    report = compare_broker_session(broker=kept_broker, krx=kept_krx, session=session)
    krx_state = {str(row["ticker"]): row["price_state"] for row in kept_krx.iter_rows(named=True)}
    broker_state = {str(row["ticker"]): row["price_state"] for row in kept_broker.iter_rows(named=True)}
    both = set(krx_state) & set(broker_state)
    report["price_state_eq_rate"] = (
        sum(krx_state[t] == broker_state[t] for t in both) / len(both) if both else None
    )
    report["new_listing_excluded"] = len(universe - known)
    return report


def write_broker_compare(report: Mapping[str, object], *, state_root: Path, session: date) -> Path | None:
    """Write the comparison once; returns None when it already exists."""
    target = Path(state_root) / BROKER_COMPARE_DIR / f"{session.isoformat()}.json"
    if target.exists():
        return None
    encoded = json.dumps(dict(report), ensure_ascii=False, sort_keys=True) + "\n"
    def _write(path: str) -> None:
        Path(path).write_text(encoded, encoding="utf-8")

    _atomic_write(target, _write)
    return target


def write_broker_reconciled(report: Mapping[str, object], *, state_root: Path, session: date) -> Path | None:
    """Write the post-KRX reconciliation once; returns None when it already exists."""
    target = Path(state_root) / BROKER_RECONCILED_DIR / f"{session.isoformat()}.json"
    if target.exists():
        return None
    encoded = json.dumps(dict(report), ensure_ascii=False, sort_keys=True) + "\n"
    def _write(path: str) -> None:
        Path(path).write_text(encoded, encoding="utf-8")

    _atomic_write(target, _write)
    return target
