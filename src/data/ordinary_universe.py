"""Point-in-time KRX ordinary-share universe from dated Bronze master pages."""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

import polars as pl

from src.core.pit import BronzeReceipt, EvidenceKind, PITDataError
from src.core.time import KRX_TZ
from src.data.broker_grant import BrokerGrant, grant_digest, with_grants_input
from src.data.datasets import (
    DatasetIdentity,
    DatasetLayer,
    dataset_digest,
    file_sha256,
    load_manifest,
    publish_dataset,
)
from src.data.evidence_sources import DBSEC_TICKER_MASTER_SOURCE, KRX_SECURITY_MASTER_SOURCE
from src.data.payload_store import read_payload
from src.data.receipt_catalog import EvidenceStatus, ReceiptCatalog

REVISION = "krx-ordinary-equity-v1"
_MARKETS = frozenset({"KOSPI", "KOSDAQ"})
_DATED_SOURCE = re.compile(r"^KRX:historical-master:(\d{4}-\d{2}-\d{2})$")


@dataclass(frozen=True, slots=True)
class OrdinaryUniverseSnapshot:
    session: date
    source_hash: str
    rows: pl.DataFrame

    @property
    def eligible_tickers(self) -> frozenset[str]:
        return frozenset(self.rows.filter(pl.col("eligible"))["ticker"].to_list())


def classify_krx_master_row(record: dict[str, Any]) -> tuple[bool, str]:
    """Return strict eligibility and a stable exclusion reason for one KRX row."""

    kind = str(record.get("KIND_STKCERT_TP_NM") or "").strip()
    security_group = str(record.get("SECUGRP_NM") or "").strip()
    market = str(record.get("MKT_TP_NM") or "").strip()
    if not kind:
        return False, "unknown_share_kind"
    if kind != "보통주":
        return False, "non_ordinary_share"
    if not security_group:
        return False, "unknown_security_group"
    if security_group != "주권":
        return False, "non_equity_security_group"
    if not market:
        return False, "unknown_market"
    if market not in _MARKETS:
        return False, "excluded_market"
    section = str(record.get("SECT_TP_NM") or "").upper()
    names = " ".join(str(record.get(key) or "") for key in ("ISU_NM", "ISU_ABBRV", "ISU_ENG_NM")).upper()
    if "SPAC" in section or "SPAC" in names or "스팩" in names or "기업인수목적" in names:
        return False, "spac"
    return True, "eligible"


def _snapshot_date(payload: dict[str, Any]) -> date:
    dates: set[date] = set()
    for key in ("as_of", "session"):
        value = payload.get(key)
        if value in (None, ""):
            continue
        try:
            dates.add(date.fromisoformat(str(value)[:10]))
        except ValueError as exc:
            raise PITDataError(f"invalid KRX master {key}") from exc
    if len(dates) != 1:
        raise PITDataError("KRX master requires one unambiguous snapshot date")
    return dates.pop()


def ordinary_universe_snapshot(receipt: BronzeReceipt) -> OrdinaryUniverseSnapshot:
    """Verify raw bytes and classify every ticker in one dated KRX page."""

    if receipt.kind is not EvidenceKind.SECURITY_MASTER:
        raise PITDataError("expected security_master Bronze receipt")
    try:
        raw = read_payload(Path(receipt.payload_path))
    except (OSError, PITDataError) as exc:
        raise PITDataError("security_master Bronze payload is unreadable") from exc
    if hashlib.sha256(raw).hexdigest() != receipt.content_hash:
        raise PITDataError("security_master Bronze hash mismatch")
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise PITDataError("invalid security_master Bronze JSON") from exc
    if not isinstance(payload, dict):
        raise PITDataError("invalid security_master Bronze root")
    session = _snapshot_date(payload)
    label_match = _DATED_SOURCE.fullmatch(receipt.source_path)
    if label_match is not None and date.fromisoformat(label_match.group(1)) != session:
        raise PITDataError("security_master receipt date conflicts with payload date")
    records = payload.get("records")
    if not isinstance(records, list):
        raise PITDataError("security_master records must be a list")
    available_at = datetime.combine(session, time(15, 30), tzinfo=KRX_TZ)
    rows: list[dict[str, Any]] = []
    seen_tickers: set[str] = set()
    seen_isins: dict[str, str] = {}
    for raw_record in records:
        if not isinstance(raw_record, dict):
            raise PITDataError("security_master record must be an object")
        ticker = str(raw_record.get("ISU_SRT_CD") or "").strip()
        isin = str(raw_record.get("ISU_CD") or "").strip()
        if not ticker or not isin:
            raise PITDataError("security_master record lacks ticker or ISIN")
        if ticker in seen_tickers:
            raise PITDataError(f"duplicate security_master ticker for {session}: {ticker}")
        if isin in seen_isins and seen_isins[isin] != ticker:
            raise PITDataError(f"conflicting security_master ISIN for {session}: {isin}")
        seen_tickers.add(ticker)
        seen_isins[isin] = ticker
        eligible, reason = classify_krx_master_row(raw_record)
        listed_raw = raw_record.get("LIST_DD")
        if eligible and listed_raw not in (None, ""):
            try:
                listed_on = (
                    date.fromisoformat(str(listed_raw)[:10])
                    if "-" in str(listed_raw)
                    else datetime.strptime(str(listed_raw), "%Y%m%d").date()
                )
            except ValueError as exc:
                raise PITDataError(f"invalid listing date for {ticker}") from exc
            if listed_on > session:
                eligible, reason = False, "not_listed_yet"
        rows.append(
            {
                "session": session,
                "instrument_id": f"KRX:{ticker}",
                "ticker": ticker,
                "source_security_id": isin,
                "market": str(raw_record.get("MKT_TP_NM") or ""),
                "share_kind": str(raw_record.get("KIND_STKCERT_TP_NM") or ""),
                "security_group": str(raw_record.get("SECUGRP_NM") or ""),
                "eligible": eligible,
                "exclusion_reason": reason,
                "available_at": available_at,
                "source_hash": receipt.content_hash,
                "policy_version": REVISION,
            }
        )
    if not rows:
        raise PITDataError(f"empty security_master snapshot for {session}")
    return OrdinaryUniverseSnapshot(session, receipt.content_hash, pl.DataFrame(rows).sort("ticker"))


def build_ordinary_universe(
    receipts: Iterable[BronzeReceipt], *, sessions: Iterable[date]
) -> tuple[OrdinaryUniverseSnapshot, ...]:
    """Build exact requested sessions; missing or duplicate dated pages fail closed."""

    requested = frozenset(sessions)
    if not requested:
        raise PITDataError("ordinary universe requires requested sessions")
    by_day: dict[date, OrdinaryUniverseSnapshot] = {}
    for receipt in receipts:
        snapshot = ordinary_universe_snapshot(receipt)
        if snapshot.session not in requested:
            continue
        if snapshot.session in by_day:
            raise PITDataError(f"ambiguous security_master snapshot for {snapshot.session}")
        by_day[snapshot.session] = snapshot
    missing = requested - by_day.keys()
    if missing:
        raise PITDataError(f"missing security_master snapshot for {min(missing)}")
    return tuple(by_day[day] for day in sorted(requested))


def catalog_master_receipts(
    catalog: ReceiptCatalog, *, sessions: Iterable[date]
) -> tuple[BronzeReceipt, ...]:
    """Resolve one successful, dated master receipt per requested session."""

    requested = frozenset(sessions)
    if not requested:
        raise PITDataError("ordinary universe requires requested sessions")
    entries = catalog.latest(
        source="krx_security_master",
        natural_keys={session.isoformat() for session in requested},
    )
    receipts: list[BronzeReceipt] = []
    for session in sorted(requested):
        entry = entries.get(session.isoformat())
        if entry is None or entry.status is not EvidenceStatus.SUCCESS:
            raise PITDataError(f"missing security_master snapshot for {session}")
        if entry.as_of != session:
            raise PITDataError(f"security_master catalog date conflicts for {session}")
        payload_path = Path(entry.payload_path)
        receipts.append(
            BronzeReceipt(
                kind=EvidenceKind.SECURITY_MASTER,
                content_hash=entry.content_hash,
                source_path=f"KRX:historical-master:{session.isoformat()}",
                retrieved_at=entry.retrieved_at,
                ingested_at=entry.retrieved_at,
                payload_path=payload_path,
                metadata_path=payload_path.parent / "receipt.json",
            )
        )
    return tuple(receipts)


def write_ordinary_universe_silver(
    snapshots: Iterable[OrdinaryUniverseSnapshot],
    *,
    root: Path,
    broker_grant: BrokerGrant | None = None,
    broker_grants: Sequence[BrokerGrant] = (),
    carried_session: date | None = None,
    carried_sessions: Collection[date] = (),
) -> Path:
    """Publish ordered ordinary-universe snapshots through the dataset contract.

    Carried sessions (broker-grant universe) are kept out of the Bronze digest and identified by the grant key.
    """

    ordered = tuple(snapshots)
    if not ordered:
        raise PITDataError("ordinary universe requires dated snapshots")
    grants = (
        tuple(sorted(broker_grants, key=lambda item: item.session))
        if broker_grants
        else ((broker_grant,) if broker_grant is not None else ())
    )
    excluded = frozenset(carried_sessions) | ({carried_session} if carried_session is not None else frozenset())
    partitions: dict[str, pl.DataFrame] = {}
    details: list[dict[str, object]] = []
    source_hashes: list[str] = []
    previous_day: date | None = None
    for snapshot in ordered:
        if previous_day is not None and snapshot.session <= previous_day:
            raise PITDataError("ordinary universe requires unique ascending dates")
        previous_day = snapshot.session
        if snapshot.session not in excluded:
            source_hashes.append(snapshot.source_hash)
        relative_path = f"session={snapshot.session.isoformat()}/part.parquet"
        partitions[relative_path] = snapshot.rows.sort(["session", "instrument_id"])
        details.append(
            {
                "session": snapshot.session.isoformat(),
                "source_hash": snapshot.source_hash,
                "rows": snapshot.rows.height,
                "eligible_rows": len(snapshot.eligible_tickers),
            }
        )
    identity = DatasetIdentity(
        kind="ordinary_universe",
        layer=DatasetLayer.SILVER,
        policy_version=REVISION,
        inputs=with_grants_input({"bronze_master": dataset_digest(source_hashes)}, grants),
        params={
            "calendar_digest": hashlib.sha256(
                "\n".join(snapshot.session.isoformat() for snapshot in ordered).encode("utf-8")
            ).hexdigest()
        },
    )
    published = publish_dataset(
        layer_root=Path(root),
        identity=identity,
        partitions=partitions,
        details={"partitions": details, "sessions": len(ordered)},
    )
    return published.path


def catalog_master_sessions(catalog: ReceiptCatalog) -> tuple[date, ...]:
    """Return dated successful security-master sessions that were actual trading days.

    KRX serves a master snapshot on any date, including exchange holidays, so a
    snapshot alone does not prove a session. A date on which the daily-market
    endpoint answered "no data" (status ``empty``) is a closure confirmed by the
    exchange itself, and is excluded; ``exchange_calendars`` can lag KRX
    calendar changes (for example a newly designated holiday).
    """

    closed = {
        entry.as_of
        for entry in catalog.entries(source="krx_daily_market")
        if entry.status is EvidenceStatus.EMPTY and entry.as_of is not None
    }
    sessions: set[date] = set()
    for entry in catalog.entries(source="krx_security_master"):
        if entry.status is EvidenceStatus.SUCCESS and entry.as_of is not None and entry.as_of not in closed:
            sessions.add(entry.as_of)
    if not sessions:
        raise PITDataError("no certified security_master snapshots found")
    return tuple(sorted(sessions))


def with_broker_session(sessions: Iterable[date], broker_grant: BrokerGrant | None) -> tuple[date, ...]:
    """Requested calendar with the grant session added when it is absent."""
    return with_broker_sessions(sessions, (broker_grant,) if broker_grant is not None else ())


def with_broker_sessions(sessions: Iterable[date], broker_grants: Sequence[BrokerGrant]) -> tuple[date, ...]:
    """Requested calendar with every grant session added when absent."""
    calendar = set(sessions)
    for grant in broker_grants:
        calendar.add(grant.session)
    return tuple(sorted(calendar))


def broker_carried_session(
    catalog: ReceiptCatalog, *, sessions: Iterable[date], broker_grant: BrokerGrant | None
) -> date | None:
    """The grant session when it has no KRX security-master receipt, so its universe is carried forward."""
    carried = broker_carried_sessions(
        catalog, sessions=sessions, broker_grants=(broker_grant,) if broker_grant is not None else ()
    )
    return carried[0] if carried else None


def broker_carried_sessions(
    catalog: ReceiptCatalog, *, sessions: Iterable[date], broker_grants: Sequence[BrokerGrant]
) -> tuple[date, ...]:
    """Sorted grant sessions lacking a SUCCESS KRX security-master receipt."""
    if not broker_grants:
        return ()
    requested = tuple(sessions)
    for grant in broker_grants:
        if grant.session not in requested:
            raise PITDataError("broker grant session is outside the universe calendar")
    entries = catalog.latest(
        source=KRX_SECURITY_MASTER_SOURCE,
        natural_keys={grant.session.isoformat() for grant in broker_grants},
    )
    carried = [
        grant.session
        for grant in sorted(broker_grants, key=lambda item: item.session)
        if not (
            (entry := entries.get(grant.session.isoformat())) is not None
            and entry.status is EvidenceStatus.SUCCESS
        )
    ]
    return tuple(sorted(set(carried)))


def _broker_master_tickers(
    catalog: ReceiptCatalog, *, session: date, market_names: Collection[str]
) -> tuple[str, ...]:
    """Equity tickers of the DB master page for one session, hash-verified and filtered by market name."""
    from src.data.jobs.dbsec import dbsec_master_tickers

    if not market_names:
        raise PITDataError("broker grant universe requires DB equity market names")
    iso = session.isoformat()
    entry = catalog.latest(source=DBSEC_TICKER_MASTER_SOURCE, natural_keys={iso}).get(iso)
    if entry is None or entry.status is not EvidenceStatus.SUCCESS:
        raise PITDataError(f"missing DB ticker master for broker grant session {iso}")
    try:
        raw = read_payload(Path(entry.payload_path))
    except (OSError, PITDataError) as exc:
        raise PITDataError(f"DB ticker master payload is unreadable for {iso}") from exc
    if hashlib.sha256(raw).hexdigest() != entry.content_hash:
        raise PITDataError(f"DB ticker master hash mismatch for {iso}")
    tickers = dbsec_master_tickers(raw, market_names=market_names)
    if not tickers:
        raise PITDataError(f"DB ticker master has no equity rows for {iso}")
    return tickers


def _carried_snapshot(
    prior: OrdinaryUniverseSnapshot,
    *,
    broker_grant: BrokerGrant,
    tickers: tuple[str, ...],
) -> OrdinaryUniverseSnapshot:
    """Eligible prior-session rows still listed on the DB master of the grant session."""
    available_at = datetime.combine(broker_grant.session, time(15, 30), tzinfo=KRX_TZ)
    allowed = frozenset(tickers)
    digest = grant_digest(broker_grant)
    rows = [
        {
            **row,
            "session": broker_grant.session,
            "available_at": available_at,
            "source_hash": digest,
            "policy_version": REVISION,
        }
        for row in prior.rows.iter_rows(named=True)
        if row["eligible"] and row["ticker"] in allowed
    ]
    frame = pl.DataFrame(rows, schema=prior.rows.schema).sort("ticker")
    return OrdinaryUniverseSnapshot(broker_grant.session, digest, frame)


def materialize_ordinary_universe_from_catalog(
    *,
    catalog: ReceiptCatalog,
    sessions: Iterable[date],
    silver_root: Path,
    reuse_from: Path | None = None,
    broker_grant: BrokerGrant | None = None,
    broker_grants: Sequence[BrokerGrant] = (),
    broker_market_names: Collection[str] = (),
) -> Path:
    """Publish the ordinary-universe Silver; unchanged sessions may be copied from the dataset at reuse_from.

    Each carried broker-grant session without a security-master receipt carries forward from its prior snapshot
    (KRX or earlier carried broker snapshot) restricted to the DB master tickers, dropping delistings daily.
    """
    requested = tuple(sessions)
    grants = (
        tuple(sorted(broker_grants, key=lambda item: item.session))
        if broker_grants
        else ((broker_grant,) if broker_grant is not None else ())
    )
    carried = broker_carried_sessions(catalog, sessions=requested, broker_grants=grants)
    carried_set = frozenset(carried)
    master_sessions = tuple(session for session in requested if session not in carried_set)
    receipts = catalog_master_receipts(catalog, sessions=master_sessions)
    by_session = dict(zip(sorted(set(master_sessions)), receipts, strict=True))
    current = {session: receipt.content_hash for session, receipt in by_session.items()}
    reused = _reusable_session_frames(reuse_from, current)
    ordered: list[OrdinaryUniverseSnapshot] = []
    for session in sorted(by_session):
        frame = reused.get(session)
        if frame is not None:
            ordered.append(OrdinaryUniverseSnapshot(session, current[session], frame))
        else:
            ordered.append(ordinary_universe_snapshot(by_session[session]))
    by_day: dict[date, OrdinaryUniverseSnapshot] = {snapshot.session: snapshot for snapshot in ordered}
    grant_by_day = {grant.session: grant for grant in grants}
    for carried_day in carried:
        grant = grant_by_day[carried_day]
        prior = by_day.get(grant.universe_carry_from)
        if prior is None:
            raise PITDataError(f"broker grant carry-from session has no security_master snapshot for {carried_day}")
        tickers = _broker_master_tickers(catalog, session=grant.session, market_names=broker_market_names)
        snap = _carried_snapshot(prior, broker_grant=grant, tickers=tickers)
        by_day[carried_day] = snap
        ordered.append(snap)
    ordered.sort(key=lambda snapshot: snapshot.session)
    return write_ordinary_universe_silver(
        ordered, root=silver_root, broker_grants=grants, carried_sessions=carried
    )


def _reusable_session_frames(reuse_from: Path | None, current: dict[date, str]) -> dict[date, pl.DataFrame]:
    """Prior-session frames whose manifest entry verifies and whose source is unchanged."""
    if reuse_from is None:
        return {}
    try:
        manifest = load_manifest(Path(reuse_from))
    except PITDataError:
        return {}
    if manifest.kind != "ordinary_universe" or manifest.policy_version != REVISION:
        return {}
    raw_partitions = manifest.details.get("partitions")
    if not isinstance(raw_partitions, list):
        return {}
    recorded: dict[str, str] = {}
    for item in raw_partitions:
        if not isinstance(item, dict) or not isinstance(item.get("session"), str) or not isinstance(item.get("source_hash"), str):
            return {}
        recorded[str(item["session"])] = str(item["source_hash"])
    expected_sha = {partition.path: partition.sha256 for partition in manifest.partitions}
    reused: dict[date, pl.DataFrame] = {}
    for session, source_hash in current.items():
        if recorded.get(session.isoformat()) != source_hash:
            continue
        relative_path = f"session={session.isoformat()}/part.parquet"
        if expected_sha.get(relative_path) is None:
            continue
        path = Path(reuse_from) / relative_path
        try:
            if file_sha256(path) != expected_sha[relative_path]:
                continue
            reused[session] = pl.read_parquet(path)
        except Exception:  # noqa: S112 - an unverifiable prior partition is rebuilt from payloads
            continue
    return reused
