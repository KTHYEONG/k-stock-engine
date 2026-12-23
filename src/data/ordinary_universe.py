"""Point-in-time KRX ordinary-share universe from dated Bronze master pages."""
from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path
from typing import Any, Final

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
from src.data.kis_listing import (
    MAX_LISTING_GAPS,
    KisListingRow,
    listing_digest,
    session_kis_listing,
    session_ls_listing,
)
from src.data.payload_store import read_payload
from src.data.receipt_catalog import EvidenceStatus, ReceiptCatalog

REVISION = "krx-ordinary-equity-v2"
_MARKETS = frozenset({"KOSPI", "KOSDAQ"})
_DATED_SOURCE = re.compile(r"^KRX:historical-master:(\d{4}-\d{2}-\d{2})$")
_SPAC_TOKEN: Final = re.compile(r"(?<![A-Z0-9])SPAC(?![A-Z0-9])")
_SPAC_ENGLISH: Final = re.compile(r"\bSPECIAL\s+(?:PURPOSE\s+)?ACQUISITION\b")
_SPAC_KOREAN_LEGAL: Final = "기업인수목적"
_SPAC_KOREAN_ABBREV: Final = re.compile(r"스팩(?:\d+호)?(?:보통주)?$")
_GROUP_BY_CODE: Final = {
    "ST": "주권",
    "RT": "부동산투자회사",
    "FS": "외국주권",
    "DR": "주식예탁증권",
    "IF": "사회간접자본투융자회사",
    "MF": "투자회사",
}
_SAMPLE_LIMIT: Final = 10
_LOG = logging.getLogger(__name__)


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
    if _is_spac(record):
        return False, "spac"
    return True, "eligible"


def _is_spac(record: Mapping[str, Any]) -> bool:
    section = str(record.get("SECT_TP_NM") or "").strip().upper()
    names = [str(record.get(key) or "").strip() for key in ("ISU_NM", "ISU_ABBRV")]
    english = str(record.get("ISU_ENG_NM") or "").strip().upper()
    if _SPAC_TOKEN.search(section):
        return True
    if any(_SPAC_KOREAN_LEGAL in name for name in names):
        return True
    if any(_SPAC_KOREAN_ABBREV.search(name) for name in names):
        return True
    return bool(_SPAC_TOKEN.search(english) or _SPAC_ENGLISH.search(english))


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


def _new_verdict(listing: KisListingRow, ls_row: Mapping[str, Any], *, session: date) -> dict[str, Any]:
    """Eligibility of a listing seen for the first time, with the same reason order as ``classify_krx_master_row``."""
    share_kind = "보통주" if listing.ticker.endswith("0") else "기타"
    security_group = _GROUP_BY_CODE.get(listing.group, "")
    eligible, reason = classify_krx_master_row(
        {
            "KIND_STKCERT_TP_NM": share_kind,
            "SECUGRP_NM": security_group,
            "MKT_TP_NM": listing.market,
            "ISU_NM": listing.name,
        }
    )
    if eligible and str(ls_row.get("spac_gubun") or "").strip() == "Y":
        eligible, reason = False, "spac"
    if eligible and listing.listed_on is None:
        eligible, reason = False, "unknown_listing_date"
    if eligible and listing.listed_on is not None and listing.listed_on > session:
        eligible, reason = False, "not_listed_yet"
    return {
        "share_kind": share_kind,
        "security_group": security_group,
        "eligible": eligible,
        "exclusion_reason": reason,
    }


def _keeps_verdict(
    prior_row: Mapping[str, Any], ls_row: Mapping[str, Any], prior_ls: Mapping[str, Mapping[str, Any]] | None
) -> bool:
    """A stored verdict stands unless it was a pre-listing or a since-merged SPAC exclusion."""
    reason = prior_row["exclusion_reason"]
    if reason == "not_listed_yet":
        return False
    if reason == "spac" and prior_ls is not None:
        before = prior_ls.get(str(prior_row["ticker"]))
        if before is not None and str(before.get("spac_gubun") or "").strip() == "Y":
            return str(ls_row.get("spac_gubun") or "").strip() != "N"
    return True


def _listed_snapshot(
    prior: OrdinaryUniverseSnapshot,
    *,
    broker_grant: BrokerGrant,
    kis: Mapping[str, KisListingRow],
    ls: Mapping[str, Mapping[str, Any]],
    prior_ls: Mapping[str, Mapping[str, Any]] | None,
) -> OrdinaryUniverseSnapshot:
    """Universe of a granted session from the LS listing (membership) and the KIS capture (attributes)."""
    session = broker_grant.session
    missing = sorted(set(ls) - set(kis))
    if len(missing) > MAX_LISTING_GAPS:
        raise PITDataError(f"KIS master lacks {len(missing)} listed tickers for {session.isoformat()}")
    if missing:
        _LOG.warning("[DATA] stage=broker_universe status=KIS_GAP session=%s missing=%d", session.isoformat(), len(missing))
    tickers = sorted(set(ls) & set(kis))
    available_at = datetime.combine(session, time(15, 30), tzinfo=KRX_TZ)
    digest = grant_digest(broker_grant)
    prior_rows = {str(row["ticker"]): row for row in prior.rows.iter_rows(named=True)}
    rows: list[dict[str, Any]] = []
    for ticker in tickers:
        listing = kis[ticker]
        old = prior_rows.get(ticker)
        if old is not None and _keeps_verdict(old, ls[ticker], prior_ls):
            verdict = {key: old[key] for key in ("share_kind", "security_group", "eligible", "exclusion_reason")}
        else:
            verdict = _new_verdict(listing, ls[ticker], session=session)
        rows.append(
            {
                "session": session,
                "instrument_id": f"KRX:{ticker}",
                "ticker": ticker,
                "source_security_id": listing.isin,
                "market": listing.market,
                **verdict,
                "available_at": available_at,
                "source_hash": digest,
                "policy_version": REVISION,
            }
        )
    added = len(set(tickers) - set(prior_rows))
    removed = len(set(prior_rows) - set(tickers))
    eligible = sum(1 for row in rows if row["eligible"])
    _LOG.info(
        "[DATA] stage=broker_universe session=%s rows=%d eligible=%d added=%d removed=%d",
        session.isoformat(),
        len(rows),
        eligible,
        added,
        removed,
    )
    frame = pl.DataFrame(rows, schema=prior.rows.schema).sort("ticker")
    return OrdinaryUniverseSnapshot(session, digest, frame)


def _listing_carried_snapshot(
    catalog: ReceiptCatalog, prior: OrdinaryUniverseSnapshot, *, broker_grant: BrokerGrant
) -> OrdinaryUniverseSnapshot:
    """Granted session universe from the session listings, after the grant's listing digest is re-verified."""
    session = broker_grant.session
    kis = session_kis_listing(catalog, session)
    ls = session_ls_listing(catalog, session)
    if kis is None or ls is None:
        raise PITDataError(f"broker grant listing is missing for {session.isoformat()}")
    if listing_digest(kis[1], ls[1]) != broker_grant.listing_digest:
        raise PITDataError(f"broker grant listing digest conflicts for {session.isoformat()}")
    prior_listing = session_ls_listing(catalog, broker_grant.universe_carry_from)
    return _listed_snapshot(
        prior,
        broker_grant=broker_grant,
        kis=kis[0],
        ls=ls[0],
        prior_ls=prior_listing[0] if prior_listing is not None else None,
    )


def listing_comparison(
    krx: OrdinaryUniverseSnapshot,
    *,
    kis: Mapping[str, KisListingRow],
    ls: Mapping[str, Mapping[str, Any]],
) -> dict[str, object]:
    """Informational diff of the KRX master page against the listing-derived universe of the same session."""
    listed = set(ls) & set(kis)
    krx_by = {str(row["ticker"]): row for row in krx.rows.iter_rows(named=True)}
    only_krx = sorted(set(krx_by) - listed)
    only_listing = sorted(listed - set(krx_by))
    eligible_diff = sorted(
        ticker
        for ticker in set(krx_by) & listed
        if _new_verdict(kis[ticker], ls[ticker], session=krx.session)["eligible"] != krx_by[ticker]["eligible"]
    )
    return {
        "listing_only_krx": len(only_krx),
        "listing_only_broker": len(only_listing),
        "eligible_diff": len(eligible_diff),
        "samples": {
            "listing_only_krx": only_krx[:_SAMPLE_LIMIT],
            "listing_only_broker": only_listing[:_SAMPLE_LIMIT],
            "eligible_diff": eligible_diff[:_SAMPLE_LIMIT],
        },
    }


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
        if grant.listing_digest:
            snap = _listing_carried_snapshot(catalog, prior, broker_grant=grant)
        else:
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
