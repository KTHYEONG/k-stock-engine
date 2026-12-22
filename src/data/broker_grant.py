"""Grant-gated broker fallback for one KRX session that has no SUCCESS receipt.

A grant file is written by the broker-fallback gate (part 3c) and is the only provenance input the Silver
builders read. Without a grant every builder runs its KRX-only path unchanged.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from src.data.broker_seal_eligibility import BrokerSealPolicy

from src.core.digest import dataset_digest
from src.core.pit import PITDataError
from src.data.evidence_sources import DBSEC_SERIES_CHART_SOURCE, KRX_DAILY_MARKET_SOURCE
from src.data.payload_store import read_payload
from src.data.receipt_catalog import EvidenceStatus, ReceiptCatalog, ReceiptIndexEntry

__all__ = [
    "GRANT_DIR",
    "BrokerGrant",
    "active_grant_chain",
    "broker_price",
    "broker_series_prices",
    "broker_whole_int",
    "fallback_session",
    "fallback_sessions",
    "grant_digest",
    "load_active_grant",
    "load_active_grants",
    "with_grant_input",
    "with_grants_input",
    "write_broker_grant",
]

GRANT_DIR: Final = "broker_shadow/grants"


@dataclass(frozen=True, slots=True)
class BrokerGrant:
    session: date
    panel_path: str
    panel_sha256: str
    series_content_hash: str
    universe_carry_from: date
    created_at: str
    listing_digest: str = ""


def _grant_path(state_root: Path, session: date) -> Path:
    return Path(state_root) / GRANT_DIR / f"session={session.isoformat()}.json"


def _encode(grant: BrokerGrant) -> str:
    document = {
        "session": grant.session.isoformat(),
        "panel_path": grant.panel_path,
        "panel_sha256": grant.panel_sha256,
        "series_content_hash": grant.series_content_hash,
        "universe_carry_from": grant.universe_carry_from.isoformat(),
        "created_at": grant.created_at,
    }
    if grant.listing_digest:
        document["listing_digest"] = grant.listing_digest
    return json.dumps(document, ensure_ascii=False, sort_keys=True) + "\n"


def _decode(raw: str, *, source: str) -> BrokerGrant:
    try:
        document = json.loads(raw)
    except ValueError as exc:
        raise PITDataError(f"broker grant is not valid JSON: {source}") from exc
    if not isinstance(document, Mapping):
        raise PITDataError(f"broker grant root must be an object: {source}")
    try:
        grant = BrokerGrant(
            session=date.fromisoformat(str(document["session"])),
            panel_path=str(document["panel_path"]),
            panel_sha256=str(document["panel_sha256"]),
            series_content_hash=str(document["series_content_hash"]),
            universe_carry_from=date.fromisoformat(str(document["universe_carry_from"])),
            created_at=str(document["created_at"]),
            listing_digest=str(document.get("listing_digest", "")),
        )
    except (KeyError, ValueError) as exc:
        raise PITDataError(f"broker grant is malformed: {source}") from exc
    if grant.universe_carry_from >= grant.session:
        raise PITDataError(f"broker grant carries from a non-prior session: {source}")
    return grant


def write_broker_grant(grant: BrokerGrant, *, state_root: Path) -> Path:
    """Atomically create the grant file of one session; an existing grant is never replaced."""
    target = _grant_path(state_root, grant.session)
    if target.exists():
        raise PITDataError(f"broker grant already exists for {grant.session.isoformat()}")
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(_encode(grant))
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def grant_digest(grant: BrokerGrant | None) -> str:
    """Identity component of a grant; empty when no grant applies."""
    if grant is None:
        return ""
    material = grant.panel_sha256 + grant.series_content_hash + grant.universe_carry_from.isoformat()
    if grant.listing_digest:
        material += grant.listing_digest
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _krx_resolved(entry: ReceiptIndexEntry | None) -> bool:
    return entry is not None and entry.status is EvidenceStatus.SUCCESS


def fallback_session(
    grant: BrokerGrant | None, *, calendar: Collection[date], entries: Mapping[str, ReceiptIndexEntry]
) -> date | None:
    """The grant session when it is certified in the calendar and has no SUCCESS receipt; a SUCCESS always wins."""
    if grant is None or grant.session not in calendar:
        return None
    return None if _krx_resolved(entries.get(grant.session.isoformat())) else grant.session


def fallback_sessions(
    grants: Sequence[BrokerGrant], *, calendar: Collection[date], entries: Mapping[str, ReceiptIndexEntry]
) -> dict[date, BrokerGrant]:
    """Map every certified calendar session lacking a SUCCESS receipt to its broker grant."""
    resolved: dict[date, BrokerGrant] = {}
    for grant in sorted(grants, key=lambda item: item.session):
        day = fallback_session(grant, calendar=calendar, entries=entries)
        if day is not None:
            resolved[day] = grant
    return resolved


def with_grant_input(inputs: Mapping[str, str], broker_grant: BrokerGrant | None) -> dict[str, str]:
    """Dataset identity inputs plus the grant key, which exists only while a grant is active."""
    merged = dict(inputs)
    if broker_grant is not None:
        merged["broker_grant"] = dataset_digest([grant_digest(broker_grant)])
    return merged


def with_grants_input(inputs: Mapping[str, str], broker_grants: Sequence[BrokerGrant]) -> dict[str, str]:
    """Dataset identity inputs for zero, one, or many active grants (byte-identical for 0 or 1)."""
    ordered = tuple(sorted(broker_grants, key=lambda item: item.session))
    if not ordered:
        return dict(inputs)
    if len(ordered) == 1:
        return with_grant_input(inputs, ordered[0])
    merged = dict(inputs)
    merged["broker_grant"] = dataset_digest([grant_digest(grant) for grant in ordered])
    return merged


def load_active_grants(*, state_root: Path, catalog: ReceiptCatalog) -> tuple[BrokerGrant, ...]:
    """Return every grant whose session has no SUCCESS KRX daily-market receipt, sorted ascending."""
    directory = Path(state_root) / GRANT_DIR
    if not directory.is_dir():
        return ()
    grants: list[BrokerGrant] = []
    for path in sorted(directory.glob("session=*.json")):
        try:
            raw = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise PITDataError(f"broker grant is unreadable: {path.name}") from exc
        grants.append(_decode(raw, source=path.name))
    if not grants:
        return ()
    entries = catalog.latest(
        source=KRX_DAILY_MARKET_SOURCE,
        natural_keys={grant.session.isoformat() for grant in grants},
    )
    active = [grant for grant in grants if not _krx_resolved(entries.get(grant.session.isoformat()))]
    return tuple(sorted(active, key=lambda item: item.session))


def load_active_grant(*, state_root: Path, catalog: ReceiptCatalog) -> BrokerGrant | None:
    """Return the one grant whose session has no SUCCESS KRX daily-market receipt, or None."""
    active = load_active_grants(state_root=state_root, catalog=catalog)
    if not active:
        return None
    if len(active) > 1:
        raise PITDataError("multiple unresolved broker grants")
    return active[0]


def active_grant_chain(
    *, state_root: Path, catalog: ReceiptCatalog, policy: BrokerSealPolicy | None, today: date
) -> tuple[BrokerGrant, ...]:
    """Resolve active grants: full sorted chain in broker-primary mode, strict single-grant before cutover."""
    from src.data.broker_seal_eligibility import is_broker_primary

    if policy is not None and is_broker_primary(policy, today):
        return load_active_grants(state_root=state_root, catalog=catalog)
    grant = load_active_grant(state_root=state_root, catalog=catalog)
    return (grant,) if grant is not None else ()


def broker_series_prices(catalog: ReceiptCatalog, *, grant: BrokerGrant) -> Mapping[str, Mapping[str, Any]]:
    """Rows of the DB series page of the grant session keyed by code, hash-verified against the grant."""
    iso = grant.session.isoformat()
    entry = catalog.latest(source=DBSEC_SERIES_CHART_SOURCE, natural_keys={iso}).get(iso)
    if entry is None or entry.status is not EvidenceStatus.SUCCESS:
        raise PITDataError(f"broker series page is missing for {iso}")
    if entry.content_hash != grant.series_content_hash:
        raise PITDataError(f"broker series page hash conflicts with grant for {iso}")
    try:
        raw = read_payload(Path(entry.payload_path))
    except (OSError, PITDataError) as exc:
        raise PITDataError(f"broker series payload is unreadable for {iso}") from exc
    if hashlib.sha256(raw).hexdigest() != entry.content_hash:
        raise PITDataError(f"broker series payload hash mismatch for {iso}")
    try:
        document = json.loads(raw)
    except ValueError as exc:
        raise PITDataError(f"broker series payload is not valid JSON for {iso}") from exc
    rows = document.get("rows") if isinstance(document, Mapping) else None
    if not isinstance(rows, list):
        raise PITDataError(f"broker series payload carries no rows list for {iso}")
    prices: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if isinstance(row, Mapping) and isinstance(row.get("code"), str):
            prices.setdefault(str(row["code"]), row)
    return prices


def broker_whole_int(value: Decimal, *, session: date) -> int:
    """A broker price used as an integer KRW field must be whole."""
    if value != value.to_integral_value():
        raise PITDataError(f"broker series price is non-integral for {session.isoformat()}")
    return int(value)


def broker_price(prices: Mapping[str, Mapping[str, Any]], code: str, *, session: date) -> Decimal:
    """Positive finite ``Prpr`` of one code; a missing or malformed price fails closed."""
    row = prices.get(code)
    if row is None:
        raise PITDataError(f"broker series row is missing for {code} on {session.isoformat()}")
    raw = row.get("Prpr")
    if isinstance(raw, bool) or raw is None:
        raise PITDataError(f"broker series price is invalid for {code} on {session.isoformat()}")
    try:
        value = Decimal(str(raw).replace(",", "").strip())
    except InvalidOperation as exc:
        raise PITDataError(f"broker series price is invalid for {code} on {session.isoformat()}") from exc
    if not value.is_finite() or value <= 0:
        raise PITDataError(f"broker series price is invalid for {code} on {session.isoformat()}")
    return value
