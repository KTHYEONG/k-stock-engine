"""Broker grant store: write-once grant files, active-grant resolution, digest identity and price parsing."""

from __future__ import annotations

import hashlib
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from src.core.pit import PITDataError
from src.data.broker_grant import (
    GRANT_DIR,
    BrokerGrant,
    broker_price,
    grant_digest,
    load_active_grant,
    write_broker_grant,
)
from src.data.receipt_catalog import EvidenceStatus, ReceiptCatalog, ReceiptIndexEntry
from tests.fixtures import seed_receipts

DAY1 = date(2026, 3, 4)
DAY2 = date(2026, 3, 5)
DAY3 = date(2026, 3, 6)


def _grant(session: date = DAY2, **overrides: object) -> BrokerGrant:
    values: dict[str, object] = {
        "session": session,
        "panel_path": "/state/broker_shadow/daily_market/session=2026-03-05/part.parquet",
        "panel_sha256": "a" * 64,
        "series_content_hash": "b" * 64,
        "universe_carry_from": DAY1,
        "created_at": "2026-03-05T16:00:00+09:00",
    }
    values.update(overrides)
    return BrokerGrant(**values)  # type: ignore[arg-type]


def _krx_success(tmp_path: Path, session: date) -> None:
    payload = tmp_path / "bronze" / "pages" / f"{session.isoformat()}.json"
    payload.parent.mkdir(parents=True, exist_ok=True)
    payload.write_bytes(b"{}")
    seed_receipts(
        ReceiptCatalog(tmp_path / "bronze" / "catalog"),
        [
            ReceiptIndexEntry(
                source="krx_daily_market",
                natural_key=session.isoformat(),
                as_of=session,
                fiscal_period=None,
                status=EvidenceStatus.SUCCESS,
                content_hash=hashlib.sha256(b"{}").hexdigest(),
                retrieved_at=datetime(2026, 3, 7, tzinfo=UTC),
                payload_path=payload,
            )
        ],
    )


def _catalog(tmp_path: Path) -> ReceiptCatalog:
    return ReceiptCatalog(tmp_path / "bronze" / "catalog")


def test_write_creates_grant_and_refuses_overwrite(tmp_path: Path) -> None:
    state = tmp_path / "state"
    path = write_broker_grant(_grant(), state_root=state)
    assert path.parent == state / GRANT_DIR
    assert load_active_grant(state_root=state, catalog=_catalog(tmp_path)) == _grant()
    with pytest.raises(PITDataError, match="already exists"):
        write_broker_grant(_grant(panel_sha256="c" * 64), state_root=state)
    assert load_active_grant(state_root=state, catalog=_catalog(tmp_path)) == _grant()


def test_no_grant_directory_resolves_to_none(tmp_path: Path) -> None:
    assert load_active_grant(state_root=tmp_path / "state", catalog=_catalog(tmp_path)) is None


def test_krx_success_resolves_grant(tmp_path: Path) -> None:
    state = tmp_path / "state"
    write_broker_grant(_grant(), state_root=state)
    _krx_success(tmp_path, DAY2)
    assert load_active_grant(state_root=state, catalog=_catalog(tmp_path)) is None


def test_two_unresolved_grants_fail_closed(tmp_path: Path) -> None:
    state = tmp_path / "state"
    write_broker_grant(_grant(DAY2), state_root=state)
    write_broker_grant(_grant(DAY3, universe_carry_from=DAY2), state_root=state)
    with pytest.raises(PITDataError, match="multiple unresolved broker grants"):
        load_active_grant(state_root=state, catalog=_catalog(tmp_path))


def test_resolved_grant_leaves_the_other_active(tmp_path: Path) -> None:
    state = tmp_path / "state"
    write_broker_grant(_grant(DAY2), state_root=state)
    write_broker_grant(_grant(DAY3, universe_carry_from=DAY2), state_root=state)
    _krx_success(tmp_path, DAY2)
    active = load_active_grant(state_root=state, catalog=_catalog(tmp_path))
    assert active is not None
    assert active.session == DAY3


@pytest.mark.parametrize(
    "document",
    [
        "{not json",
        "[]",
        '{"session": "2026-03-05"}',
        '{"session": "2026-03-05", "panel_path": "p", "panel_sha256": "a", '
        '"series_content_hash": "b", "universe_carry_from": "2026-03-05", "created_at": "t"}',
    ],
)
def test_corrupt_grant_fails_closed(tmp_path: Path, document: str) -> None:
    state = tmp_path / "state"
    directory = state / GRANT_DIR
    directory.mkdir(parents=True)
    (directory / "session=2026-03-05.json").write_text(document, encoding="utf-8")
    with pytest.raises(PITDataError):
        load_active_grant(state_root=state, catalog=_catalog(tmp_path))


def test_digest_is_empty_without_grant_and_tracks_grant_content() -> None:
    assert grant_digest(None) == ""
    base = grant_digest(_grant())
    assert base == grant_digest(_grant())
    assert len(base) == 64
    assert grant_digest(_grant(series_content_hash="c" * 64)) != base
    assert grant_digest(_grant(panel_sha256="c" * 64)) != base
    assert grant_digest(_grant(universe_carry_from=DAY3)) != base


@pytest.mark.parametrize(
    ("price", "expected"),
    [("776.22", Decimal("776.22")), ("1,250", Decimal("1250")), (5000, Decimal("5000"))],
)
def test_broker_price_parses_positive_finite_values(price: object, expected: Decimal) -> None:
    assert broker_price({"X": {"Prpr": price}}, "X", session=DAY2) == expected


@pytest.mark.parametrize("row", [{}, {"Prpr": None}, {"Prpr": "0"}, {"Prpr": "NaN"}, {"Prpr": "abc"}, {"Prpr": True}])
def test_broker_price_fails_closed_on_invalid_values(row: dict[str, object]) -> None:
    with pytest.raises(PITDataError):
        broker_price({"X": row}, "X", session=DAY2)


def test_broker_price_fails_closed_on_missing_code() -> None:
    with pytest.raises(PITDataError, match="missing"):
        broker_price({}, "X", session=DAY2)


def test_unreadable_grant_entry_fails_closed(tmp_path: Path) -> None:
    state = tmp_path / "state"
    (state / GRANT_DIR / "session=2026-03-05.json").mkdir(parents=True)
    with pytest.raises(PITDataError, match="unreadable"):
        load_active_grant(state_root=state, catalog=_catalog(tmp_path))


def test_grant_directory_without_grants_resolves_to_none(tmp_path: Path) -> None:
    (tmp_path / "state" / GRANT_DIR).mkdir(parents=True)
    assert load_active_grant(state_root=tmp_path / "state", catalog=_catalog(tmp_path)) is None


def _series_grant(tmp_path: Path, raw: bytes, *, seed: bool = True) -> BrokerGrant:
    from src.data.evidence_sources import DBSEC_SERIES_CHART_SOURCE

    digest = hashlib.sha256(raw).hexdigest()
    payload = tmp_path / "bronze" / "pages" / "series.json"
    payload.parent.mkdir(parents=True, exist_ok=True)
    payload.write_bytes(raw)
    if seed:
        seed_receipts(
            _catalog(tmp_path),
            [
                ReceiptIndexEntry(
                    source=DBSEC_SERIES_CHART_SOURCE,
                    natural_key=DAY2.isoformat(),
                    as_of=DAY2,
                    fiscal_period=None,
                    status=EvidenceStatus.SUCCESS,
                    content_hash=digest,
                    retrieved_at=datetime(2026, 3, 7, tzinfo=UTC),
                    payload_path=payload,
                )
            ],
        )
    return _grant(series_content_hash=digest)


def test_broker_series_prices_read_the_verified_page(tmp_path: Path) -> None:
    from src.data.broker_grant import broker_series_prices

    grant = _series_grant(tmp_path, b'{"rows": [{"code": "251340", "Prpr": "5000"}]}')
    assert broker_series_prices(_catalog(tmp_path), grant=grant)["251340"]["Prpr"] == "5000"


@pytest.mark.parametrize(
    ("raw", "mutate", "message"),
    [
        (b'{"rows": []}', "missing", "series page is missing"),
        (b'{"rows": []}', "unreadable", "unreadable"),
        (b'{"rows": []}', "tamper", "hash mismatch"),
        (b"{not json", None, "not valid JSON"),
        (b'{"other": 1}', None, "no rows list"),
    ],
)
def test_broker_series_prices_fail_closed(tmp_path: Path, raw: bytes, mutate: str | None, message: str) -> None:
    from src.data.broker_grant import broker_series_prices

    grant = _series_grant(tmp_path, raw, seed=mutate != "missing")
    if mutate == "unreadable":
        (tmp_path / "bronze" / "pages" / "series.json").unlink()
    if mutate == "tamper":
        (tmp_path / "bronze" / "pages" / "series.json").write_bytes(b"{}")
    with pytest.raises(PITDataError, match=message):
        broker_series_prices(_catalog(tmp_path), grant=grant)
