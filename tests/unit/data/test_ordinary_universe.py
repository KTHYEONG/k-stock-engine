"""Ordinary-universe identity and publication tests."""
from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest

from src.core.pit import BronzeReceipt, EvidenceKind, PITDataError
from src.core.time import KRX_TZ
from src.data.datasets import load_manifest, verify_dataset
from src.data.ordinary_universe import (
    REVISION,
    classify_krx_master_row,
    ordinary_universe_snapshot,
    write_ordinary_universe_silver,
)
from tests.fixtures import seed_receipts


def _snapshot(tmp_path: Path, session: date):
    (tmp_path / "catalog").mkdir(parents=True, exist_ok=True)
    payload = {
        "as_of": session.isoformat(),
        "records": [{
            "ISU_SRT_CD": "005930",
            "ISU_CD": "KR7005930003",
            "KIND_STKCERT_TP_NM": "보통주",
            "SECUGRP_NM": "주권",
            "MKT_TP_NM": "KOSPI",
            "SECT_TP_NM": "",
        }],
    }
    payload_path = tmp_path / "payload.json"
    payload_path.parent.mkdir(parents=True, exist_ok=True)
    payload_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    raw = payload_path.read_bytes()
    receipt = BronzeReceipt(
        kind=EvidenceKind.SECURITY_MASTER,
        content_hash=__import__("hashlib").sha256(raw).hexdigest(),
        source_path=f"KRX:historical-master:{session.isoformat()}",
        retrieved_at=datetime(session.year, session.month, session.day, tzinfo=UTC),
        ingested_at=datetime(session.year, session.month, session.day, tzinfo=UTC),
        payload_path=payload_path,
        metadata_path=tmp_path / "receipt.json",
    )
    return ordinary_universe_snapshot(receipt)


def test_ordinary_universe_is_v2_and_identity_scoped_to_sessions(tmp_path: Path) -> None:
    first_snapshot = _snapshot(tmp_path / "first", date(2024, 1, 2))
    second_snapshot = _snapshot(tmp_path / "second", date(2024, 1, 3))
    first = write_ordinary_universe_silver([first_snapshot], root=tmp_path / "silver")
    repeated = write_ordinary_universe_silver([first_snapshot], root=tmp_path / "silver")
    second = write_ordinary_universe_silver([second_snapshot], root=tmp_path / "silver")

    assert first == repeated
    assert first.name != second.name
    assert load_manifest(first).kind == "ordinary_universe"
    assert load_manifest(first).layer.value == "silver"
    assert load_manifest(first).policy_version == REVISION == "krx-ordinary-equity-v2"
    assert verify_dataset(first, known_ids=lambda _dataset_id: True).passed
    frame = pl.read_parquet(first / "session=2024-01-02/part.parquet")
    assert frame["instrument_id"].to_list() == ["KRX:005930"]


def test_ordinary_universe_loader_boundaries_and_catalog_publication(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "catalog").mkdir(parents=True, exist_ok=True)
    import hashlib

    import pytest

    from src.data.receipt_catalog import EvidenceStatus, ReceiptCatalog, ReceiptIndexEntry
    from src.data.ordinary_universe import (
        BronzeReceipt,
        EvidenceKind,
        PITDataError,
        build_ordinary_universe,
        catalog_master_receipts,
        catalog_master_sessions,
        materialize_ordinary_universe_from_catalog,
        ordinary_universe_snapshot,
        write_ordinary_universe_silver,
    )

    missing = BronzeReceipt(
        kind=EvidenceKind.SECURITY_MASTER,
        content_hash="a" * 64,
        source_path="KRX:historical-master:2024-01-02",
        retrieved_at=datetime(2024, 1, 2, tzinfo=UTC),
        ingested_at=datetime(2024, 1, 2, tzinfo=UTC),
        payload_path=tmp_path / "missing.json",
        metadata_path=tmp_path / "receipt.json",
    )
    with pytest.raises(PITDataError, match="unreadable"):
        ordinary_universe_snapshot(missing)

    bad_listing_root = tmp_path / "bad-listing"
    bad_listing_root.mkdir()
    payload = {
        "as_of": "2024-01-02",
        "records": [{
            "ISU_SRT_CD": "005930", "ISU_CD": "KR7005930003",
            "KIND_STKCERT_TP_NM": "보통주", "SECUGRP_NM": "주권", "MKT_TP_NM": "KOSPI",
            "LIST_DD": "not-a-date",
        }],
    }
    payload_path = bad_listing_root / "payload.json"
    raw = json.dumps(payload, ensure_ascii=False).encode()
    payload_path.write_bytes(raw)
    bad_listing = BronzeReceipt(
        kind=EvidenceKind.SECURITY_MASTER,
        content_hash=hashlib.sha256(raw).hexdigest(),
        source_path="KRX:historical-master:2024-01-02",
        retrieved_at=datetime(2024, 1, 2, tzinfo=UTC),
        ingested_at=datetime(2024, 1, 2, tzinfo=UTC),
        payload_path=payload_path,
        metadata_path=bad_listing_root / "receipt.json",
    )
    with pytest.raises(PITDataError, match="listing date"):
        ordinary_universe_snapshot(bad_listing)

    with pytest.raises(PITDataError, match="dated snapshots"):
        write_ordinary_universe_silver([], root=tmp_path / "silver")
    snapshot = _snapshot(tmp_path / "ordered", date(2024, 1, 2))
    with pytest.raises(PITDataError, match="ascending"):
        write_ordinary_universe_silver([snapshot, snapshot], root=tmp_path / "silver")

    catalog_root = tmp_path / "catalog"
    catalog_bronze = tmp_path / "catalog-bronze"
    catalog_payload = catalog_bronze / "security_master" / ("d" * 64) / "payload.json"
    catalog_payload.parent.mkdir(parents=True)
    catalog_raw = json.dumps({
        "as_of": "2024-01-02",
        "records": [{
            "ISU_SRT_CD": "005930", "ISU_CD": "KR7005930003",
            "KIND_STKCERT_TP_NM": "보통주", "SECUGRP_NM": "주권", "MKT_TP_NM": "KOSPI",
        }],
    }, ensure_ascii=False).encode()
    catalog_payload.write_bytes(catalog_raw)
    catalog = ReceiptCatalog(catalog_root)
    seed_receipts(
        catalog,
        [
            ReceiptIndexEntry(
                source="krx_security_master", natural_key="2024-01-02", as_of=date(2024, 1, 2),
                fiscal_period=None, status=EvidenceStatus.SUCCESS,
                content_hash=hashlib.sha256(catalog_raw).hexdigest(),
                retrieved_at=datetime(2024, 1, 2, tzinfo=UTC), payload_path=catalog_payload,
            )
        ],
    )
    assert catalog_master_sessions(catalog) == (date(2024, 1, 2),)
    assert catalog_master_receipts(catalog, sessions=(date(2024, 1, 2),))[0].payload_path == catalog_payload
    result = materialize_ordinary_universe_from_catalog(
        catalog=catalog, sessions=(date(2024, 1, 2),), silver_root=tmp_path / "silver-catalog"
    )
    assert result.is_dir()

    class _SingleEntryCatalog:
        def __init__(self, entry):
            self.entry = entry

        def latest(self, **_kwargs):
            return {"2024-01-02": self.entry}

    missing_entry = ReceiptIndexEntry(
        source="krx_security_master", natural_key="2024-01-02", as_of=date(2024, 1, 2),
        fiscal_period=None, status=EvidenceStatus.SUCCESS, content_hash="e" * 64,
        retrieved_at=datetime(2024, 1, 2, tzinfo=UTC), payload_path=tmp_path / "missing-payload.json",
    )
    resolved_missing = catalog_master_receipts(_SingleEntryCatalog(missing_entry), sessions=(date(2024, 1, 2),))
    assert resolved_missing[0].content_hash == "e" * 64
    with pytest.raises(PITDataError, match="unreadable"):
        ordinary_universe_snapshot(resolved_missing[0])

    mismatch_entry = ReceiptIndexEntry(
        source="krx_security_master", natural_key="2024-01-02", as_of=date(2024, 1, 2),
        fiscal_period=None, status=EvidenceStatus.SUCCESS, content_hash="e" * 64,
        retrieved_at=datetime(2024, 1, 2, tzinfo=UTC), payload_path=catalog_payload,
    )
    resolved_mismatch = catalog_master_receipts(_SingleEntryCatalog(mismatch_entry), sessions=(date(2024, 1, 2),))
    assert resolved_mismatch[0].content_hash == "e" * 64
    with pytest.raises(PITDataError, match="hash mismatch"):
        ordinary_universe_snapshot(resolved_mismatch[0])

    original_read_bytes = Path.read_bytes

    def fail_catalog_read(path: Path) -> bytes:
        if path == catalog_payload:
            raise OSError("closed")
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", fail_catalog_read)
    valid_entry = ReceiptIndexEntry(
        source="krx_security_master", natural_key="2024-01-02", as_of=date(2024, 1, 2),
        fiscal_period=None, status=EvidenceStatus.SUCCESS, content_hash=hashlib.sha256(catalog_raw).hexdigest(),
        retrieved_at=datetime(2024, 1, 2, tzinfo=UTC), payload_path=catalog_payload,
    )
    with pytest.raises(PITDataError, match="unreadable"):
        ordinary_universe_snapshot(
            catalog_master_receipts(_SingleEntryCatalog(valid_entry), sessions=(date(2024, 1, 2),))[0]
        )
    monkeypatch.undo()

    with pytest.raises(PITDataError, match="requires requested sessions"):
        build_ordinary_universe([], sessions=())
    with pytest.raises(PITDataError, match="no certified"):
        catalog_master_sessions(ReceiptCatalog(tmp_path / "empty-catalog"))


def test_catalog_master_sessions_exclude_exchange_confirmed_closures(tmp_path) -> None:
    """A master snapshot exists on holidays; KRX's empty daily answer proves the closure."""
    import hashlib

    from src.data.ordinary_universe import catalog_master_sessions
    from src.data.receipt_catalog import EvidenceStatus, ReceiptCatalog, ReceiptIndexEntry

    root = tmp_path / "bronze"
    payload = root / "payload.json"
    payload.parent.mkdir(parents=True)
    payload.write_bytes(b"{}")
    content_hash = hashlib.sha256(b"{}").hexdigest()

    def _entry(source: str, day: date, status: EvidenceStatus) -> ReceiptIndexEntry:
        return ReceiptIndexEntry(
            source=source, natural_key=day.isoformat(), as_of=day, fiscal_period=None, status=status,
            content_hash=content_hash, retrieved_at=datetime(2026, 9, 26, tzinfo=UTC), payload_path=payload,
        )

    catalog = ReceiptCatalog(root / "catalog")
    seed_receipts(
        catalog,
        [
            _entry("krx_security_master", date(2026, 6, 2), EvidenceStatus.SUCCESS),
            _entry("krx_security_master", date(2026, 6, 3), EvidenceStatus.SUCCESS),
            _entry("krx_daily_market", date(2026, 6, 2), EvidenceStatus.SUCCESS),
            _entry("krx_daily_market", date(2026, 6, 3), EvidenceStatus.EMPTY),
        ],
    )

    assert catalog_master_sessions(catalog) == (date(2026, 6, 2),)


def _publish_master(bronze_root: Path, session: date, *, retrieved_at: datetime, ticker: str = "005930") -> str:
    import hashlib
    import json

    from src.data.receipt_catalog import EvidenceStatus, ReceiptCatalog, ReceiptIndexEntry
    from tests.fixtures import seed_receipts

    raw = json.dumps({
        "as_of": session.isoformat(),
        "records": [{
            "ISU_SRT_CD": ticker, "ISU_CD": "KR7005930003",
            "KIND_STKCERT_TP_NM": "보통주", "SECUGRP_NM": "주권", "MKT_TP_NM": "KOSPI",
        }],
    }, ensure_ascii=False).encode()
    digest = hashlib.sha256(raw).hexdigest()
    payload_path = bronze_root / "security_master" / digest / "payload.json"
    payload_path.parent.mkdir(parents=True, exist_ok=True)
    payload_path.write_bytes(raw)
    seed_receipts(
        ReceiptCatalog(bronze_root / "catalog"),
        [ReceiptIndexEntry(
            source="krx_security_master", natural_key=session.isoformat(), as_of=session,
            fiscal_period=None, status=EvidenceStatus.SUCCESS, content_hash=digest,
            retrieved_at=retrieved_at, payload_path=payload_path,
        )],
    )
    return digest


def _universe_fingerprint(path: Path) -> object:
    import json

    manifest = load_manifest(path)
    return (
        manifest.dataset_id,
        tuple((partition.path, partition.sha256) for partition in manifest.partitions),
        json.dumps(manifest.details, sort_keys=True, default=str),
    )


def test_reuse_equals_full_rebuild(tmp_path: Path) -> None:
    from src.data.ordinary_universe import materialize_ordinary_universe_from_catalog
    from src.data.receipt_catalog import ReceiptCatalog

    bronze = tmp_path / "bronze"
    days = (date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4))
    for day in days:
        _publish_master(bronze, day, retrieved_at=datetime(2024, 1, 5, tzinfo=UTC))
    catalog = ReceiptCatalog(bronze / "catalog")
    first = materialize_ordinary_universe_from_catalog(
        catalog=catalog, sessions=days, silver_root=tmp_path / "silver-a"
    )
    _publish_master(bronze, date(2024, 1, 5), retrieved_at=datetime(2024, 1, 6, tzinfo=UTC))
    catalog = ReceiptCatalog(bronze / "catalog")
    sessions = (*days, date(2024, 1, 5))
    reused = materialize_ordinary_universe_from_catalog(
        catalog=catalog, sessions=sessions, silver_root=tmp_path / "silver-reuse", reuse_from=first
    )
    full = materialize_ordinary_universe_from_catalog(
        catalog=catalog, sessions=sessions, silver_root=tmp_path / "silver-full"
    )
    assert _universe_fingerprint(reused) == _universe_fingerprint(full)


def test_reused_sessions_read_no_payload(tmp_path: Path, monkeypatch) -> None:
    import src.data.ordinary_universe as universe_module
    from src.data.ordinary_universe import materialize_ordinary_universe_from_catalog
    from src.data.receipt_catalog import ReceiptCatalog

    bronze = tmp_path / "bronze"
    days = (date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4))
    digests = [(_publish_master(bronze, day, retrieved_at=datetime(2024, 1, 5, tzinfo=UTC))) for day in days]
    catalog = ReceiptCatalog(bronze / "catalog")
    first = materialize_ordinary_universe_from_catalog(
        catalog=catalog, sessions=days, silver_root=tmp_path / "silver-a"
    )
    _publish_master(bronze, date(2024, 1, 5), retrieved_at=datetime(2024, 1, 6, tzinfo=UTC))
    sessions = (*days, date(2024, 1, 5))
    full = materialize_ordinary_universe_from_catalog(
        catalog=ReceiptCatalog(bronze / "catalog"), sessions=sessions, silver_root=tmp_path / "silver-full"
    )
    for digest in digests:
        (bronze / "security_master" / digest / "payload.json").unlink()
    calls = 0
    real_read = universe_module.read_payload

    def _counted(path):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        return real_read(path)

    monkeypatch.setattr(universe_module, "read_payload", _counted)
    catalog = ReceiptCatalog(bronze / "catalog")
    rebuilt = materialize_ordinary_universe_from_catalog(
        catalog=catalog, sessions=sessions,
        silver_root=tmp_path / "silver-reuse", reuse_from=first,
    )
    assert calls == 1
    assert _universe_fingerprint(rebuilt) == _universe_fingerprint(full)


def test_changed_source_hash_is_rebuilt(tmp_path: Path, monkeypatch) -> None:
    import src.data.ordinary_universe as universe_module
    from src.data.ordinary_universe import materialize_ordinary_universe_from_catalog
    from src.data.receipt_catalog import ReceiptCatalog

    bronze = tmp_path / "bronze"
    days = (date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4))
    for day in days:
        _publish_master(bronze, day, retrieved_at=datetime(2024, 1, 5, tzinfo=UTC))
    catalog = ReceiptCatalog(bronze / "catalog")
    first = materialize_ordinary_universe_from_catalog(
        catalog=catalog, sessions=days, silver_root=tmp_path / "silver-a"
    )
    _publish_master(bronze, date(2024, 1, 3), retrieved_at=datetime(2024, 1, 6, tzinfo=UTC), ticker="000660")
    calls = 0
    real_read = universe_module.read_payload

    def _counted(path):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        return real_read(path)

    monkeypatch.setattr(universe_module, "read_payload", _counted)
    catalog = ReceiptCatalog(bronze / "catalog")
    reused = materialize_ordinary_universe_from_catalog(
        catalog=catalog, sessions=days, silver_root=tmp_path / "silver-reuse", reuse_from=first
    )
    assert calls == 1
    full = materialize_ordinary_universe_from_catalog(
        catalog=catalog, sessions=days, silver_root=tmp_path / "silver-full"
    )
    assert _universe_fingerprint(reused) == _universe_fingerprint(full)


def test_corrupt_prior_partition_is_not_trusted(tmp_path: Path) -> None:
    from src.data.ordinary_universe import materialize_ordinary_universe_from_catalog
    from src.data.receipt_catalog import ReceiptCatalog

    bronze = tmp_path / "bronze"
    days = (date(2024, 1, 2), date(2024, 1, 3))
    for day in days:
        _publish_master(bronze, day, retrieved_at=datetime(2024, 1, 5, tzinfo=UTC))
    catalog = ReceiptCatalog(bronze / "catalog")
    first = materialize_ordinary_universe_from_catalog(
        catalog=catalog, sessions=days, silver_root=tmp_path / "silver-a"
    )
    with (first / "session=2024-01-02" / "part.parquet").open("ab") as handle:
        handle.write(b"\x00" * 64)
    reused = materialize_ordinary_universe_from_catalog(
        catalog=catalog, sessions=days, silver_root=tmp_path / "silver-reuse", reuse_from=first
    )
    full = materialize_ordinary_universe_from_catalog(
        catalog=catalog, sessions=days, silver_root=tmp_path / "silver-full"
    )
    assert _universe_fingerprint(reused) == _universe_fingerprint(full)


def test_packed_bronze_builds_identical_universe(tmp_path: Path) -> None:
    from src.data.ordinary_universe import materialize_ordinary_universe_from_catalog
    from src.data.payload_store import pack_loose
    from src.data.receipt_catalog import ReceiptCatalog

    bronze = tmp_path / "bronze"
    days = (date(2024, 1, 2), date(2024, 1, 3))
    for day in days:
        _publish_master(bronze, day, retrieved_at=datetime(2024, 1, 5, tzinfo=UTC))
    catalog = ReceiptCatalog(bronze / "catalog")
    first = materialize_ordinary_universe_from_catalog(
        catalog=catalog, sessions=days, silver_root=tmp_path / "silver-a"
    )
    pack_loose(bronze, kinds=["security_master"], offsite_paths=None, remove=True)
    second = materialize_ordinary_universe_from_catalog(
        catalog=ReceiptCatalog(bronze / "catalog"), sessions=days, silver_root=tmp_path / "silver-b"
    )
    assert _universe_fingerprint(first) == _universe_fingerprint(second)


def test_stale_or_foreign_prior_dataset_falls_back_to_full_rebuild(tmp_path: Path) -> None:
    import json
    import shutil

    import polars as pl

    from src.data.datasets import DatasetIdentity, DatasetLayer, load_manifest, publish_dataset
    from src.data.ordinary_universe import REVISION, materialize_ordinary_universe_from_catalog
    from src.data.receipt_catalog import ReceiptCatalog

    bronze = tmp_path / "bronze"
    days = (date(2024, 1, 2), date(2024, 1, 3))
    for day in days:
        _publish_master(bronze, day, retrieved_at=datetime(2024, 1, 5, tzinfo=UTC))
    catalog = ReceiptCatalog(bronze / "catalog")
    first = materialize_ordinary_universe_from_catalog(
        catalog=catalog, sessions=days, silver_root=tmp_path / "silver-a"
    )
    expected = _universe_fingerprint(
        materialize_ordinary_universe_from_catalog(
            catalog=catalog, sessions=days, silver_root=tmp_path / "silver-full"
        )
    )

    foreign = publish_dataset(
        layer_root=tmp_path / "silver-foreign",
        identity=DatasetIdentity(
            kind="daily_market", layer=DatasetLayer.SILVER, policy_version="krx-daily-market-v1",
            inputs={}, params={},
        ),
        partitions={"part-00000.parquet": pl.DataFrame({"a": [1]})},
    ).path
    for reuse_from in (tmp_path / "missing-dir", foreign):
        rebuilt = materialize_ordinary_universe_from_catalog(
            catalog=catalog, sessions=days, silver_root=tmp_path / "silver-fallback", reuse_from=reuse_from
        )
        assert _universe_fingerprint(rebuilt) == expected

    for details in ({}, {"partitions": [{"session": "2024-01-02"}]}):
        variant = tmp_path / "silver-variant"
        if variant.exists():
            shutil.rmtree(variant)
        shutil.copytree(first, variant / first.name)
        manifest_path = variant / first.name / "manifest.json"
        manifest_path.write_text(
            json.dumps(
                {**json.loads(manifest_path.read_text(encoding="utf-8")), "details": details},
                indent=2, sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        rebuilt = materialize_ordinary_universe_from_catalog(
            catalog=catalog, sessions=days, silver_root=tmp_path / "silver-fallback",
            reuse_from=variant / first.name,
        )
        assert _universe_fingerprint(rebuilt) == expected
    partial = tmp_path / "silver-partial"
    if partial.exists():
        shutil.rmtree(partial)
    shutil.copytree(first, partial / first.name)
    partial_manifest = partial / first.name / "manifest.json"
    raw_manifest = json.loads(partial_manifest.read_text(encoding="utf-8"))
    raw_manifest["partitions"] = [
        item for item in raw_manifest["partitions"] if "2024-01-03" not in str(item.get("path"))
    ]
    raw_manifest["rows"] = sum(int(item["rows"]) for item in raw_manifest["partitions"])
    partial_manifest.write_text(json.dumps(raw_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    rebuilt = materialize_ordinary_universe_from_catalog(
        catalog=catalog, sessions=days, silver_root=tmp_path / "silver-fallback",
        reuse_from=partial / first.name,
    )
    assert _universe_fingerprint(rebuilt) == expected
    assert load_manifest(first).kind == "ordinary_universe"
    assert REVISION == "krx-ordinary-equity-v2"


def test_unreadable_prior_partition_falls_back_to_payload(tmp_path: Path, monkeypatch) -> None:
    import polars as pl

    from src.data.ordinary_universe import materialize_ordinary_universe_from_catalog
    from src.data.receipt_catalog import ReceiptCatalog

    bronze = tmp_path / "bronze"
    days = (date(2024, 1, 2), date(2024, 1, 3))
    for day in days:
        _publish_master(bronze, day, retrieved_at=datetime(2024, 1, 5, tzinfo=UTC))
    catalog = ReceiptCatalog(bronze / "catalog")
    first = materialize_ordinary_universe_from_catalog(
        catalog=catalog, sessions=days, silver_root=tmp_path / "silver-a"
    )
    real_read_parquet = pl.read_parquet

    def _flaky(path, *args, **kwargs):  # type: ignore[no-untyped-def]
        if str(path).endswith("session=2024-01-02/part.parquet"):
            raise OSError("transient read race")
        return real_read_parquet(path, *args, **kwargs)

    monkeypatch.setattr(pl, "read_parquet", _flaky)
    rebuilt = materialize_ordinary_universe_from_catalog(
        catalog=catalog, sessions=days, silver_root=tmp_path / "silver-reuse", reuse_from=first
    )
    monkeypatch.undo()
    assert _universe_fingerprint(rebuilt) == _universe_fingerprint(
        materialize_ordinary_universe_from_catalog(
            catalog=catalog, sessions=days, silver_root=tmp_path / "silver-full"
        )
    )


def _publish_master_records(bronze_root: Path, session: date, tickers: tuple[str, ...]) -> None:
    import hashlib

    from src.data.receipt_catalog import EvidenceStatus, ReceiptCatalog, ReceiptIndexEntry
    from tests.fixtures import seed_receipts

    records = [
        {
            "ISU_SRT_CD": ticker, "ISU_CD": f"KR7{ticker}003",
            "KIND_STKCERT_TP_NM": "보통주", "SECUGRP_NM": "주권", "MKT_TP_NM": "KOSPI",
        }
        for ticker in tickers
    ]
    raw = json.dumps({"as_of": session.isoformat(), "records": records}, ensure_ascii=False).encode()
    digest = hashlib.sha256(raw).hexdigest()
    payload_path = bronze_root / "security_master" / digest / "payload.json"
    payload_path.parent.mkdir(parents=True, exist_ok=True)
    payload_path.write_bytes(raw)
    seed_receipts(
        ReceiptCatalog(bronze_root / "catalog"),
        [ReceiptIndexEntry(
            source="krx_security_master", natural_key=session.isoformat(), as_of=session,
            fiscal_period=None, status=EvidenceStatus.SUCCESS, content_hash=digest,
            retrieved_at=datetime(2025, 12, 31, 12, 0, tzinfo=UTC), payload_path=payload_path,
        )],
    )


def test_broker_grant_carries_prior_universe_restricted_to_db_master(tmp_path: Path) -> None:
    """Grant session without a KRX master keeps prior eligible rows still on the DB master only."""
    import hashlib

    from src.data.broker_grant import BrokerGrant, grant_digest
    from src.data.ordinary_universe import materialize_ordinary_universe_from_catalog
    from src.data.receipt_catalog import EvidenceStatus, ReceiptCatalog, ReceiptIndexEntry
    from tests.fixtures import seed_receipts

    day1, day2 = date(2026, 3, 4), date(2026, 3, 5)
    bronze_root = tmp_path / "bronze"
    _publish_master_records(bronze_root, day1, ("005930", "000660"))
    db_raw = json.dumps({"rows": [
        {"Iscd": "005930", "MrktClsName": "KOSPI"},
        {"Iscd": "035720", "MrktClsName": "KOSPI"},
        {"Iscd": "000660", "MrktClsName": "KOSDAQ"},
    ]}).encode()
    db_path = bronze_root / "dbsec_master" / "payload.json"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.write_bytes(db_raw)
    seed_receipts(
        ReceiptCatalog(bronze_root / "catalog"),
        [ReceiptIndexEntry(
            source="dbsec_ticker_master", natural_key=day2.isoformat(), as_of=day2,
            fiscal_period=None, status=EvidenceStatus.SUCCESS,
            content_hash=hashlib.sha256(db_raw).hexdigest(),
            retrieved_at=datetime(2026, 3, 5, 9, 0, tzinfo=UTC), payload_path=db_path,
        )],
    )
    grant = BrokerGrant(
        session=day2, panel_path="unused", panel_sha256="a" * 64, series_content_hash="b" * 64,
        universe_carry_from=day1, created_at="2026-03-05T16:00:00+09:00",
    )
    result = materialize_ordinary_universe_from_catalog(
        catalog=ReceiptCatalog(bronze_root / "catalog"),
        sessions=(day1, day2),
        silver_root=tmp_path / "silver",
        broker_grant=grant,
        broker_market_names=("KOSPI",),
    )
    carried = pl.read_parquet(result / "session=2026-03-05" / "part.parquet")
    assert carried["ticker"].to_list() == ["005930"]
    assert carried["eligible"].to_list() == [True]
    assert carried["source_hash"].to_list() == [grant_digest(grant)]
    assert carried["session"].unique().to_list() == [day2]
    assert pl.read_parquet(result / "session=2026-03-04" / "part.parquet")["ticker"].to_list() == ["000660", "005930"]


def test_broker_grant_without_market_names_fails_closed(tmp_path: Path) -> None:
    from src.data.broker_grant import BrokerGrant
    from src.data.ordinary_universe import materialize_ordinary_universe_from_catalog
    from src.data.receipt_catalog import ReceiptCatalog

    day1, day2 = date(2026, 3, 4), date(2026, 3, 5)
    _publish_master_records(tmp_path / "bronze", day1, ("005930",))
    grant = BrokerGrant(
        session=day2, panel_path="unused", panel_sha256="a" * 64, series_content_hash="b" * 64,
        universe_carry_from=day1, created_at="2026-03-05T16:00:00+09:00",
    )
    with pytest.raises(PITDataError, match="market names"):
        materialize_ordinary_universe_from_catalog(
            catalog=ReceiptCatalog(tmp_path / "bronze" / "catalog"),
            sessions=(day1, day2),
            silver_root=tmp_path / "silver",
            broker_grant=grant,
        )


def _carry_grant(session: date, carry_from: date) -> object:
    from src.data.broker_grant import BrokerGrant

    return BrokerGrant(
        session=session, panel_path="unused", panel_sha256="a" * 64, series_content_hash="b" * 64,
        universe_carry_from=carry_from, created_at="2026-03-05T16:00:00+09:00",
    )


def _carry_setup(tmp_path: Path, *, db_mutation: str | None = None) -> tuple[Path, object]:
    import hashlib

    from src.data.receipt_catalog import EvidenceStatus, ReceiptCatalog, ReceiptIndexEntry
    from tests.fixtures import seed_receipts

    day1, day2 = date(2026, 3, 4), date(2026, 3, 5)
    bronze_root = tmp_path / "bronze"
    _publish_master_records(bronze_root, day1, ("005930",))
    if db_mutation == "no_master":
        return bronze_root, _carry_grant(day2, day1)
    db_raw = json.dumps({"rows": [{"Iscd": "005930", "MrktClsName": "KOSDAQ"}]}).encode()
    db_path = bronze_root / "dbsec_master" / "payload.json"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.write_bytes(db_raw)
    seed_receipts(
        ReceiptCatalog(bronze_root / "catalog"),
        [ReceiptIndexEntry(
            source="dbsec_ticker_master", natural_key=day2.isoformat(), as_of=day2,
            fiscal_period=None, status=EvidenceStatus.SUCCESS,
            content_hash=hashlib.sha256(db_raw).hexdigest(),
            retrieved_at=datetime(2026, 3, 5, 9, 0, tzinfo=UTC), payload_path=db_path,
        )],
    )
    if db_mutation == "unreadable":
        db_path.unlink()
    elif db_mutation == "tamper":
        db_path.write_bytes(b"{}")
    return bronze_root, _carry_grant(day2, day1)


@pytest.mark.parametrize(
    ("db_mutation", "market", "message"),
    [
        ("no_master", "KOSPI", "missing DB ticker master"),
        ("unreadable", "KOSPI", "unreadable"),
        ("tamper", "KOSPI", "hash mismatch"),
        (None, "KOSPI", "no equity rows"),
    ],
)
def test_broker_grant_universe_fails_closed_on_db_master(
    tmp_path: Path, db_mutation: str | None, market: str, message: str
) -> None:
    from src.data.ordinary_universe import materialize_ordinary_universe_from_catalog
    from src.data.receipt_catalog import ReceiptCatalog

    bronze_root, grant = _carry_setup(tmp_path, db_mutation=db_mutation)
    with pytest.raises(PITDataError, match=message):
        materialize_ordinary_universe_from_catalog(
            catalog=ReceiptCatalog(bronze_root / "catalog"),
            sessions=(date(2026, 3, 4), date(2026, 3, 5)),
            silver_root=tmp_path / "silver",
            broker_grant=grant,  # type: ignore[arg-type]
            broker_market_names=(market,),
        )


def test_broker_grant_outside_calendar_or_without_carry_source_fails_closed(tmp_path: Path) -> None:
    from src.data.ordinary_universe import materialize_ordinary_universe_from_catalog
    from src.data.receipt_catalog import ReceiptCatalog

    bronze_root, grant = _carry_setup(tmp_path)
    catalog = ReceiptCatalog(bronze_root / "catalog")
    with pytest.raises(PITDataError, match="outside the universe calendar"):
        materialize_ordinary_universe_from_catalog(
            catalog=catalog, sessions=(date(2026, 3, 4),), silver_root=tmp_path / "silver",
            broker_grant=grant, broker_market_names=("KOSPI",),  # type: ignore[arg-type]
        )
    stale = _carry_grant(date(2026, 3, 5), date(2026, 3, 3))
    with pytest.raises(PITDataError, match="carry-from"):
        materialize_ordinary_universe_from_catalog(
            catalog=catalog, sessions=(date(2026, 3, 4), date(2026, 3, 5)), silver_root=tmp_path / "silver",
            broker_grant=stale, broker_market_names=("KOSPI",),  # type: ignore[arg-type]
        )


def _publish_listing_master(bronze_root: Path, session: date, records: list[dict]) -> None:
    import hashlib

    from src.data.receipt_catalog import EvidenceStatus, ReceiptCatalog, ReceiptIndexEntry
    from tests.fixtures import seed_receipts

    raw = json.dumps({"as_of": session.isoformat(), "records": records}, ensure_ascii=False).encode()
    digest = hashlib.sha256(raw).hexdigest()
    payload_path = bronze_root / "security_master" / digest / "payload.json"
    payload_path.parent.mkdir(parents=True, exist_ok=True)
    payload_path.write_bytes(raw)
    seed_receipts(
        ReceiptCatalog(bronze_root / "catalog"),
        [ReceiptIndexEntry(
            source="krx_security_master", natural_key=session.isoformat(), as_of=session,
            fiscal_period=None, status=EvidenceStatus.SUCCESS, content_hash=digest,
            retrieved_at=datetime(session.year, session.month, session.day, 12, 0, tzinfo=UTC),
            payload_path=payload_path,
        )],
    )


def _krx_record(ticker: str, name: str) -> dict:
    return {
        "ISU_SRT_CD": ticker, "ISU_CD": f"KR7{ticker}003", "ISU_NM": name,
        "KIND_STKCERT_TP_NM": "보통주", "SECUGRP_NM": "주권", "MKT_TP_NM": "KOSPI",
    }


def _seed_listing(
    bronze_root: Path, session: date, *, kis: list[tuple[str, str, str, str]],
    ls_rows: list[dict], ls_only: bool = False, with_ls: bool = True,
) -> str:
    """Publish the evening KIS pair and LS master of ``session``; returns the listing digest of the session."""
    import hashlib

    from src.data.evidence_sources import KIS_STOCK_MASTER_SOURCE, LS_QUOTE_MASTER_SOURCE
    from src.data.kis_listing import session_listing_digest
    from src.data.receipt_catalog import EvidenceStatus, ReceiptCatalog, ReceiptIndexEntry
    from tests.fixtures import seed_receipts
    from tests.fixtures.kis_listing_fixtures import kis_envelope, kis_line, kis_member

    catalog = ReceiptCatalog(bronze_root / "catalog")
    retrieved = datetime(session.year, session.month, session.day, 18, 35, tzinfo=KRX_TZ)
    entries: list[ReceiptIndexEntry] = []

    def _payload(source: str, raw: bytes) -> tuple[str, Path]:
        digest = hashlib.sha256(raw).hexdigest()
        path = bronze_root / source / digest / "payload.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return digest, path

    if not ls_only:
        filler = ("KOSDAQ", "086520", "에코프로", "20200101")
        for market in ("kospi", "kosdaq"):
            pairs = [item for item in kis if (item[0] == "KOSPI") == (market == "kospi")]
            if market == "kosdaq":
                pairs.append(filler)
            lines = [
                kis_line(market, ticker=ticker, isin=f"KR7{ticker}003", name=name, listed=listed)
                for _kind, ticker, name, listed in pairs
            ]
            raw = kis_envelope(market, kis_member(lines))
            digest, path = _payload(KIS_STOCK_MASTER_SOURCE, raw)
            entries.append(ReceiptIndexEntry(
                source=KIS_STOCK_MASTER_SOURCE, natural_key=f"{market}:{retrieved:%Y-%m-%dT%H%M}",
                as_of=session, fiscal_period=None, status=EvidenceStatus.SUCCESS,
                content_hash=digest, retrieved_at=retrieved, payload_path=path,
            ))
    if with_ls:
        raw = json.dumps({"rows": ls_rows}, ensure_ascii=False).encode()
        digest, path = _payload(LS_QUOTE_MASTER_SOURCE, raw)
        entries.append(ReceiptIndexEntry(
            source=LS_QUOTE_MASTER_SOURCE, natural_key=session.isoformat(), as_of=session,
            fiscal_period=None, status=EvidenceStatus.SUCCESS, content_hash=digest,
            retrieved_at=retrieved, payload_path=path,
        ))
    seed_receipts(catalog, entries)
    return session_listing_digest(catalog, session)


def _listing_grant(session: date, carry_from: date, digest: str):
    from src.data.broker_grant import BrokerGrant

    return BrokerGrant(
        session=session, panel_path="unused", panel_sha256="a" * 64, series_content_hash="b" * 64,
        universe_carry_from=carry_from, created_at="2026-03-05T16:00:00+09:00", listing_digest=digest,
    )


def _ls(*tickers: str, spac: dict[str, str] | None = None) -> list[dict]:
    from tests.fixtures.kis_listing_fixtures import ls_master_row

    return [ls_master_row(ticker, spac=(spac or {}).get(ticker, "N")) for ticker in tickers]


DAY_A, DAY_B, DAY_C = date(2026, 3, 4), date(2026, 3, 5), date(2026, 3, 6)


def test_new_listing_enters_universe(tmp_path: Path) -> None:
    from src.data.ordinary_universe import materialize_ordinary_universe_from_catalog
    from src.data.receipt_catalog import ReceiptCatalog

    bronze = tmp_path / "bronze"
    _publish_listing_master(bronze, DAY_A, [_krx_record("005930", "삼성전자")])
    digest = _seed_listing(bronze, DAY_B, kis=[("KOSPI", "005930", "삼성전자", "20200101"),
                                               ("KOSPI", "000660", "에스케이하이닉스", "20200101")],
                           ls_rows=_ls("005930", "000660"))
    result = materialize_ordinary_universe_from_catalog(
        catalog=ReceiptCatalog(bronze / "catalog"), sessions=(DAY_A, DAY_B), silver_root=tmp_path / "silver",
        broker_grant=_listing_grant(DAY_B, DAY_A, digest),
    )
    frame = pl.read_parquet(result / "session=2026-03-05/part.parquet")
    added = frame.filter(pl.col("ticker") == "000660").row(0, named=True)
    assert added["eligible"] is True
    assert added["market"] == "KOSPI"
    assert added["source_security_id"] == "KR7000660003"


def test_delisted_leaves(tmp_path: Path) -> None:
    from src.data.ordinary_universe import materialize_ordinary_universe_from_catalog
    from src.data.receipt_catalog import ReceiptCatalog

    bronze = tmp_path / "bronze"
    _publish_listing_master(bronze, DAY_A, [_krx_record("005930", "삼성전자"), _krx_record("000660", "에스케이하이닉스")])
    digest = _seed_listing(bronze, DAY_B, kis=[("KOSPI", "005930", "삼성전자", "20200101"),
                                               ("KOSPI", "000660", "에스케이하이닉스", "20200101")],
                           ls_rows=_ls("005930"))
    result = materialize_ordinary_universe_from_catalog(
        catalog=ReceiptCatalog(bronze / "catalog"), sessions=(DAY_A, DAY_B), silver_root=tmp_path / "silver",
        broker_grant=_listing_grant(DAY_B, DAY_A, digest),
    )
    assert pl.read_parquet(result / "session=2026-03-05/part.parquet")["ticker"].to_list() == ["005930"]


def test_existing_verdict_is_kept(tmp_path: Path) -> None:
    from src.data.ordinary_universe import materialize_ordinary_universe_from_catalog
    from src.data.receipt_catalog import ReceiptCatalog

    bronze = tmp_path / "bronze"
    _publish_listing_master(bronze, DAY_A, [_krx_record("402340", "엔에이치기업인수목적32호")])
    digest = _seed_listing(bronze, DAY_B, kis=[("KOSPI", "402340", "엔에이치합병후사명", "20200101")],
                           ls_rows=_ls("402340"))
    result = materialize_ordinary_universe_from_catalog(
        catalog=ReceiptCatalog(bronze / "catalog"), sessions=(DAY_A, DAY_B), silver_root=tmp_path / "silver",
        broker_grant=_listing_grant(DAY_B, DAY_A, digest),
    )
    row = pl.read_parquet(result / "session=2026-03-05/part.parquet").row(0, named=True)
    assert (row["eligible"], row["exclusion_reason"]) == (False, "spac")


def test_merged_spac_is_reclassified(tmp_path: Path) -> None:
    from src.data.ordinary_universe import materialize_ordinary_universe_from_catalog
    from src.data.receipt_catalog import ReceiptCatalog

    bronze = tmp_path / "bronze"
    _publish_listing_master(bronze, DAY_A, [_krx_record("402340", "테스트스팩1호")])
    _seed_listing(bronze, DAY_A, kis=[], ls_rows=_ls("402340", spac={"402340": "Y"}), ls_only=True)
    digest = _seed_listing(bronze, DAY_B, kis=[("KOSPI", "402340", "테스트합병회사", "20200101")],
                           ls_rows=_ls("402340"))
    result = materialize_ordinary_universe_from_catalog(
        catalog=ReceiptCatalog(bronze / "catalog"), sessions=(DAY_A, DAY_B), silver_root=tmp_path / "silver",
        broker_grant=_listing_grant(DAY_B, DAY_A, digest),
    )
    before = pl.read_parquet(result / f"session={DAY_A.isoformat()}/part.parquet").row(0, named=True)
    assert (before["eligible"], before["exclusion_reason"]) == (False, "spac")
    row = pl.read_parquet(result / "session=2026-03-05/part.parquet").row(0, named=True)
    assert (row["eligible"], row["exclusion_reason"]) == (True, "eligible")


def _krx_master(ticker: str, section: str, isu_nm: str, abbrv: str, eng: str) -> dict:
    return {
        "ISU_SRT_CD": ticker, "ISU_CD": f"KR7{ticker}003", "ISU_NM": isu_nm, "ISU_ABBRV": abbrv,
        "ISU_ENG_NM": eng, "SECT_TP_NM": section, "KIND_STKCERT_TP_NM": "보통주",
        "SECUGRP_NM": "주권", "MKT_TP_NM": "KOSPI",
    }


@pytest.mark.parametrize(
    ("section", "isu_nm", "abbrv", "eng"),
    [
        ("", "한화에어로스페이스보통주", "한화에어로스페이스", "HANWHA AEROSPACE"),
        ("", "한국항공우주산업보통주", "한국항공우주", "KOREA AEROSPACE INDUSTRIES"),
        ("", "LIG디펜스앤에어로스페이스보통주", "LIG디펜스앤에어로스페이스", "LIG Defense&Aerospace"),
        ("중견기업부", "아스트", "아스트", "AeroSpace Technology of Korea, Inc."),
        ("기술성장기업부", "이노스페이스", "이노스페이스", "INNOSPACE Co., Ltd."),
        ("기술성장기업부", "나라스페이스테크놀로지", "나라스페이스테크놀로지", "Nara Space Technology Inc."),
        ("기술성장기업부", "켄코아에어로스페이스", "켄코아에어로스페이스", "Kencoa Aerospace Corporation"),
        ("기술성장기업부", "케이앤에스아이앤씨", "케이앤에스아이앤씨", "KNS Space and Defence Inc."),
        ("관리종목(소속부없음)", "어스앤에어로스페이스", "어스앤에어로스페이스", "EARTH & AEROSPACE MANUFACTURING"),
        ("관리종목(소속부없음)", "아인스팩씨엔에스", "아인스팩씨엔에스", "AINSFAC CNS"),
    ],
)
def test_aerospace_and_space_names_are_not_spac(section: str, isu_nm: str, abbrv: str, eng: str) -> None:
    assert classify_krx_master_row(_krx_master("100001", section, isu_nm, abbrv, eng)) == (True, "eligible")


@pytest.mark.parametrize(
    ("section", "isu_nm", "abbrv", "eng"),
    [
        ("SPAC(소속부없음)", "대신밸런스제1호기업인수목적", "대신밸런스제1호스팩",
         "Daishin Balance 1st Special Acquisition Co., Ltd"),
        ("SPAC(소속부없음)", "대신밸런스제5호스팩", "대신밸런스제5호스팩", "DaishinBalance No.5"),
        ("SPAC(소속부없음)", "하나금융21호기업인수목적", "하나금융21호스팩", "Hana Financial Twenty-one SPAC"),
        ("관리종목(소속부없음)", "케이프이에스제4호기업인수목적", "케이프이에스제4호",
         "CAPE-ES No.4 Special Purpose Acquisition Company"),
        ("관리종목(소속부없음)", "아이비케이에스제7호기업인수목적", "IBKS제7호스팩", "IBKS No.7 Special Acquisition Company"),
        ("", "엔에이치기업인수목적19호보통주", "엔에이치스팩19호", "NH SPECIAL PURPOSE ACQUISITION 19 COMPANY"),
        ("", "가나다", "", "XYZ SPAC Co., Ltd."),
        ("", "엘에스스팩1호", "", ""),
    ],
)
def test_real_spacs_are_spac_by_any_single_signal(section: str, isu_nm: str, abbrv: str, eng: str) -> None:
    assert classify_krx_master_row(_krx_master("100002", section, isu_nm, abbrv, eng)) == (False, "spac")


def test_spac_check_uses_no_cross_field_join() -> None:
    assert classify_krx_master_row(_krx_master("100003", "", "", "ABC", "SPACE")) == (True, "eligible")


def test_v1_prior_dataset_is_not_reused(tmp_path: Path) -> None:
    import json
    import shutil

    from src.data.ordinary_universe import materialize_ordinary_universe_from_catalog
    from src.data.receipt_catalog import ReceiptCatalog

    bronze = tmp_path / "bronze"
    days = (date(2024, 1, 2), date(2024, 1, 3))
    for day in days:
        _publish_master(bronze, day, retrieved_at=datetime(2024, 1, 5, tzinfo=UTC))
    catalog = ReceiptCatalog(bronze / "catalog")
    built = materialize_ordinary_universe_from_catalog(catalog=catalog, sessions=days, silver_root=tmp_path / "v2")
    v1 = tmp_path / "v1" / built.name
    v1.parent.mkdir(parents=True)
    shutil.copytree(built, v1)
    manifest_path = v1 / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {**json.loads(manifest_path.read_text(encoding="utf-8")), "policy_version": "krx-ordinary-equity-v1"},
            indent=2, sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )
    rebuilt = materialize_ordinary_universe_from_catalog(
        catalog=catalog, sessions=days, silver_root=tmp_path / "v2-rebuilt", reuse_from=v1,
    )
    assert _universe_fingerprint(rebuilt) == _universe_fingerprint(built)


def test_future_listing_not_eligible(tmp_path: Path) -> None:
    from src.data.ordinary_universe import materialize_ordinary_universe_from_catalog
    from src.data.receipt_catalog import ReceiptCatalog

    bronze = tmp_path / "bronze"
    _publish_listing_master(bronze, DAY_A, [_krx_record("005930", "삼성전자")])
    digest = _seed_listing(bronze, DAY_B, kis=[("KOSPI", "005930", "삼성전자", "20200101"),
                                               ("KOSPI", "000660", "에스케이하이닉스", "20270101")],
                           ls_rows=_ls("005930", "000660"))
    result = materialize_ordinary_universe_from_catalog(
        catalog=ReceiptCatalog(bronze / "catalog"), sessions=(DAY_A, DAY_B), silver_root=tmp_path / "silver",
        broker_grant=_listing_grant(DAY_B, DAY_A, digest),
    )
    row = pl.read_parquet(result / "session=2026-03-05/part.parquet").filter(pl.col("ticker") == "000660").row(0, named=True)
    assert (row["eligible"], row["exclusion_reason"]) == (False, "not_listed_yet")


def test_listing_digest_mismatch_raises(tmp_path: Path) -> None:
    from src.data.ordinary_universe import materialize_ordinary_universe_from_catalog
    from src.data.receipt_catalog import ReceiptCatalog

    bronze = tmp_path / "bronze"
    _publish_listing_master(bronze, DAY_A, [_krx_record("005930", "삼성전자")])
    _seed_listing(bronze, DAY_B, kis=[("KOSPI", "005930", "삼성전자", "20200101")], ls_rows=_ls("005930"))
    with pytest.raises(PITDataError, match="digest"):
        materialize_ordinary_universe_from_catalog(
            catalog=ReceiptCatalog(bronze / "catalog"), sessions=(DAY_A, DAY_B), silver_root=tmp_path / "silver",
            broker_grant=_listing_grant(DAY_B, DAY_A, "bronze:" + "0" * 64),
        )


def test_grant_without_listing_is_byte_identical(tmp_path: Path) -> None:
    import hashlib

    from src.data.broker_grant import BrokerGrant, grant_digest, write_broker_grant

    grant = BrokerGrant(
        session=DAY_B, panel_path="unused", panel_sha256="a" * 64, series_content_hash="b" * 64,
        universe_carry_from=DAY_A, created_at="2026-03-05T16:00:00+09:00",
    )
    written = write_broker_grant(grant, state_root=tmp_path)
    assert "listing_digest" not in written.read_text(encoding="utf-8")
    legacy = hashlib.sha256(("a" * 64 + "b" * 64 + DAY_A.isoformat()).encode("utf-8")).hexdigest()
    assert grant_digest(grant) == legacy


def test_chain_of_three_granted_sessions(tmp_path: Path) -> None:
    from src.data.ordinary_universe import materialize_ordinary_universe_from_catalog
    from src.data.receipt_catalog import ReceiptCatalog

    bronze = tmp_path / "bronze"
    _publish_listing_master(bronze, DAY_A, [_krx_record("005930", "삼성전자"), _krx_record("000660", "에스케이하이닉스")])
    kospi = [("KOSPI", "005930", "삼성전자", "20200101"), ("KOSPI", "000660", "에스케이하이닉스", "20200101")]
    digest_b = _seed_listing(bronze, DAY_B, kis=kospi, ls_rows=_ls("005930", "000660"))
    digest_c = _seed_listing(bronze, DAY_C, kis=kospi[:1], ls_rows=_ls("005930"))
    result = materialize_ordinary_universe_from_catalog(
        catalog=ReceiptCatalog(bronze / "catalog"), sessions=(DAY_A, DAY_B, DAY_C), silver_root=tmp_path / "silver",
        broker_grants=(_listing_grant(DAY_B, DAY_A, digest_b), _listing_grant(DAY_C, DAY_B, digest_c)),
    )
    assert pl.read_parquet(result / "session=2026-03-05/part.parquet")["ticker"].to_list() == ["000660", "005930"]
    assert pl.read_parquet(result / "session=2026-03-06/part.parquet")["ticker"].to_list() == ["005930"]


def test_new_listing_spac_and_unknown_date_are_not_eligible(tmp_path: Path) -> None:
    from src.data.ordinary_universe import materialize_ordinary_universe_from_catalog
    from src.data.receipt_catalog import ReceiptCatalog
    from tests.fixtures.kis_listing_fixtures import ls_master_row

    bronze = tmp_path / "bronze"
    _publish_listing_master(bronze, DAY_A, [_krx_record("005930", "삼성전자")])
    digest = _seed_listing(
        bronze, DAY_B,
        kis=[("KOSPI", "005930", "삼성전자", "20200101"), ("KOSPI", "035420", "네이버", "20200101"),
             ("KOSPI", "000660", "에스케이하이닉스", "00000000")],
        ls_rows=[ls_master_row("005930"), ls_master_row("035420", spac="Y"), ls_master_row("000660")],
    )
    result = materialize_ordinary_universe_from_catalog(
        catalog=ReceiptCatalog(bronze / "catalog"), sessions=(DAY_A, DAY_B), silver_root=tmp_path / "silver",
        broker_grant=_listing_grant(DAY_B, DAY_A, digest),
    )
    listed = pl.read_parquet(result / "session=2026-03-05/part.parquet")
    reasons = dict(zip(listed["ticker"].to_list(), listed["exclusion_reason"].to_list(), strict=True))
    assert reasons == {"000660": "unknown_listing_date", "005930": "eligible", "035420": "spac"}


def test_prior_pre_listing_verdict_is_classified_again(tmp_path: Path) -> None:
    from src.data.ordinary_universe import materialize_ordinary_universe_from_catalog
    from src.data.receipt_catalog import ReceiptCatalog

    bronze = tmp_path / "bronze"
    record = _krx_record("000660", "에스케이하이닉스") | {"LIST_DD": "20260401"}
    _publish_listing_master(bronze, DAY_A, [record])
    digest = _seed_listing(bronze, DAY_B, kis=[("KOSPI", "000660", "에스케이하이닉스", "20200101")],
                           ls_rows=_ls("000660"))
    result = materialize_ordinary_universe_from_catalog(
        catalog=ReceiptCatalog(bronze / "catalog"), sessions=(DAY_A, DAY_B), silver_root=tmp_path / "silver",
        broker_grant=_listing_grant(DAY_B, DAY_A, digest),
    )
    assert pl.read_parquet(result / "session=2026-03-04/part.parquet").row(0, named=True)["exclusion_reason"] == "not_listed_yet"
    assert pl.read_parquet(result / "session=2026-03-05/part.parquet").row(0, named=True)["eligible"] is True


def test_listing_gaps_are_bounded(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    from src.data.kis_listing import listing_digest, session_kis_listing, session_ls_listing
    from src.data.ordinary_universe import materialize_ordinary_universe_from_catalog
    from src.data.receipt_catalog import ReceiptCatalog

    bronze = tmp_path / "bronze"
    _publish_listing_master(bronze, DAY_A, [_krx_record("005930", "삼성전자")])
    one_gap = _seed_listing(bronze, DAY_B, kis=[("KOSPI", "005930", "삼성전자", "20200101")],
                            ls_rows=_ls("005930", "000660"))
    result = materialize_ordinary_universe_from_catalog(
        catalog=ReceiptCatalog(bronze / "catalog"), sessions=(DAY_A, DAY_B), silver_root=tmp_path / "silver",
        broker_grant=_listing_grant(DAY_B, DAY_A, one_gap),
    )
    assert pl.read_parquet(result / "session=2026-03-05/part.parquet")["ticker"].to_list() == ["005930"]
    assert "KIS_GAP" in caplog.text

    many = tmp_path / "many"
    _publish_listing_master(many, DAY_A, [_krx_record("005930", "삼성전자")])
    gaps = [f"{n:06d}" for n in range(1, 7)]
    assert _seed_listing(many, DAY_B, kis=[("KOSPI", "005930", "삼성전자", "20200101")], ls_rows=_ls("005930", *gaps)) == ""
    # Even a grant that names such a listing is rejected by the build.
    many_catalog = ReceiptCatalog(many / "catalog")
    kis, ls = session_kis_listing(many_catalog, DAY_B), session_ls_listing(many_catalog, DAY_B)
    assert kis is not None
    assert ls is not None
    wide = listing_digest(kis[1], ls[1])
    with pytest.raises(PITDataError, match="lacks 6"):
        materialize_ordinary_universe_from_catalog(
            catalog=ReceiptCatalog(many / "catalog"), sessions=(DAY_A, DAY_B), silver_root=tmp_path / "silver-many",
            broker_grant=_listing_grant(DAY_B, DAY_A, wide),
        )


def test_grant_listing_missing_raises(tmp_path: Path) -> None:
    from src.data.ordinary_universe import materialize_ordinary_universe_from_catalog
    from src.data.receipt_catalog import ReceiptCatalog

    bronze = tmp_path / "bronze"
    _publish_listing_master(bronze, DAY_A, [_krx_record("005930", "삼성전자")])
    with pytest.raises(PITDataError, match="listing is missing"):
        materialize_ordinary_universe_from_catalog(
            catalog=ReceiptCatalog(bronze / "catalog"), sessions=(DAY_A, DAY_B), silver_root=tmp_path / "silver",
            broker_grant=_listing_grant(DAY_B, DAY_A, "bronze:" + "1" * 64),
        )


def test_listing_comparison_reports_counts_and_needs_all_sources(tmp_path: Path) -> None:
    from src.data.receipt_catalog import ReceiptCatalog
    from src.ops.jobs import _listing_comparison
    from tests.fixtures.kis_listing_fixtures import ls_master_row

    bronze = tmp_path / "bronze"
    _publish_listing_master(bronze, DAY_B, [_krx_record("005930", "삼성전자"), _krx_record("000660", "에스케이하이닉스")])
    _seed_listing(
        bronze, DAY_B,
        kis=[("KOSPI", "005930", "삼성전자", "20200101"), ("KOSPI", "035420", "네이버", "20200101")],
        ls_rows=[ls_master_row("005930", spac="Y"), ls_master_row("035420")],
    )
    catalog = ReceiptCatalog(bronze / "catalog")
    report = _listing_comparison(catalog, DAY_B)
    assert report is not None
    assert (report["listing_only_krx"], report["listing_only_broker"], report["eligible_diff"]) == (1, 1, 1)
    assert report["samples"] == {
        "listing_only_krx": ["000660"], "listing_only_broker": ["035420"], "eligible_diff": ["005930"],
    }
    assert _listing_comparison(catalog, DAY_A) is None
    _seed_listing(bronze, DAY_A, kis=[("KOSPI", "005930", "삼성전자", "20200101")], ls_rows=[], with_ls=False)
    assert _listing_comparison(catalog, DAY_A) is None
    _seed_listing(bronze, DAY_C, kis=[("KOSPI", "005930", "삼성전자", "20200101")], ls_rows=[ls_master_row("005930")])
    assert _listing_comparison(catalog, DAY_C) is None


def test_damaged_listing_does_not_stop_the_comparison_job(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    from src.data.receipt_catalog import ReceiptCatalog
    from src.ops.jobs import _listing_comparison

    # Given: an LS master without a single ordinary equity row
    bronze = tmp_path / "bronze"
    _seed_listing(bronze, DAY_B, kis=[("KOSPI", "005930", "삼성전자", "20200101")], ls_rows=[])
    with caplog.at_level("WARNING"):
        assert _listing_comparison(ReceiptCatalog(bronze / "catalog"), DAY_B) is None
    assert "status=COMPARE_SKIPPED" in caplog.text


def test_listing_comparison_counts_without_eligibility_change() -> None:
    from src.data.kis_listing import KisListingRow
    from src.data.ordinary_universe import OrdinaryUniverseSnapshot, listing_comparison

    rows = pl.DataFrame(
        [{"session": DAY_B, "ticker": "005930", "eligible": True, "exclusion_reason": "eligible"}],
        schema={"session": pl.Date, "ticker": pl.String, "eligible": pl.Boolean, "exclusion_reason": pl.String},
    )
    snapshot = OrdinaryUniverseSnapshot(DAY_B, "h", rows)
    listing = KisListingRow("005930", "KR7005930003", "삼성전자", "KOSPI", "ST", False, date(2020, 1, 1), 1)
    report = listing_comparison(snapshot, kis={"005930": listing}, ls={"005930": {"spac_gubun": "N"}})
    assert (report["listing_only_krx"], report["listing_only_broker"], report["eligible_diff"]) == (0, 0, 0)
