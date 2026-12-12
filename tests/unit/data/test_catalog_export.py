"""Catalog export invariants: base + cumulative delta reassembles exactly the live database, or fails closed."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from src.data.catalog_export import (
    BASE_SUFFIX,
    DELTA_SUFFIX,
    CatalogExportError,
    CatalogExportSpec,
    export,
    reassemble,
)

T0 = datetime(2026, 12, 7, 17, 30, tzinfo=UTC)
DB = "catalog.sqlite3"


def _create(path: Path) -> None:
    with sqlite3.connect(path) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(
            """
            CREATE TABLE receipts (source TEXT NOT NULL, natural_key TEXT NOT NULL, as_of TEXT,
                                   status TEXT NOT NULL, PRIMARY KEY (source, natural_key)) WITHOUT ROWID;
            CREATE INDEX idx_receipts_status ON receipts(source, status);
            CREATE TABLE blobs (content_hash TEXT PRIMARY KEY, usable INTEGER NOT NULL, score REAL,
                                raw BLOB) WITHOUT ROWID;
            CREATE TABLE meta (singleton INTEGER PRIMARY KEY CHECK (singleton = 1), sequence INTEGER NOT NULL)
                WITHOUT ROWID;
            """
        )
        conn.executemany("INSERT INTO receipts VALUES (?, ?, ?, ?)",
                         [("krx", f"k{i:04d}", "2026-12-01" if i % 3 else None, "success") for i in range(200)])
        conn.executemany("INSERT INTO blobs VALUES (?, ?, ?, ?)",
                         [(f"h{i:04d}", i % 2, i / 7, bytes([i % 256, 0, 255])) for i in range(150)])
        conn.execute("INSERT INTO meta VALUES (1, 1)")
    conn.close()


def _mutate(path: Path, day: int) -> None:
    conn = sqlite3.connect(path)
    with conn:
        conn.execute("INSERT INTO receipts VALUES (?, ?, ?, ?)", ("ls", f"new{day}", None, "empty"))
        conn.execute("UPDATE receipts SET status = 'failed' WHERE natural_key = ?", (f"k{day:04d}",))
        conn.execute("DELETE FROM receipts WHERE natural_key = ?", (f"k{100 + day:04d}",))
        conn.execute("UPDATE blobs SET usable = 1 - usable, raw = NULL WHERE content_hash = ?", (f"h{day:04d}",))
        conn.execute("DELETE FROM blobs WHERE content_hash = ?", (f"h{140 - day:04d}",))
        conn.execute("INSERT INTO blobs VALUES (?, ?, ?, ?)", (f"n{day}", 1, 0.1 * day, bytes(range(day, day + 40))))
        conn.execute("UPDATE meta SET sequence = sequence + 1")
    conn.close()


def _dump(path: Path) -> dict[str, object]:
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        schema = conn.execute(
            "SELECT type, name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY type, name"
        ).fetchall()
        tables = [row[1] for row in schema if row[0] == "table"]
        dump: dict[str, object] = {"schema": schema}
        for name in tables:
            query = f'SELECT * FROM "{name}"'  # noqa: S608 - table names come from sqlite_master
            dump[name] = sorted(conn.execute(query).fetchall(), key=repr)
        return dump
    finally:
        conn.close()


def _spec(source: Path, *, days: int = 7, ratio: float = 10.0) -> CatalogExportSpec:
    return CatalogExportSpec(source, rebase_after=timedelta(days=days), max_delta_ratio=ratio)


@pytest.fixture
def live(tmp_path: Path) -> Path:
    source = tmp_path / "catalog"
    source.mkdir()
    _create(source / DB)
    return source


def _roundtrip(export_dir: Path, tmp_path: Path, tag: str) -> Path:
    dest = tmp_path / f"restored-{tag}"
    assert reassemble(export_dir, dest) == (DB,)
    return dest / DB


def test_restore_equals_live_after_cumulative_deltas(live: Path, tmp_path: Path) -> None:
    out, work = tmp_path / "export", tmp_path / "work"
    first = export(_spec(live), out, work, now=T0)
    assert [(r.rebased, r.reason) for r in first] == [(True, "no_base")]
    base_bytes = (out / (DB + BASE_SUFFIX)).read_bytes()
    assert _dump(_roundtrip(out, tmp_path, "0")) == _dump(live / DB)
    for day in (1, 2, 3):
        _mutate(live / DB, day)
        (report,) = export(_spec(live), out, work, now=T0 + timedelta(days=day))
        assert (report.rebased, report.reason) == (False, "delta")
        assert (out / (DB + BASE_SUFFIX)).read_bytes() == base_bytes
        assert _dump(_roundtrip(out, tmp_path, str(day))) == _dump(live / DB)
    # Cumulative since the base: 3 days x (2 receipt + 2 blob upserts) + the meta row, and 2 deletes a day.
    assert (report.upserts, report.deletes) == (3 * 4 + 1, 3 * 2)
    assert list(work.iterdir()) == []


def test_rebase_after_age_ratio_schema_and_foreign_base(live: Path, tmp_path: Path) -> None:
    out, work = tmp_path / "export", tmp_path / "work"
    export(_spec(live), out, work, now=T0)
    _mutate(live / DB, 1)
    assert export(_spec(live, days=1), out, work, now=T0 + timedelta(days=1))[0].reason == "base_age"
    _mutate(live / DB, 2)
    assert export(_spec(live, ratio=1e-9), out, work, now=T0 + timedelta(days=1, hours=1))[0].reason == "delta_ratio"
    with sqlite3.connect(live / DB) as conn:
        conn.execute("ALTER TABLE meta ADD COLUMN note TEXT")
    conn.close()
    assert export(_spec(live), out, work, now=T0 + timedelta(days=1, hours=2))[0].reason == "schema_changed"
    (out / (DB + BASE_SUFFIX)).write_bytes(b"not the base")
    assert export(_spec(live), out, work, now=T0 + timedelta(days=1, hours=3))[0].reason == "base_mismatch"
    (out / (DB + DELTA_SUFFIX)).write_text("garbage\n", encoding="utf-8")
    assert export(_spec(live), out, work, now=T0 + timedelta(days=1, hours=4))[0].reason == "no_delta_header"
    assert _dump(_roundtrip(out, tmp_path, "r")) == _dump(live / DB)


def test_table_without_key_always_rebases(tmp_path: Path) -> None:
    source = tmp_path / "catalog"
    source.mkdir()
    with sqlite3.connect(source / DB) as conn:
        conn.execute("CREATE TABLE loose (value TEXT)")
    conn.close()
    out, work = tmp_path / "export", tmp_path / "work"
    export(_spec(source), out, work, now=T0)
    assert export(_spec(source), out, work, now=T0 + timedelta(hours=1))[0].reason == "table_without_key"


def test_reassemble_fails_closed(live: Path, tmp_path: Path) -> None:
    out, work = tmp_path / "export", tmp_path / "work"
    export(_spec(live), out, work, now=T0)
    _mutate(live / DB, 1)
    export(_spec(live), out, work, now=T0 + timedelta(days=1))
    delta = out / (DB + DELTA_SUFFIX)
    lines = delta.read_text(encoding="utf-8").splitlines()
    dest = tmp_path / "dest"

    def _with(*body: str) -> None:
        delta.write_text("\n".join([lines[0], *body]) + "\n", encoding="utf-8")

    for body, match in (
        (('{"table":"nope","op":"upsert","row":[]}',), "unknown table"),
        (('{"table":"meta","op":"upsert","row":[1]}',), "row width"),
        (('{"table":"meta","op":"delete","key":[]}',), "key width"),
        (('{"table":"meta","op":"merge"}',), "unknown op"),
        (("{not json",), "could not be applied"),
    ):
        _with(*body)
        with pytest.raises(CatalogExportError, match=match):
            reassemble(out, dest)
        assert not (dest / DB).exists()
    delta.write_text("\n".join([*lines, ""]) + "\n", encoding="utf-8")
    assert _dump(_roundtrip(out, tmp_path, "blank")) == _dump(live / DB)
    (out / (DB + BASE_SUFFIX)).write_bytes((out / (DB + BASE_SUFFIX)).read_bytes() + b"x")
    with pytest.raises(CatalogExportError, match="sha256"):
        reassemble(out, dest)
    delta.unlink()
    with pytest.raises(CatalogExportError, match="no valid header"):
        reassemble(out, dest)
    with pytest.raises(CatalogExportError, match="no exported base"):
        reassemble(tmp_path / "empty", dest)


def test_reassemble_rejects_corrupt_result(live: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.data.catalog_export as module

    out, work = tmp_path / "export", tmp_path / "work"
    export(_spec(live), out, work, now=T0)
    real_connect = sqlite3.connect

    class _Conn:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self._inner = real_connect(*args, **kwargs)  # type: ignore[arg-type]

        def execute(self, sql: str, *params: object) -> object:
            if sql.startswith("PRAGMA integrity_check"):
                return self._inner.execute("SELECT 'bad page'")
            return self._inner.execute(sql, *params)

        def close(self) -> None:
            self._inner.close()

    monkeypatch.setattr(module.sqlite3, "connect", _Conn)
    with pytest.raises(CatalogExportError, match="integrity_check"):
        reassemble(out, tmp_path / "dest")


def test_export_guards(live: Path, tmp_path: Path) -> None:
    with pytest.raises(CatalogExportError, match="timezone"):
        export(_spec(live), tmp_path / "o", tmp_path / "w", now=datetime(2026, 12, 7))  # noqa: DTZ001
    with pytest.raises(CatalogExportError, match="no SQLite"):
        export(_spec(tmp_path / "none"), tmp_path / "o", tmp_path / "w", now=T0)
    with pytest.raises(ValueError, match="rebase_after"):
        CatalogExportSpec(live, rebase_after=timedelta(0), max_delta_ratio=1.0)
    with pytest.raises(ValueError, match="max_delta_ratio"):
        CatalogExportSpec(live, rebase_after=timedelta(days=1), max_delta_ratio=0)


def test_delta_header_names_base(live: Path, tmp_path: Path) -> None:
    out = tmp_path / "export"
    export(_spec(live), out, tmp_path / "work", now=T0)
    header = json.loads((out / (DB + DELTA_SUFFIX)).read_text(encoding="utf-8").splitlines()[0])
    assert header["base_taken_at"] == T0.isoformat()
    assert header["tables"]["receipts"]["keys"] == ["source", "natural_key"]
