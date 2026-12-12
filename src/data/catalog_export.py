"""Incremental export of live SQLite catalogs: a periodic full base plus a cumulative row-level delta.

The Bronze catalog changes on every collection, so shipping it whole re-archives hundreds of MB a day. The export
keeps ``<db>.base`` (a consistent snapshot taken at the last rebase) and ``<db>.delta.jsonl`` (every row of today's
snapshot that differs from the base, and every base key that disappeared). ``reassemble`` rebuilds the database
from the two files and fails closed when they do not belong together.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import shutil
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Final

__all__ = [
    "BASE_SUFFIX",
    "DELTA_SUFFIX",
    "CatalogExportError",
    "CatalogExportSpec",
    "ExportReport",
    "export",
    "reassemble",
]

_LOG = logging.getLogger(__name__)

BASE_SUFFIX: Final = ".base"
DELTA_SUFFIX: Final = ".delta.jsonl"
_DB_GLOB: Final = "*.sqlite3"
_FORMAT: Final = 1
_CHUNK: Final = 1 << 20
_BLOB_KEY: Final = "b64"


class CatalogExportError(RuntimeError):
    """An export or a reassembly cannot be trusted."""


@dataclass(frozen=True, slots=True)
class CatalogExportSpec:
    """Which databases to export and when a new full base is taken.

    rebase_after: a base older than this is replaced by a fresh full snapshot.
    max_delta_ratio: a delta larger than this fraction of the base forces a rebase.
    """

    source_dir: Path
    rebase_after: timedelta
    max_delta_ratio: float

    def __post_init__(self) -> None:
        if self.rebase_after <= timedelta(0):
            raise ValueError("rebase_after must be positive")
        if self.max_delta_ratio <= 0:
            raise ValueError("max_delta_ratio must be positive")


@dataclass(frozen=True, slots=True)
class ExportReport:
    database: str
    rebased: bool
    reason: str
    upserts: int
    deletes: int
    delta_bytes: int
    base_bytes: int


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _snapshot(source: Path, dest: Path) -> None:
    dest.unlink(missing_ok=True)
    src = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
    dst = sqlite3.connect(dest)
    try:
        src.backup(dst)
        # A rollback-journal copy opens read-only without -wal/-shm sidecars (ATTACH ... mode=ro).
        dst.execute("PRAGMA journal_mode = DELETE")
    finally:
        dst.close()
        src.close()


@dataclass(frozen=True, slots=True)
class _Table:
    name: str
    columns: tuple[str, ...]
    keys: tuple[str, ...]


def _schema(connection: sqlite3.Connection, schema: str = "main") -> tuple[str, list[_Table]]:
    """Schema digest over every named object and the user tables in name order."""
    rows = connection.execute(
        f"SELECT type, name, tbl_name, sql FROM {schema}.sqlite_master "  # noqa: S608 - schema is internal
        "WHERE name NOT LIKE 'sqlite_%' ORDER BY type, name"
    ).fetchall()
    digest = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    tables: list[_Table] = []
    for kind, name, _tbl, _sql in rows:
        if kind != "table":
            continue
        info = connection.execute(f"PRAGMA {schema}.table_info({_quote(name)})").fetchall()
        columns = tuple(str(row[1]) for row in info)
        keys = tuple(str(row[1]) for row in sorted((row for row in info if row[5] > 0), key=lambda row: row[5]))
        tables.append(_Table(str(name), columns, keys))
    return digest, tables


def _encode(value: object) -> object:
    if isinstance(value, bytes):
        return {_BLOB_KEY: base64.b64encode(value).decode("ascii")}
    return value


def _decode(value: object) -> object:
    if isinstance(value, dict):
        return base64.b64decode(str(value[_BLOB_KEY]))
    return value


def _read_header(delta: Path) -> dict[str, Any] | None:
    try:
        with delta.open("r", encoding="utf-8") as handle:
            first = handle.readline()
        header = json.loads(first)
    except (OSError, ValueError):
        return None
    return header if isinstance(header, dict) and header.get("format") == _FORMAT else None


def _rebase_reason(
    spec: CatalogExportSpec, base: Path, delta: Path, *, now: datetime, schema: str, tables: Sequence[_Table],
) -> str | None:
    if not base.is_file():
        return "no_base"
    if any(not table.keys for table in tables):
        return "table_without_key"
    header = _read_header(delta)
    if header is None:
        return "no_delta_header"
    if header.get("schema_sha256") != schema:
        return "schema_changed"
    if now - datetime.fromisoformat(str(header["base_taken_at"])) >= spec.rebase_after:
        return "base_age"
    if header.get("base_sha256") != _file_sha256(base):
        return "base_mismatch"
    return None


def _changes(connection: sqlite3.Connection, table: _Table) -> Iterator[dict[str, object]]:
    cols = ", ".join(_quote(column) for column in table.columns)
    keys = ", ".join(_quote(key) for key in table.keys)
    name = _quote(table.name)
    upserts = connection.execute(
        f"SELECT {cols} FROM main.{name} EXCEPT SELECT {cols} FROM base.{name}"  # noqa: S608 - quoted identifiers
    )
    for row in upserts:
        yield {"table": table.name, "op": "upsert", "row": [_encode(value) for value in row]}
    deletes = connection.execute(
        f"SELECT {keys} FROM base.{name} EXCEPT SELECT {keys} FROM main.{name}"  # noqa: S608 - quoted identifiers
    )
    for row in deletes:
        yield {"table": table.name, "op": "delete", "key": [_encode(value) for value in row]}


def _header(
    *, base_sha: str, base_bytes: int, base_taken_at: str, taken_at: datetime, schema: str, tables: Sequence[_Table],
) -> dict[str, object]:
    return {
        "format": _FORMAT, "base_sha256": base_sha, "base_bytes": base_bytes, "base_taken_at": base_taken_at,
        "taken_at": taken_at.isoformat(), "schema_sha256": schema,
        "tables": {table.name: {"columns": list(table.columns), "keys": list(table.keys)} for table in tables},
    }


def _write_lines(path: Path, header: Mapping[str, object], lines: Iterator[dict[str, object]]) -> tuple[int, int]:
    tmp = path.with_name(path.name + ".tmp")
    upserts = deletes = 0
    with tmp.open("w", encoding="utf-8") as out:
        out.write(json.dumps(header, sort_keys=True) + "\n")
        for line in lines:
            if line["op"] == "upsert":
                upserts += 1
            else:
                deletes += 1
            out.write(json.dumps(line, separators=(",", ":")) + "\n")
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, path)
    return upserts, deletes


def _export_one(spec: CatalogExportSpec, db: Path, out_dir: Path, workdir: Path, now: datetime) -> ExportReport:
    base = out_dir / (db.name + BASE_SUFFIX)
    delta = out_dir / (db.name + DELTA_SUFFIX)
    snapshot = workdir / (db.name + ".snapshot")
    _snapshot(db, snapshot)
    try:
        probe = sqlite3.connect(snapshot)
        try:
            schema, tables = _schema(probe)
        finally:
            probe.close()
        reason = _rebase_reason(spec, base, delta, now=now, schema=schema, tables=tables)
        if reason is None:
            header = _read_header(delta)
            assert header is not None
            connection = sqlite3.connect(f"file:{snapshot}", uri=True)
            try:
                connection.execute("ATTACH DATABASE ? AS base", (f"file:{base}?mode=ro",))
                lines = (change for table in tables for change in _changes(connection, table))
                upserts, deletes = _write_lines(delta, _header(
                    base_sha=str(header["base_sha256"]), base_bytes=int(header["base_bytes"]),
                    base_taken_at=str(header["base_taken_at"]), taken_at=now, schema=schema, tables=tables,
                ), lines)
            finally:
                connection.close()
            base_bytes = base.stat().st_size
            delta_bytes = delta.stat().st_size
            if delta_bytes <= spec.max_delta_ratio * base_bytes:
                return ExportReport(db.name, False, "delta", upserts, deletes, delta_bytes, base_bytes)
            reason = "delta_ratio"
        tmp_base = base.with_name(base.name + ".tmp")
        shutil.move(snapshot, tmp_base)
        os.replace(tmp_base, base)
        _write_lines(delta, _header(
            base_sha=_file_sha256(base), base_bytes=base.stat().st_size, base_taken_at=now.isoformat(),
            taken_at=now, schema=schema, tables=tables,
        ), iter(()))
        return ExportReport(db.name, True, reason, 0, 0, delta.stat().st_size, base.stat().st_size)
    finally:
        snapshot.unlink(missing_ok=True)


def export(spec: CatalogExportSpec, out_dir: Path, workdir: Path, *, now: datetime) -> list[ExportReport]:
    """Refresh ``<db>.base`` / ``<db>.delta.jsonl`` in ``out_dir`` for every database in ``spec.source_dir``.

    Raises:
        CatalogExportError: ``now`` is naive or the source directory holds no database.
    """
    if now.tzinfo is None:
        raise CatalogExportError("export time must be timezone-aware")
    databases = sorted(Path(spec.source_dir).glob(_DB_GLOB))
    if not databases:
        raise CatalogExportError(f"no SQLite database under {spec.source_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    workdir.mkdir(parents=True, exist_ok=True)
    reports = [_export_one(spec, db, out_dir, workdir, now) for db in databases]
    for report in reports:
        _LOG.info(
            "[DATA] catalog_export database=%s rebased=%s reason=%s upserts=%d deletes=%d delta_bytes=%d "
            "base_bytes=%d", report.database, report.rebased, report.reason, report.upserts, report.deletes,
            report.delta_bytes, report.base_bytes,
        )
    return reports


def _apply(connection: sqlite3.Connection, header: Mapping[str, Any], handle: Iterator[str]) -> None:
    tables: Mapping[str, Mapping[str, list[str]]] = header["tables"]
    for raw in handle:
        if not raw.strip():
            continue
        line = json.loads(raw)
        spec = tables.get(line.get("table"))
        if spec is None:
            raise CatalogExportError(f"delta names unknown table {line.get('table')!r}")
        name = _quote(str(line["table"]))
        if line["op"] == "upsert":
            columns = spec["columns"]
            values = [_decode(value) for value in line["row"]]
            if len(values) != len(columns):
                raise CatalogExportError(f"delta row width differs from {line['table']} columns")
            connection.execute(
                f"INSERT OR REPLACE INTO {name} ({', '.join(_quote(c) for c in columns)}) "  # noqa: S608
                f"VALUES ({', '.join('?' for _ in columns)})", values,
            )
        elif line["op"] == "delete":
            keys = spec["keys"]
            values = [_decode(value) for value in line["key"]]
            if len(values) != len(keys) or not keys:
                raise CatalogExportError(f"delta key width differs from {line['table']} keys")
            connection.execute(
                f"DELETE FROM {name} WHERE {' AND '.join(f'{_quote(k)} IS ?' for k in keys)}", values,  # noqa: S608
            )
        else:
            raise CatalogExportError(f"delta has unknown op {line['op']!r}")


def reassemble(export_dir: Path, dest_dir: Path) -> tuple[str, ...]:
    """Rebuild every exported database into ``dest_dir`` from its base and delta; returns the database names.

    Raises:
        CatalogExportError: a base has no delta, the base hash differs from the delta header, a delta line is
            malformed, or the rebuilt database fails ``PRAGMA integrity_check``.
    """
    bases = sorted(Path(export_dir).glob("*" + BASE_SUFFIX))
    if not bases:
        raise CatalogExportError(f"no exported base under {export_dir}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    for base in bases:
        name = base.name.removesuffix(BASE_SUFFIX)
        delta = base.with_name(name + DELTA_SUFFIX)
        header = _read_header(delta)
        if header is None:
            raise CatalogExportError(f"{name}: delta is missing or has no valid header")
        if _file_sha256(base) != header.get("base_sha256"):
            raise CatalogExportError(f"{name}: base does not match the delta header sha256")
        target = dest_dir / name
        tmp = dest_dir / (name + ".reassemble.tmp")
        shutil.copyfile(base, tmp)
        try:
            connection = sqlite3.connect(tmp, isolation_level=None)
            try:
                connection.execute("BEGIN")
                with delta.open("r", encoding="utf-8") as handle:
                    next(handle)
                    _apply(connection, header, handle)
                connection.execute("COMMIT")
                check = connection.execute("PRAGMA integrity_check").fetchone()
            except (sqlite3.Error, ValueError, KeyError, TypeError) as exc:
                raise CatalogExportError(f"{name}: delta could not be applied: {type(exc).__name__}") from exc
            finally:
                connection.close()
            if check is None or check[0] != "ok":
                raise CatalogExportError(f"{name}: reassembled database fails integrity_check")
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
        names.append(name)
        _LOG.info("[DATA] catalog_export command=reassemble database=%s", name)
    return tuple(names)
