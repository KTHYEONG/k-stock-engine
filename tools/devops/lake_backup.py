"""Back up or restore raw data trees against the Drive lake.

Usage:
  uv run python tools/devops/lake_backup.py push [--source NAME ...]
  uv run python tools/devops/lake_backup.py verify [--source NAME ...]
  uv run python tools/devops/lake_backup.py restore --source NAME --dest DIR [--pattern GLOB ...] [--at N|ISO]
  uv run python tools/devops/lake_backup.py gc [--source NAME ...] [--keep-daily 14] [--keep-monthly 12] [--apply]
  uv run python tools/devops/lake_backup.py restore-catalog --source bronze_catalog --dest DIR [--at N|ISO]
  uv run python tools/devops/lake_backup.py push --name alt_pilot --root scratch/alt --exclude '*.npy'

Runs under the cross-project Drive lock so it never overlaps another project's rclone job. `gc` only prints its
plan unless --apply is given, and --apply refuses --no-lock.

A source with `export_from` ships an incremental export (weekly SQLite base + cumulative row delta, see
src/data/catalog_export.py) refreshed right before its push; `restore-catalog` restores only that export and
reassembles the databases into --dest.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
import shutil
import sys
import tempfile
import tomllib
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.config.secrets import read_secret  # noqa: E402
from src.data.catalog_export import BASE_SUFFIX, DELTA_SUFFIX, CatalogExportSpec, reassemble  # noqa: E402
from src.data.catalog_export import export as export_catalog  # noqa: E402
from src.data.lake_backup import (  # noqa: E402
    BackupError,
    BackupSource,
    GcPlan,
    LocalDirStore,
    RcloneStore,
    RemoteStore,
    gc,
    push,
    restore,
    verify,
)

DEFAULT_CONFIG = REPO / "config" / "data" / "lake_backup.toml"
STATUS_PATH = REPO / "data" / "state" / "lake_backup_status.json"
LOCK_WAIT_NOTE = "waiting for the shared Drive lock"


def _data_path(args: argparse.Namespace, configured: str) -> Path:
    if getattr(args, "data_root", None) is not None:
        return (Path(args.data_root) / Path(configured).relative_to("data")).resolve()
    return (REPO / configured).resolve()


def _export_specs(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, CatalogExportSpec]:
    """Incremental export settings of the sources that declare ``export_from``, by source name."""
    return {
        str(row["name"]): CatalogExportSpec(
            _data_path(args, str(row["export_from"])),
            rebase_after=timedelta(days=int(row["rebase_days"])),
            max_delta_ratio=float(row["rebase_delta_ratio"]),
        )
        for row in config["source"]
        if "export_from" in row
    }


def _sources(args: argparse.Namespace, config: dict[str, Any]) -> list[BackupSource]:
    if args.root:
        return [BackupSource(args.name, (REPO / args.root).resolve(), exclude=tuple(args.exclude or ()))]
    wanted = set(args.source or [])
    out = []
    for row in config["source"]:
        if wanted and row["name"] not in wanted:
            continue
        out.append(
            BackupSource(
                row["name"],
                _data_path(args, str(row["root"])),
                exclude=tuple(row.get("exclude", ())),
                immutable=bool(row.get("immutable", False)),
                segment_bytes=int(row.get("segment_mib", 256)) * 1024 * 1024,
                optional=bool(row.get("optional", False)),
            )
        )
    missing = wanted - {s.name for s in out}
    if missing:
        raise SystemExit(f"unknown source(s): {sorted(missing)}")
    return out


def _store(args: argparse.Namespace, config: dict[str, Any], name: str) -> RemoteStore:
    if args.store_dir:
        return LocalDirStore(Path(args.store_dir) / name)
    rclone = shutil.which("rclone") or str(Path.home() / ".local/bin/rclone")
    return RcloneStore(f"{config['remote']}/{name}", rclone_bin=rclone)


LOCK_WAIT_S_DEFAULT = 7200
LOCK_TIMEOUT_RC = 75


def _default_lock_file() -> Path:
    return Path(read_secret("XDG_RUNTIME_DIR", default=tempfile.gettempdir())) / "quant-gdrive.lock"


def _previous_last_ok(status_path: Path) -> str | None:
    try:
        payload = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    value = payload.get("last_ok_at")
    return str(value) if value else None


def _write_status(status_path: Path, *, rc: int, sources: dict[str, object]) -> None:
    finished_at = datetime.now(UTC).isoformat()
    last_ok_at = finished_at if rc == 0 else _previous_last_ok(status_path)
    payload = {"finished_at": finished_at, "rc": rc, "last_ok_at": last_ok_at, "sources": sources}
    status_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=str(status_path.parent),
        prefix=".lake_backup_status.", suffix=".tmp", delete=False,
    ) as handle:
        handle.write(json.dumps(payload, indent=1))
        handle.flush()
        os.fsync(handle.fileno())
        temporary = Path(handle.name)
    os.replace(temporary, status_path)


def _acquire_shared_lock(lock: object, wait_s: int, log: logging.Logger) -> bool:
    import time as _time

    deadline = _time.monotonic() + max(0, wait_s)
    log.info("[SYS] lake_backup %s", LOCK_WAIT_NOTE)
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # type: ignore[arg-type]
            return True
        except OSError:
            if _time.monotonic() >= deadline:
                return False
            _time.sleep(1.0)


def _parse_at(value: str) -> datetime | int:
    if value.isdigit():
        return int(value)
    moment = datetime.fromisoformat(value)
    if moment.tzinfo is None:
        raise argparse.ArgumentTypeError("--at timestamp needs a UTC offset")
    return moment


def _plan_summary(plan: GcPlan) -> dict[str, object]:
    mib = 1024 * 1024
    return {
        "states": plan.versions,
        "retained": [[v.number, v.day.isoformat() if v.day else None, v.lines] for v in plan.retained],
        "keep": len(plan.keep),
        "keep_mib": round(plan.keep_bytes / mib, 1),
        "delete": len(plan.delete),
        "delete_mib": round(plan.delete_bytes / mib, 1),
        "orphans": len(plan.orphans),
        "orphan_mib": round(plan.orphan_bytes / mib, 1),
        "index_lines": plan.index_lines,
        "dropped_lines": plan.dropped_lines,
        "missing": list(plan.missing[:5]),
        "applied": plan.applied,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["push", "verify", "restore", "gc", "restore-catalog"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--source", action="append")
    parser.add_argument("--name", default="adhoc")
    parser.add_argument("--root")
    parser.add_argument("--exclude", action="append")
    parser.add_argument("--store-dir")
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--pattern", action="append")
    parser.add_argument("--lock-file", type=Path, default=None)
    parser.add_argument("--lock-wait-s", type=int, default=LOCK_WAIT_S_DEFAULT)
    parser.add_argument("--no-lock", action="store_true")
    parser.add_argument("--status", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--at", type=_parse_at, default=None)
    parser.add_argument("--keep-daily", type=int, default=14)
    parser.add_argument("--keep-monthly", type=int, default=12)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    log = logging.getLogger("lake_backup")
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    sources = _sources(args, config)
    if args.command in ("restore", "restore-catalog") and (args.dest is None or len(sources) != 1):
        raise SystemExit("restore needs exactly one --source (or --root) and --dest")
    exports = _export_specs(args, config)
    if args.command == "restore-catalog" and sources[0].name not in exports:
        raise SystemExit("restore-catalog needs a source with export_from")
    if args.apply and (args.command != "gc" or args.no_lock):
        raise SystemExit("--apply is only valid for gc and requires the shared Drive lock")
    status_path = Path(args.status) if args.status is not None else STATUS_PATH

    rc = 0
    results: dict[str, object] = {}
    lock_path = Path(args.lock_file) if args.lock_file is not None else _default_lock_file()
    if args.no_lock:
        rc = _run_sources(args, config, sources, results, log, exports)
    else:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(lock_path, "w") as lock:
            if not _acquire_shared_lock(lock, int(args.lock_wait_s), log):
                log.warning("[SYS] lake_backup lock timeout path=%s wait_s=%d", str(lock_path), int(args.lock_wait_s))
                if args.command == "push":
                    _write_status(status_path, rc=LOCK_TIMEOUT_RC, sources={})
                sys.stdout.write(json.dumps({"error": "lock timeout", "lock": str(lock_path)}, ensure_ascii=False) + "\n")
                return LOCK_TIMEOUT_RC
            rc = _run_sources(args, config, sources, results, log, exports)
    if args.command == "push":
        _write_status(status_path, rc=rc, sources=results)
    sys.stdout.write(json.dumps(results, ensure_ascii=False) + "\n")
    return rc


def _run_sources(
    args: argparse.Namespace, config: dict[str, Any], sources: list[BackupSource], results: dict[str, object],
    log: logging.Logger, exports: dict[str, CatalogExportSpec] | None = None,
) -> int:
    rc = 0
    for source in sources:
        work = None
        try:
            log.info("[DATA] lake_backup command=%s source=%s status=START", args.command, source.name)
            spec = (exports or {}).get(source.name)
            if args.command == "push" and spec is not None:
                exported = export_catalog(spec, source.root, source.root.parent / f".{source.name}.work",
                                          now=datetime.now(UTC))
                log.info("[DATA] lake_backup command=export source=%s rebased=%s", source.name,
                         [report.database for report in exported if report.rebased])
            if args.command == "push" and not source.root.is_dir():
                if source.optional:
                    results[source.name] = {"skipped": "root_missing"}
                    log.info("[DATA] lake_backup command=push source=%s skipped=root_missing", source.name)
                    continue
                raise FileNotFoundError("backup source root is missing")
            store = _store(args, config, source.name)
            work_root = (args.data_root if args.data_root is not None else REPO / "data") / "state"
            work_root.mkdir(parents=True, exist_ok=True)
            work = Path(tempfile.mkdtemp(prefix=f"lake_backup_{source.name}_", dir=work_root))
            if args.command == "push":
                report = push(source, store, work, now=datetime.now(UTC))
                results[source.name] = asdict(report)
            elif args.command == "gc":
                plan = gc(source.name, store, work, now=datetime.now(UTC), keep_daily=int(args.keep_daily),
                          keep_monthly=int(args.keep_monthly), apply=bool(args.apply))
                results[source.name] = _plan_summary(plan)
            elif args.command == "verify":
                problems = verify(store, work, source.name)
                results[source.name] = {"problems": problems}
                rc = rc or (1 if problems else 0)
            elif args.command == "restore-catalog":
                staging = work / "export"
                restore_report = restore(source, store, staging, work / "fetch",
                                         patterns=("*" + BASE_SUFFIX, "*" + DELTA_SUFFIX), at=args.at)
                results[source.name] = {**asdict(restore_report), "databases": list(reassemble(staging, args.dest))}
            else:
                restore_report = restore(source, store, args.dest, work, patterns=tuple(args.pattern or ()), at=args.at)
                results[source.name] = asdict(restore_report)
            log.info("[DATA] lake_backup command=%s source=%s result=%s", args.command, source.name, results[source.name])
        except Exception as exc:
            results[source.name] = {"error": type(exc).__name__}
            # Only BackupError text is logged: it is composed by this module; other exceptions may echo caller data.
            detail = f" detail={exc}" if isinstance(exc, BackupError) else ""
            log.error("[DATA] lake_backup command=%s source=%s error=%s%s", args.command, source.name,
                      type(exc).__name__, detail)
            rc = 1
        finally:
            if work is not None:
                shutil.rmtree(work, ignore_errors=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
