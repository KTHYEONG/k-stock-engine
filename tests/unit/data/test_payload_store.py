"""Packed Bronze payload store tests."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from src.core.pit import PITDataError
from src.data.payload_store import (
    PACK_DIR_NAME,
    PayloadMissingError,
    pack_loose,
    payload_exists,
    read_payload,
    release_payload_readers,
)


@pytest.fixture(autouse=True)
def _release_readers() -> Iterator[None]:
    release_payload_readers()
    yield
    release_payload_readers()


def _bronze(tmp_path: Path) -> Path:
    root = tmp_path / "bronze"
    (root / "catalog").mkdir(parents=True)
    return root


def _loose(root: Path, kind: str, name: str, data: bytes) -> Path:
    digest = hashlib.sha256(data).hexdigest()
    path = root / kind / digest[:16] / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_packed_file_reads_back_identically(tmp_path: Path) -> None:
    root = _bronze(tmp_path)
    bodies = {f"payload-{idx}.json": b'{"row": %d, "pad": "%s"}' % (idx, b"x" * 500) for idx in range(3)}
    paths = {name: _loose(root, "daily_market", name, body) for name, body in bodies.items()}
    report = pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
    assert report.packed == 3
    assert report.removed == 3
    for name, body in bodies.items():
        assert not paths[name].exists()
        assert read_payload(paths[name]) == body
        assert payload_exists(paths[name])


def test_removal_is_gated_by_offsite_confirmation(tmp_path: Path) -> None:
    root = _bronze(tmp_path)
    kept = _loose(root, "daily_market", "a.json", b"alpha" * 100)
    confirmed = _loose(root, "daily_market", "b.json", b"beta" * 100)
    rel_confirmed = confirmed.relative_to(root).as_posix()
    report = pack_loose(root, kinds=["daily_market"], offsite_paths={rel_confirmed}, remove=True)
    assert report.skipped_unverified == 1
    assert kept.exists()
    assert not confirmed.exists()
    assert read_payload(kept) == b"alpha" * 100
    assert read_payload(confirmed) == b"beta" * 100


def test_loose_file_wins_over_pack(tmp_path: Path) -> None:
    root = _bronze(tmp_path)
    path = _loose(root, "daily_market", "payload.json", b"original" * 100)
    pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"replacement" * 100)
    assert read_payload(path) == b"replacement" * 100


def test_immutable_violation_fails_closed(tmp_path: Path) -> None:
    root = _bronze(tmp_path)
    path = _loose(root, "daily_market", "payload.json", b"original" * 100)
    pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"tampered" * 100)
    with pytest.raises(PITDataError):
        pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=False)


def test_crash_orphan_bytes_are_preserved_without_indexing(tmp_path: Path) -> None:
    import sqlite3

    root = _bronze(tmp_path)
    first = _loose(root, "daily_market", "first.json", b"first" * 200)
    pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=False)
    packs = sorted((root / PACK_DIR_NAME / "daily_market").glob("pack-*.bin"))
    assert len(packs) == 1
    committed_end = packs[0].stat().st_size
    with packs[0].open("ab") as handle:
        handle.write(b"\x00" * 4096)
    second = _loose(root, "daily_market", "second.json", b"second" * 200)
    report = pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
    assert read_payload(first) == b"first" * 200
    assert read_payload(second) == b"second" * 200
    assert report.packed == 1
    connection = sqlite3.connect(str(root / PACK_DIR_NAME / "index.sqlite3"))
    try:
        rows = connection.execute("SELECT pack, offset, length FROM members").fetchall()
    finally:
        connection.close()
    by_pack: dict[str, int] = {}
    for pack_rel, offset, length in rows:
        by_pack[str(pack_rel)] = max(by_pack.get(str(pack_rel), 0), int(offset) + int(length))
    for pack_rel, expected in by_pack.items():
        assert (root / pack_rel).stat().st_size == expected
    assert any(int(offset) >= committed_end + 4096 for _, offset, _ in rows)
    assert packs[0].read_bytes()[committed_end:committed_end + 4096] == b"\x00" * 4096


def test_missing_everywhere_raises(tmp_path: Path) -> None:
    root = _bronze(tmp_path)
    ghost = root / "daily_market" / ("0" * 64) / "payload.json"
    with pytest.raises(PayloadMissingError):
        read_payload(ghost)
    assert payload_exists(ghost) is False


def test_catalog_and_other_directories_untouched(tmp_path: Path) -> None:
    root = _bronze(tmp_path)
    catalog_db = root / "catalog" / "catalog.sqlite3"
    catalog_db.write_bytes(b"catalog-bytes" * 100)
    other = _loose(root, "security_master", "payload.json", b"other" * 100)
    target = _loose(root, "daily_market", "payload.json", b"target" * 100)
    pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
    assert catalog_db.read_bytes() == b"catalog-bytes" * 100
    assert other.read_bytes() == b"other" * 100
    assert read_payload(target) == b"target" * 100


def test_pack_skips_unlisted_unreadable_and_stray_files(tmp_path: Path) -> None:
    root = _bronze(tmp_path)
    good = _loose(root, "daily_market", "good.json", b"good" * 200)
    locked = _loose(root, "daily_market", "locked.json", b"locked" * 200)
    locked.chmod(0o000)
    stray_dir = root / "daily_market" / PACK_DIR_NAME
    stray_dir.mkdir(parents=True, exist_ok=True)
    (stray_dir / "stray.json").write_bytes(b"stray")
    catalog_db = root / "catalog" / "catalog.sqlite3"
    catalog_db.write_bytes(b"catalog")
    try:
        report = pack_loose(
            root, kinds=["catalog", "bad/kind", "", "daily_market"], offsite_paths=None, remove=False
        )
    finally:
        locked.chmod(0o644)
    assert report.packed == 1
    assert read_payload(good) == b"good" * 200
    assert catalog_db.read_bytes() == b"catalog"


def test_gated_rerun_counts_unverified_and_stuck_removal_fails(tmp_path: Path) -> None:
    root = _bronze(tmp_path)
    kept = _loose(root, "daily_market", "a.json", b"alpha" * 100)
    confirmed = _loose(root, "daily_market", "b.json", b"beta" * 100)
    rel_confirmed = confirmed.relative_to(root).as_posix()
    pack_loose(root, kinds=["daily_market"], offsite_paths={rel_confirmed}, remove=True)
    rerun = pack_loose(root, kinds=["daily_market"], offsite_paths={rel_confirmed}, remove=True)
    assert rerun.packed == 0
    assert rerun.skipped_unverified == 1
    assert read_payload(kept) == b"alpha" * 100
    kept.parent.chmod(0o555)
    try:
        with pytest.raises(PITDataError):
            pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
    finally:
        kept.parent.chmod(0o755)
    fresh = _loose(root, "daily_market", "fresh.json", b"fresh" * 100)
    fresh.parent.chmod(0o555)
    try:
        with pytest.raises(PITDataError, match="cannot be removed"):
            pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
    finally:
        fresh.parent.chmod(0o755)
    assert read_payload(fresh) == b"fresh" * 100


def test_pack_rotation_caps_pack_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.data.payload_store as store_module

    root = _bronze(tmp_path)
    bodies = [(f"payload-{idx}.json", bytes([idx]) * 300) for idx in range(8)]
    paths = {name: _loose(root, "daily_market", name, body) for name, body in bodies}
    foreign = root / PACK_DIR_NAME / "daily_market" / "pack-abc.bin"
    foreign.parent.mkdir(parents=True, exist_ok=True)
    foreign.write_bytes(b"foreign")
    (root / PACK_DIR_NAME / "daily_market" / "pack-00002.bin").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(store_module, "_PACK_CAP_BYTES", 64)
    report = pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
    assert report.packed == 8
    packs = sorted((root / PACK_DIR_NAME / "daily_market").glob("pack-*.bin"))
    assert len([item for item in packs if item.is_file()]) >= 2
    for name, body in bodies:
        assert read_payload(paths[name]) == body


def test_damaged_store_fails_closed(tmp_path: Path) -> None:
    import sqlite3

    root = _bronze(tmp_path)
    first = _loose(root, "daily_market", "first.json", b"first" * 200)
    pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
    ghost = root / "daily_market" / ("1" * 64) / "payload.json"
    with pytest.raises(PayloadMissingError):
        read_payload(ghost)
    assert payload_exists(ghost) is False
    outside = tmp_path / "elsewhere" / "payload.json"
    assert payload_exists(outside) is False
    connection = sqlite3.connect(str(root / PACK_DIR_NAME / "index.sqlite3"))
    try:
        row = connection.execute("SELECT pack, offset, length, raw_size FROM members").fetchone()
        pack_rel, offset, length = (str(row[0]), int(row[1]), int(row[2]))
    finally:
        connection.close()
    pack_bin = root / pack_rel
    pack_bin.unlink()
    with pytest.raises(PayloadMissingError):
        read_payload(first)
    pack_bin.parent.mkdir(parents=True, exist_ok=True)
    pack_bin.write_bytes(b"\x00" * (offset + length - 1))
    with pytest.raises(PayloadMissingError):
        read_payload(first)
    pack_bin.write_bytes(b"\xff" * (offset + length))
    with pytest.raises(PayloadMissingError):
        read_payload(first)


def test_corrupt_index_reads_fail_closed(tmp_path: Path) -> None:
    root = tmp_path / "bronze-broken"
    (root / "catalog").mkdir(parents=True)
    target = _loose(root, "daily_market", "payload.json", b"body" * 200)
    pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
    (root / PACK_DIR_NAME / "index.sqlite3").write_bytes(b"corrupt")
    with pytest.raises(PayloadMissingError):
        read_payload(target)
    assert payload_exists(target) is False


def test_rel_posix_rejects_paths_outside_the_root(tmp_path: Path) -> None:
    from src.data.payload_store import _rel_posix

    root = _bronze(tmp_path)
    with pytest.raises(PayloadMissingError):
        _rel_posix(root, tmp_path / "elsewhere" / "payload.json")


def test_unwritable_pack_file_keeps_orphan_for_next_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.data.payload_store as store_module

    monkeypatch.setattr(store_module, "_PACK_CAP_BYTES", 128)
    root = _bronze(tmp_path)
    first = _loose(root, "daily_market", "first.json", b"first" * 200)
    pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=False)
    packs = sorted((root / PACK_DIR_NAME / "daily_market").glob("pack-*.bin"))
    assert len(packs) == 1
    with packs[0].open("ab") as handle:
        handle.write(b"\x00" * 4096)
    packs[0].chmod(0o444)
    second = _loose(root, "daily_market", "second.json", b"second" * 200)
    try:
        report = pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=False)
    finally:
        packs[0].chmod(0o644)
    assert report.packed == 1
    assert read_payload(first) == b"first" * 200
    assert read_payload(second) == b"second" * 200


def test_unwritable_pack_directory_fails_closed(tmp_path: Path) -> None:
    root = _bronze(tmp_path)
    _loose(root, "daily_market", "payload.json", b"body" * 200)
    pack_dir = root / PACK_DIR_NAME / "daily_market"
    pack_dir.mkdir(parents=True, exist_ok=True)
    pack_dir.chmod(0o555)
    try:
        with pytest.raises(PITDataError):
            pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=False)
    finally:
        pack_dir.chmod(0o755)


def test_existing_loose_file_outside_bronze_root_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "payload.json"
    path.write_bytes(b"outside")
    with pytest.raises(PayloadMissingError):
        read_payload(path)
    assert not payload_exists(path)


def test_corrupt_indexed_member_never_removes_the_remaining_loose_copy(tmp_path: Path) -> None:
    root = _bronze(tmp_path)
    path = _loose(root, "daily_market", "payload.json", b"original" * 100)
    pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=False)
    pack = next((root / PACK_DIR_NAME / "daily_market").glob("pack-*.bin"))
    pack.write_bytes(b"\xff" * pack.stat().st_size)
    with pytest.raises(PITDataError):
        pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
    assert path.read_bytes() == b"original" * 100
    path.unlink()
    assert not payload_exists(path)


def test_kind_traversal_and_symlinks_cannot_pack_catalog_or_external_files(tmp_path: Path) -> None:
    root = _bronze(tmp_path)
    catalog = root / "catalog" / "catalog.sqlite3"
    catalog.write_bytes(b"catalog")
    outside = tmp_path / "external.json"
    outside.write_bytes(b"outside")
    report = pack_loose(root, kinds=[".", "..", "catalog"], offsite_paths=None, remove=True)
    assert report.packed == 0
    assert catalog.read_bytes() == b"catalog"
    directory = root / "daily_market"
    directory.mkdir()
    (directory / "external.json").symlink_to(outside)
    with pytest.raises(PITDataError):
        pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
    assert outside.read_bytes() == b"outside"


def test_oversized_member_stays_loose(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.data.payload_store as store_module

    root = _bronze(tmp_path)
    path = _loose(root, "daily_market", "payload.json", b"large")
    monkeypatch.setattr(store_module, "_PACK_CAP_BYTES", 1)
    with pytest.raises(PITDataError, match="capacity"):
        pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
    assert path.read_bytes() == b"large"


def _pack_in_process(root: Path) -> int:
    return pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True).packed


def test_concurrent_packers_preserve_every_member(tmp_path: Path) -> None:
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    root = _bronze(tmp_path)
    paths = [_loose(root, "daily_market", f"{i}.json", str(i).encode() * 50) for i in range(16)]
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        assert sum(pool.map(_pack_in_process, [root, root])) == len(paths)
    for i, path in enumerate(paths):
        assert not path.exists()
        assert read_payload(path) == str(i).encode() * 50


def test_invalid_index_location_and_truncated_pack_fail_closed(tmp_path: Path) -> None:
    import sqlite3

    root = _bronze(tmp_path)
    path = _loose(root, "daily_market", "first.json", b"first" * 100)
    pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
    db = root / PACK_DIR_NAME / "index.sqlite3"
    with sqlite3.connect(db) as connection:
        original = connection.execute("SELECT pack FROM members").fetchone()[0]
        connection.execute("UPDATE members SET pack = '../external.bin'")
    assert not payload_exists(path)
    with sqlite3.connect(db) as connection:
        connection.execute("UPDATE members SET pack = ?", (original,))
    (root / original).write_bytes(b"")
    fresh = _loose(root, "daily_market", "second.json", b"second" * 100)
    with pytest.raises(PITDataError, match="truncated"):
        pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
    assert fresh.read_bytes() == b"second" * 100


def test_valid_but_wrong_packed_bytes_do_not_authorize_removal(tmp_path: Path) -> None:
    import sqlite3

    import pyarrow as pa

    root = _bronze(tmp_path)
    path = _loose(root, "daily_market", "payload.json", b"original" * 100)
    pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=False)
    altered = bytes(pa.Codec("zstd", compression_level=10).compress(b"altered" * 100))
    with sqlite3.connect(root / PACK_DIR_NAME / "index.sqlite3") as connection:
        pack = connection.execute("SELECT pack FROM members").fetchone()[0]
        connection.execute("UPDATE members SET offset=0, length=?, raw_size=?", (len(altered), 700))
    (root / pack).write_bytes(altered)
    with pytest.raises(PITDataError, match="hash mismatch"):
        pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
    assert path.read_bytes() == b"original" * 100


def test_index_commit_failure_preserves_loose_copy_and_orphan_bytes(tmp_path: Path) -> None:
    import sqlite3

    root = _bronze(tmp_path)
    pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=False)
    db = root / PACK_DIR_NAME / "index.sqlite3"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TRIGGER block_insert BEFORE INSERT ON members BEGIN SELECT RAISE(ABORT, 'blocked'); END")
    path = _loose(root, "daily_market", "payload.json", b"body" * 100)
    with pytest.raises(PITDataError, match="uncommitted"):
        pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
    assert read_payload(path) == b"body" * 100
    pack = next((root / PACK_DIR_NAME / "daily_market").glob("pack-*.bin"))
    orphan = pack.read_bytes()
    with sqlite3.connect(db) as connection:
        assert connection.execute("SELECT COUNT(*) FROM members").fetchone()[0] == 0
        connection.execute("DROP TRIGGER block_insert")
    pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
    assert read_payload(path) == b"body" * 100
    assert pack.read_bytes() == orphan


def test_packing_requires_a_catalog_root(tmp_path: Path) -> None:
    with pytest.raises(PITDataError, match="catalog"):
        pack_loose(tmp_path, kinds=["daily_market"], offsite_paths=None, remove=True)


def test_symlink_pack_directories_cannot_receive_external_writes(tmp_path: Path) -> None:
    root = _bronze(tmp_path)
    _loose(root, "daily_market", "payload.json", b"body")
    outside = tmp_path / "outside"
    outside.mkdir()
    packs = root / PACK_DIR_NAME
    packs.symlink_to(outside, target_is_directory=True)
    with pytest.raises(PITDataError, match="symlink"):
        pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
    packs.unlink()
    packs.mkdir()
    (packs / "daily_market").symlink_to(outside, target_is_directory=True)
    with pytest.raises(PITDataError, match="symlink"):
        pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
    assert list(outside.iterdir()) == []


def test_malformed_index_offsets_are_not_readable(tmp_path: Path) -> None:
    import sqlite3

    root = _bronze(tmp_path)
    path = _loose(root, "daily_market", "payload.json", b"body")
    pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
    with sqlite3.connect(root / PACK_DIR_NAME / "index.sqlite3") as connection:
        connection.execute("UPDATE members SET offset='invalid'")
    assert not payload_exists(path)


def test_index_replaced_mid_process_finds_new_member(tmp_path: Path) -> None:
    import sqlite3

    import src.data.payload_store as store_module

    release_payload_readers()
    try:
        root = _bronze(tmp_path)
        first = _loose(root, "daily_market", "first.json", b"first" * 200)
        pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
        assert read_payload(first) == b"first" * 200
        db_path = root / PACK_DIR_NAME / "index.sqlite3"
        readers = store_module._reader_cache()
        old_conn, _, _ = readers[str(db_path)]
        second = _loose(root, "daily_market", "second.json", b"second" * 200)
        db_path.unlink()
        pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
        assert read_payload(second) == b"second" * 200
        with pytest.raises(sqlite3.ProgrammingError):
            old_conn.execute("SELECT 1")
    finally:
        release_payload_readers()


def test_concurrent_writer_visible_without_release(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    import src.data.payload_store as store_module

    release_payload_readers()
    try:
        root = _bronze(tmp_path)
        first = _loose(root, "daily_market", "first.json", b"first" * 200)
        pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
        assert read_payload(first) == b"first" * 200
        second = _loose(root, "daily_market", "second.json", b"second" * 200)
        second.unlink()
        with pytest.raises(PayloadMissingError, match="Bronze payload is missing"):
            read_payload(second)
        reader = store_module._reader_cache()[str(root / PACK_DIR_NAME / "index.sqlite3")][0]
        assert not reader.in_transaction
        second.write_bytes(b"second" * 200)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(_pack_in_process, root).result()
        assert read_payload(second) == b"second" * 200
        assert store_module._reader_cache()[str(root / PACK_DIR_NAME / "index.sqlite3")][0] is reader
        assert not reader.in_transaction
    finally:
        release_payload_readers()


def test_one_connection_per_thread_and_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3 as sqlite3_module
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Lock, get_ident

    import src.data.payload_store as store_module

    release_payload_readers()
    try:
        root = _bronze(tmp_path)
        path = _loose(root, "daily_market", "payload.json", b"body" * 200)
        pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
        release_payload_readers()
        real_connect = sqlite3_module.connect
        calls: list[int] = []
        lock = Lock()
        barrier = Barrier(3)

        def _counted(*args: object, **kwargs: object) -> sqlite3_module.Connection:
            with lock:
                calls.append(get_ident())
            return real_connect(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(store_module.sqlite3, "connect", _counted)

        def _read_many(_: int) -> bytes:
            barrier.wait(timeout=10)
            try:
                for _ in range(5):
                    assert read_payload(path) == b"body" * 200
                return b"ok"
            finally:
                release_payload_readers()

        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(_read_many, range(3)))
        assert results == [b"ok", b"ok", b"ok"]
        assert len(calls) == len(set(calls)) == 3
    finally:
        release_payload_readers()


def test_outside_root_error_preserved(tmp_path: Path) -> None:
    release_payload_readers()
    try:
        root = _bronze(tmp_path)
        _loose(root, "daily_market", "payload.json", b"body")
        outside = tmp_path / "elsewhere" / "payload.json"
        with pytest.raises(PayloadMissingError) as first_exc:
            read_payload(outside)
        with pytest.raises(PayloadMissingError) as second_exc:
            read_payload(outside)
        expected = f"Bronze file is outside any Bronze root: {outside}"
        assert str(first_exc.value) == str(second_exc.value) == expected
    finally:
        release_payload_readers()


def test_release_reclaims_connections(tmp_path: Path) -> None:
    import sqlite3

    import src.data.payload_store as store_module

    release_payload_readers()
    try:
        root = _bronze(tmp_path)
        path = _loose(root, "daily_market", "payload.json", b"body" * 200)
        pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
        assert read_payload(path) == b"body" * 200
        assert len(store_module._reader_cache()) >= 1
        old_connection = store_module._reader_cache()[str(root / PACK_DIR_NAME / "index.sqlite3")][0]
        release_payload_readers()
        assert len(store_module._reader_cache()) == 0
        assert not store_module._root_cache()
        assert not store_module._pack_path_cache()
        with pytest.raises(sqlite3.ProgrammingError):
            old_connection.execute("SELECT 1")
        assert read_payload(path) == b"body" * 200
    finally:
        release_payload_readers()


def test_bronze_root_for_caches_per_thread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.data.payload_store import _bronze_root_for

    release_payload_readers()
    try:
        root = _bronze(tmp_path)
        path = _loose(root, "daily_market", "payload.json", b"body")
        assert _bronze_root_for(path) == root.resolve()
        with monkeypatch.context() as patch:
            def _unexpected_resolve(self: Path, strict: bool = False) -> Path:
                pytest.fail("cached root discovery must not resolve paths")

            patch.setattr(Path, "resolve", _unexpected_resolve)
            assert _bronze_root_for(path) == root
    finally:
        release_payload_readers()


def test_lookup_with_directory_index_fails_closed(tmp_path: Path) -> None:
    release_payload_readers()
    try:
        root = _bronze(tmp_path)
        path = _loose(root, "daily_market", "payload.json", b"body" * 200)
        pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
        assert read_payload(path) == b"body" * 200
        release_payload_readers()
        (root / PACK_DIR_NAME / "index.sqlite3").unlink()
        (root / PACK_DIR_NAME / "index.sqlite3").mkdir()
        with pytest.raises(PayloadMissingError):
            read_payload(path)
    finally:
        release_payload_readers()


def test_lookup_connect_failure_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3 as sqlite3_module

    import src.data.payload_store as store_module

    release_payload_readers()
    try:
        root = _bronze(tmp_path)
        path = _loose(root, "daily_market", "payload.json", b"body" * 200)
        pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
        release_payload_readers()

        def _broken(*args: object, **kwargs: object) -> sqlite3_module.Connection:
            raise sqlite3_module.OperationalError("locked")

        monkeypatch.setattr(store_module.sqlite3, "connect", _broken)
        with pytest.raises(PayloadMissingError):
            read_payload(path)
    finally:
        release_payload_readers()


@pytest.mark.parametrize("warm_cache", [False, True])
def test_symlinked_payload_outside_root_rejected(tmp_path: Path, warm_cache: bool) -> None:
    release_payload_readers()
    try:
        root = _bronze(tmp_path)
        sibling = _loose(root, "daily_market", "sibling.json", b"sibling" * 100)
        if warm_cache:
            assert read_payload(sibling) == b"sibling" * 100
        outside = tmp_path / "outside.json"
        outside.write_bytes(b"outside")
        link = sibling.parent / "link.json"
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(outside)
        with pytest.raises(PayloadMissingError, match="outside its Bronze root"):
            read_payload(link)
    finally:
        release_payload_readers()


def test_relative_paths_follow_current_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    roots = []
    for name in ("first", "second"):
        base = tmp_path / name
        root = _bronze(base)
        path = root / "daily_market" / "payload.json"
        path.parent.mkdir()
        path.write_bytes(name.encode())
        pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
        roots.append(base)
    for base in roots:
        monkeypatch.chdir(base)
        assert read_payload(Path("bronze/daily_market/payload.json")) == base.name.encode()


def test_symlinked_loose_payload_uses_its_parent_bronze_root(tmp_path: Path) -> None:
    root = _bronze(tmp_path)
    target = root / "target.json"
    target.write_bytes(b"target")
    link = root / "daily_market" / "payload.json"
    link.parent.mkdir()
    link.symlink_to(target)
    assert read_payload(link) == b"target"


def test_warm_payload_read_resolves_candidate_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _bronze(tmp_path)
    path = _loose(root, "daily_market", "payload.json", b"body" * 200)
    pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
    assert read_payload(path) == b"body" * 200
    calls: list[object] = []
    real_realpath = os.path.realpath

    def _counted(filename, *args, **kwargs):
        calls.append(filename)
        return real_realpath(filename, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os.path, "realpath", _counted)
        assert read_payload(path) == b"body" * 200
    assert calls == [path]


def test_selected_subset_packs_only_selected_and_leaves_rest_loose(tmp_path: Path) -> None:
    root = _bronze(tmp_path)
    bodies = {"daily_market": b"sel" * 100, "investor_flow": b"flow" * 100}
    chosen = [_loose(root, "daily_market", f"s{idx}.json", bodies["daily_market"]) for idx in range(3)]
    chosen.append(_loose(root, "investor_flow", "s-flow.json", bodies["investor_flow"]))
    other = _loose(root, "daily_market", "other.json", b"other" * 100)
    rels = {path.relative_to(root).as_posix() for path in chosen}
    report = pack_loose(root, kinds=["daily_market", "investor_flow"], offsite_paths=rels, remove=True, paths=rels)
    assert report.packed == len(rels)
    assert report.removed == len(rels)
    for path in chosen:
        assert not path.exists()
        assert read_payload(path) == bodies[path.relative_to(root).parts[0]]
    assert other.read_bytes() == b"other" * 100
    assert read_payload(other) == b"other" * 100


def test_selected_paths_do_not_walk_kind_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _bronze(tmp_path)
    chosen = _loose(root, "daily_market", "a.json", b"alpha" * 100)
    rel = chosen.relative_to(root).as_posix()

    def _forbidden(self: Path, pattern: str) -> Iterator[Path]:
        raise AssertionError("rglob must not run when paths are given")

    monkeypatch.setattr(Path, "rglob", _forbidden)
    report = pack_loose(root, kinds=["daily_market"], offsite_paths={rel}, remove=True, paths={rel})
    assert report.packed == 1
    monkeypatch.undo()
    assert read_payload(chosen) == b"alpha" * 100


def test_selected_missing_path_is_skipped_and_escaping_symlink_raises(tmp_path: Path) -> None:
    root = _bronze(tmp_path)
    outside = tmp_path / "outside.json"
    outside.write_bytes(b"outside" * 100)
    link = root / "daily_market" / "escape.json"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(outside)
    report = pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=False,
                        paths={"daily_market/missing.json"})
    assert report.packed == 0
    with pytest.raises(PITDataError, match="escapes its kind directory"):
        pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=False,
                   paths={"daily_market/escape.json"})


def test_selected_members_are_indexed_in_sorted_path_order(tmp_path: Path) -> None:
    import sqlite3

    from src.data.payload_store import _index_path

    root = _bronze(tmp_path)
    names = ["c.json", "a.json", "b.json"]
    rels = {path.relative_to(root).as_posix() for path in (_loose(root, "daily_market", name, name.encode() * 200) for name in names)}
    report = pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=False, paths=rels)
    assert report.packed == len(names)
    with sqlite3.connect(_index_path(root)) as connection:
        rows = connection.execute("SELECT rel_path FROM members ORDER BY offset").fetchall()
    assert [row[0] for row in rows] == sorted(rels)


def test_unselected_unreadable_files_are_never_read(tmp_path: Path) -> None:
    root = _bronze(tmp_path)
    chosen = _loose(root, "daily_market", "pick.json", b"pick" * 100)
    hidden = _loose(root, "daily_market", "hidden.json", b"hidden" * 100)
    hidden.chmod(0o000)
    try:
        report = pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True,
                            paths={chosen.relative_to(root).as_posix()})
    finally:
        hidden.chmod(0o644)
    assert report.packed == 1
    assert hidden.exists()
    assert not chosen.exists()


def test_active_pack_resolved_once_per_kind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.data.payload_store as store_module

    root = _bronze(tmp_path)
    written: list[tuple[Path, bytes]] = []
    for idx in range(5):
        body = f"daily-{idx}".encode() * 20
        written.append((_loose(root, "daily_market", f"d-{idx}.json", body), body))
    for idx in range(3):
        body = f"industry-{idx}".encode() * 20
        written.append((_loose(root, "industry", f"i-{idx}.json", body), body))
    original = store_module._current_pack
    calls: list[str] = []

    def spy(bronze_root: Path, kind: str, connection: object) -> tuple[str, Path]:
        calls.append(kind)
        return original(bronze_root, kind, connection)

    monkeypatch.setattr(store_module, "_current_pack", spy)
    report = pack_loose(root, kinds=["daily_market", "industry"], offsite_paths=None, remove=True)
    assert len(calls) == 2
    assert report.packed == 8
    for path, body in written:
        assert read_payload(path) == body


def test_rotation_carries_across_files_with_cached_pack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import src.data.payload_store as store_module

    root = _bronze(tmp_path)
    bodies = [(f"blob-{idx}.bin", os.urandom(200)) for idx in range(6)]
    paths = {name: _loose(root, "daily_market", name, body) for name, body in bodies}
    monkeypatch.setattr(store_module, "_PACK_CAP_BYTES", 512)
    report = pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
    assert report.packed == 6
    packs = sorted((root / PACK_DIR_NAME / "daily_market").glob("pack-*.bin"))
    assert len(packs) >= 2
    assert all(item.stat().st_size <= 512 for item in packs)
    for name, body in bodies:
        assert read_payload(paths[name]) == body


def _reference_read(path: Path) -> bytes:
    """Pre-optimization read_payload algorithm: pathlib resolve, relative_to, and Path-based packs check."""
    from src.data.payload_store import _bronze_root_for, _read_packed

    candidate = Path(path)
    bronze_root = _bronze_root_for(candidate)
    try:
        resolved = candidate.resolve()
        rel_path = resolved.relative_to(bronze_root).as_posix()
    except (OSError, ValueError) as exc:
        raise PayloadMissingError(f"Bronze file is outside its Bronze root: {path}") from exc
    try:
        loose = candidate.read_bytes()
    except FileNotFoundError:
        loose = None
    except OSError as exc:
        raise PayloadMissingError(f"Bronze payload is unreadable: {path}") from exc
    if loose is not None:
        return loose
    return _read_packed(bronze_root, rel_path)


def _outcome(read, path: Path) -> tuple:
    try:
        return ("ok", read(path))
    except Exception as exc:
        return ("err", type(exc), str(exc))


def test_read_payload_matches_reference_matrix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _bronze(tmp_path)
    packed = _loose(root, "daily_market", "packed.json", b"packed" * 50)
    both = _loose(root, "daily_market", "both.json", b"both" * 50)
    pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
    both.parent.mkdir(parents=True, exist_ok=True)
    both.write_bytes(b"both-loose")
    loose = _loose(root, "dart", "loose.json", b"loose" * 50)
    (root / "dart" / "dir").mkdir()
    outside = tmp_path / "outside.json"
    outside.write_bytes(b"outside")
    os.symlink(outside, root / "dart" / "escape.json")
    os.symlink(loose, root / "dart" / "inside.json")
    sibling_file = tmp_path / "bronze-x" / "dart" / "s.json"
    sibling_file.parent.mkdir(parents=True)
    sibling_file.write_bytes(b"sibling")
    os.symlink(sibling_file, root / "dart" / "sibling-link.json")
    link_root = tmp_path / "link-root"
    os.symlink(root, link_root)
    monkeypatch.chdir(root)
    loose_rel = loose.relative_to(root)
    cases = [
        packed,
        both,
        loose,
        root / "daily_market" / "missing.json",
        root / "dart" / "nope.json",
        link_root / loose_rel,
        link_root / "daily_market" / packed.parent.name / "packed.json",
        loose.parent / "x" / ".." / "loose.json",
        root / "dart" / ".." / ".." / "outside.json",
        root / "dart" / "inside.json",
        root / "dart" / "escape.json",
        root / "dart" / "sibling-link.json",
        root / "dart" / "dir",
        root,
        loose_rel,
        Path("daily_market") / packed.parent.name / "packed.json",
    ]
    for case in cases:
        release_payload_readers()
        expected = _outcome(_reference_read, case)
        release_payload_readers()
        assert _outcome(read_payload, case) == expected, case

    loose_bytes = ("ok", b"loose" * 50)
    for case in (link_root / loose_rel, loose_rel, root / "dart" / "inside.json"):
        assert _outcome(read_payload, case) == loose_bytes, case
    rejected = _outcome(read_payload, root / "dart" / "sibling-link.json")
    assert rejected[:2] == ("err", PayloadMissingError)
    assert rejected[2] == f"Bronze file is outside its Bronze root: {root / 'dart' / 'sibling-link.json'}"


def test_pack_member_outside_packs_dir_is_rejected_on_warm_cache(tmp_path: Path) -> None:
    import sqlite3

    import src.data.payload_store as store

    root = _bronze(tmp_path)
    path = _loose(root, "daily_market", "p.json", b"x" * 40)
    pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
    assert read_payload(path) == b"x" * 40
    assert store._layout_cache()
    (root / "daily_market" / "decoy.bin").write_bytes(b"decoy")
    with sqlite3.connect(root / PACK_DIR_NAME / "index.sqlite3") as connection:
        connection.execute(
            "UPDATE members SET pack = ? WHERE rel_path = ?",
            ("daily_market/decoy.bin", path.relative_to(root).as_posix()),
        )

    with pytest.raises(PayloadMissingError, match="invalid Bronze pack member"):
        read_payload(path)


def test_symlink_loop_still_raises_runtime_error(tmp_path: Path) -> None:
    root = _bronze(tmp_path)
    first = root / "dart" / "a.json"
    second = root / "dart" / "b.json"
    first.parent.mkdir(parents=True)
    os.symlink(second, first)
    os.symlink(first, second)

    with pytest.raises(RuntimeError) as expected:
        first.resolve()
    with pytest.raises(RuntimeError) as actual:
        read_payload(first)
    assert str(actual.value) == str(expected.value)


def test_release_clears_new_memos(tmp_path: Path) -> None:
    import src.data.payload_store as store

    root = _bronze(tmp_path)
    path = _loose(root, "daily_market", "p.json", b"x" * 10)
    pack_loose(root, kinds=["daily_market"], offsite_paths=None, remove=True)
    assert read_payload(path) == b"x" * 10
    assert store._layout_cache()
    assert store._pack_path_cache()

    release_payload_readers()

    assert store._layout_cache() == {}
    assert store._pack_path_cache() == {}
    assert store._root_cache() == {}
