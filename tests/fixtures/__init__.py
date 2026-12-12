"""Shared test fixtures replacing per-file helper copies."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from tests.fixtures.catalog_fixtures import blob_for, register_fact_page, seed_corp_code_bridge, seed_receipts

__all__ = [
    "blob_for",
    "fake_transport",
    "fixture_dataset_dir",
    "publish_fixture_dataset",
    "register_fact_page",
    "scope_runtime",
    "seed_corp_code_bridge",
    "seed_receipts",
    "write_fixture_partition",
]


def fake_transport(*, responses: list[Any] | None = None, fail: Exception | None = None):
    """Return a scripted transport callable with an attempt log and fake clock.

    The callable mimics the ``request_json(endpoint, params)`` seam used by
    provider clients: each call records ``(endpoint, params)`` in ``calls``
    and replays the next scripted response. ``now`` advances one second per
    attempt to emulate pacing without network access.
    """
    from datetime import UTC, datetime, timedelta

    script = list(responses or [])
    calls: list[tuple[str, dict[str, Any]]] = []
    state = {"now": datetime(2026, 1, 2, tzinfo=UTC)}

    def _request(endpoint: str, params: dict[str, Any]) -> Any:
        calls.append((endpoint, dict(params)))
        state["now"] = state["now"] + timedelta(seconds=1)
        if fail is not None:
            raise fail
        if script:
            action = script[min(len(calls) - 1, len(script) - 1)]
            if isinstance(action, Exception):
                raise action
            return action
        return {"status": "000", "list": []}

    def _now() -> Any:
        return state["now"]

    _request.calls = calls  # type: ignore[attr-defined]
    _request.now = _now  # type: ignore[attr-defined]
    return _request


def scope_runtime(tmp_path: Path):
    """Return a minimal scoped workspace with a registry for fixture tests."""
    from src.data.runtime import load_data_runtime

    runtime = load_data_runtime(
        scope_config=Path("config/research/kr_swing_2019_v1.toml"),
        data_root=tmp_path / "data",
    )
    runtime.workspace.initialize()
    return runtime


def publish_fixture_dataset(
    layer_root: Path,
    kind: str,
    partitions: dict[str, Any],
    *,
    layer: str = "silver",
    label: str | None = None,
):
    """Wrap :func:`src.data.datasets.publish_dataset` for fixture datasets.

    ``label`` enters the identity params so fixtures of one kind publish distinct datasets.
    """
    import polars as pl

    from src.data.datasets import publish_dataset

    frames = {path: value for path, value in partitions.items() if isinstance(value, (pl.DataFrame, Path))}
    identity = _fixture_identity(kind, layer=layer, label=label)
    return publish_dataset(layer_root=layer_root, identity=identity, partitions=frames)


def fixture_dataset_dir(layer_root: Path, kind: str, *, layer: str = "silver", label: str | None = None) -> Path:
    """Directory that :func:`publish_fixture_dataset` publishes for the same arguments."""
    from src.data.datasets import dataset_id_for

    return Path(layer_root) / dataset_id_for(_fixture_identity(kind, layer=layer, label=label))


def _fixture_identity(kind: str, *, layer: str, label: str | None):
    from src.data.datasets import DatasetIdentity, DatasetLayer

    return DatasetIdentity(
        kind=kind,
        layer=DatasetLayer.GOLD if layer == "gold" else DatasetLayer.SILVER,
        policy_version=f"{kind}-fixture-v1",
        inputs={},
        params={} if label is None else {"label": label},
    )


def write_fixture_partition(dataset_dir: Path, relative_path: str, frame: Any) -> Path:
    """Write or replace one partition of a published fixture dataset and re-seal its manifest.

    The dataset id depends only on the identity, so the rewritten manifest stays a valid
    current-schema manifest that passes :func:`src.data.datasets.verify_dataset`.
    """
    import dataclasses

    from src.data.datasets import MANIFEST_NAME, DatasetPartition, _write_manifest, file_sha256, load_manifest

    directory = Path(dataset_dir)
    manifest = load_manifest(directory)
    out_path = directory / relative_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(out_path)
    entry = DatasetPartition(path=relative_path, rows=int(frame.height), sha256=file_sha256(out_path))
    partitions = [part for part in manifest.partitions if part.path != relative_path]
    partitions = sorted([*partitions, entry], key=lambda part: part.path)
    _write_manifest(
        directory / MANIFEST_NAME,
        dataclasses.replace(
            manifest, partitions=tuple(partitions), rows=sum(part.rows for part in partitions)
        ),
    )
    return out_path
