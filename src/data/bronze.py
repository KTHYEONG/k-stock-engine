"""Content-addressed Bronze ingestion."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from src.core.pit import BronzeReceipt, EvidenceKind, PITDataError


class BronzeStore:
    """Append-only, content-addressed Bronze ingestion."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def import_bytes(
        self, payload: bytes, *, kind: EvidenceKind, retrieved_at: datetime, source_label: str
    ) -> BronzeReceipt:
        """Persist provider bytes without an external temporary file."""
        if not payload:
            raise PITDataError("cannot import empty Bronze payload")
        content_hash = hashlib.sha256(payload).hexdigest()
        payload_dir = self.root / kind.value / content_hash
        payload_path = payload_dir / "payload.json"
        metadata_path = payload_dir / "receipt.json"
        payload_dir.mkdir(parents=True, exist_ok=True)
        self._publish(payload_path, payload)
        if hashlib.sha256(payload_path.read_bytes()).hexdigest() != content_hash:
            raise PITDataError(f"hash mismatch for existing payload {payload_path}")
        ingested_at = datetime.now(UTC)
        if retrieved_at.tzinfo is None:
            retrieved_at = retrieved_at.replace(tzinfo=UTC)
        metadata = {
            "kind": kind.value,
            "content_hash": content_hash,
            "source_path": source_label,
            "retrieved_at": retrieved_at.isoformat(),
            "ingested_at": ingested_at.isoformat(),
        }
        self._publish(metadata_path, json.dumps(metadata, indent=2, sort_keys=True).encode("utf-8"))
        try:
            stored = json.loads(metadata_path.read_text(encoding="utf-8"))
            if stored.get("content_hash") != content_hash or stored.get("kind") != kind.value:
                raise ValueError("metadata mismatch")
            stored_retrieved = datetime.fromisoformat(stored["retrieved_at"])
            stored_ingested = datetime.fromisoformat(stored["ingested_at"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise PITDataError(f"invalid receipt {metadata_path}") from exc
        return BronzeReceipt(
            kind=kind,
            content_hash=content_hash,
            source_path=str(stored.get("source_path", source_label)),
            retrieved_at=stored_retrieved,
            ingested_at=stored_ingested,
            payload_path=payload_path,
            metadata_path=metadata_path,
        )

    @staticmethod
    def _publish(path: Path, content: bytes) -> None:
        if path.exists():
            return
        fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(content)
            with contextlib.suppress(FileExistsError):
                os.link(name, path)
        finally:
            Path(name).unlink(missing_ok=True)
