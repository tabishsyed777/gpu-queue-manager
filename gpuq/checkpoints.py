"""Crash-safe, checksum-verified checkpoint storage.

A checkpoint is only visible after its manifest has been atomically installed.
Both the payload and the manifest are written to a temporary file, fsynced,
and renamed. A crash at any point leaves either the previous checkpoint or the
new one intact -- never a half-written manifest pointing at a partial payload.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set


class CheckpointError(RuntimeError):
    pass


class CheckpointMissing(CheckpointError):
    pass


class CheckpointCorrupt(CheckpointError):
    pass


class DiskFullError(CheckpointError):
    pass


class InjectedCrash(CheckpointError):
    pass


@dataclass
class CheckpointFaults:
    """Deterministic fault injection hooks, indexed by save ordinal (1-based)."""

    crash_after_temp_write: Set[int] = field(default_factory=set)
    crash_after_rename: Set[int] = field(default_factory=set)
    corrupt_after_write: Set[int] = field(default_factory=set)
    missing_after_write: Set[int] = field(default_factory=set)
    disk_full_on: Set[int] = field(default_factory=set)


@dataclass(frozen=True)
class CheckpointRecord:
    job_id: str
    sequence: int
    payload_path: Path
    manifest_path: Path
    sha256: str
    size: int
    created_at: float
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "sequence": self.sequence,
            "payload_path": str(self.payload_path),
            "manifest_path": str(self.manifest_path),
            "sha256": self.sha256,
            "size": self.size,
            "created_at": self.created_at,
            "metadata": self.metadata,
        }


@dataclass
class CheckpointLoad:
    record: CheckpointRecord
    payload: Dict[str, Any]
    skipped: List[str] = field(default_factory=list)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _safe_name(job_id: str) -> str:
    cleaned = "".join(c if c.isalnum() or c in "-_." else "_" for c in job_id)
    return cleaned or "job"


class CheckpointStore:
    def __init__(
        self,
        root: Path | str,
        capacity_bytes: Optional[int] = None,
        faults: Optional[CheckpointFaults] = None,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.capacity_bytes = capacity_bytes
        self.faults = faults or CheckpointFaults()
        self.save_count = 0
        self.load_errors: List[str] = []

    def job_dir(self, job_id: str) -> Path:
        return self.root / _safe_name(job_id)

    def _payload_name(self, seq: int) -> str:
        return f"checkpoint-{seq:06d}.json"

    def _manifest_name(self, seq: int) -> str:
        return f"manifest-{seq:06d}.json"

    def used_bytes(self) -> int:
        total = 0
        if not self.root.exists():
            return 0
        for path in self.root.rglob("*"):
            if path.is_file():
                try:
                    total += path.stat().st_size
                except OSError:
                    pass
        return total

    def save(
        self,
        job_id: str,
        sequence: int,
        payload: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None,
        verify: bool = True,
    ) -> CheckpointRecord:
        self.save_count += 1
        ordinal = self.save_count
        job_dir = self.job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=True)

        payload_bytes = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), default=str
        ).encode("utf-8")
        payload_sha = _sha256(payload_bytes)
        manifest: Dict[str, Any] = {
            "schema_version": 1,
            "job_id": job_id,
            "sequence": sequence,
            "payload": self._payload_name(sequence),
            "sha256": payload_sha,
            "size": len(payload_bytes),
            "created_at": time.time(),
            "metadata": metadata or {},
        }
        manifest_bytes = json.dumps(
            manifest, sort_keys=True, separators=(",", ":"), default=str
        ).encode("utf-8")

        if ordinal in self.faults.disk_full_on:
            raise DiskFullError("injected disk full")
        if self.capacity_bytes is not None:
            projected = self.used_bytes() + len(payload_bytes) + len(manifest_bytes)
            if projected > self.capacity_bytes:
                raise DiskFullError(
                    f"checkpoint needs {len(payload_bytes) + len(manifest_bytes)} bytes; "
                    f"store capacity {self.capacity_bytes} bytes is exhausted"
                )

        payload_path = job_dir / self._payload_name(sequence)
        manifest_path = job_dir / self._manifest_name(sequence)
        temp_payload = job_dir / f".tmp-payload-{sequence}-{uuid.uuid4().hex}"
        temp_manifest = job_dir / f".tmp-manifest-{sequence}-{uuid.uuid4().hex}"

        with open(temp_payload, "wb") as handle:
            handle.write(payload_bytes)
            handle.flush()
            os.fsync(handle.fileno())

        if ordinal in self.faults.crash_after_temp_write:
            # Simulate a process crash: the temp file is left behind and the
            # previous manifest still points at the previous good payload.
            raise InjectedCrash("injected crash after writing checkpoint temp file")

        os.replace(temp_payload, payload_path)
        _fsync_dir(job_dir)

        if ordinal in self.faults.crash_after_rename:
            raise InjectedCrash("injected crash after renaming checkpoint payload")

        with open(temp_manifest, "wb") as handle:
            handle.write(manifest_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_manifest, manifest_path)
        _fsync_dir(job_dir)

        if ordinal in self.faults.missing_after_write:
            payload_path.unlink(missing_ok=True)
        if ordinal in self.faults.corrupt_after_write:
            with open(payload_path, "ab") as handle:
                handle.write(b"corruption")

        record = CheckpointRecord(
            job_id=job_id,
            sequence=sequence,
            payload_path=payload_path,
            manifest_path=manifest_path,
            sha256=payload_sha,
            size=len(payload_bytes),
            created_at=float(manifest["created_at"]),
            metadata=dict(metadata or {}),
        )
        if verify:
            try:
                self.load(job_id, sequence)
            except CheckpointError:
                raise
        return record

    def sequences(self, job_id: str) -> List[int]:
        job_dir = self.job_dir(job_id)
        if not job_dir.exists():
            return []
        result: List[int] = []
        for path in job_dir.glob("manifest-*.json"):
            try:
                result.append(int(path.stem.split("-")[1]))
            except (IndexError, ValueError):
                continue
        return sorted(result)

    def load(self, job_id: str, sequence: int) -> CheckpointLoad:
        job_dir = self.job_dir(job_id)
        manifest_path = job_dir / self._manifest_name(sequence)
        if not manifest_path.exists():
            raise CheckpointMissing(f"checkpoint manifest missing for {job_id} #{sequence}")
        try:
            manifest = json.loads(manifest_path.read_text("utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CheckpointCorrupt(f"cannot read checkpoint manifest: {exc}") from exc
        payload_path = job_dir / str(manifest.get("payload", self._payload_name(sequence)))
        if not payload_path.exists():
            raise CheckpointMissing(f"checkpoint payload missing for {job_id} #{sequence}")
        payload_bytes = payload_path.read_bytes()
        actual = _sha256(payload_bytes)
        expected = str(manifest.get("sha256", ""))
        if actual != expected:
            raise CheckpointCorrupt(
                f"checksum mismatch for {job_id} #{sequence}: expected {expected[:12]}, "
                f"got {actual[:12]}"
            )
        if int(manifest.get("size", len(payload_bytes))) != len(payload_bytes):
            raise CheckpointCorrupt(f"size mismatch for {job_id} #{sequence}")
        try:
            payload = json.loads(payload_bytes)
        except json.JSONDecodeError as exc:
            raise CheckpointCorrupt(f"checkpoint payload is not JSON: {exc}") from exc
        record = CheckpointRecord(
            job_id=job_id,
            sequence=sequence,
            payload_path=payload_path,
            manifest_path=manifest_path,
            sha256=expected,
            size=len(payload_bytes),
            created_at=float(manifest.get("created_at", 0.0)),
            metadata=dict(manifest.get("metadata", {})),
        )
        return CheckpointLoad(record=record, payload=payload)

    def load_latest(self, job_id: str) -> CheckpointLoad:
        errors: List[str] = []
        for sequence in reversed(self.sequences(job_id)):
            try:
                loaded = self.load(job_id, sequence)
            except CheckpointError as exc:
                errors.append(f"#{sequence}: {exc}")
                continue
            loaded.skipped = errors
            self.load_errors.extend(errors)
            return loaded
        if errors:
            raise CheckpointCorrupt(
                f"no usable checkpoint for {job_id}; rejected: " + "; ".join(errors)
            )
        raise CheckpointMissing(f"no checkpoint exists for {job_id}")

    def prune(self, job_id: str, keep: int = 2) -> None:
        sequences = self.sequences(job_id)
        for sequence in sequences[:-keep] if keep > 0 else sequences:
            job_dir = self.job_dir(job_id)
            (job_dir / self._payload_name(sequence)).unlink(missing_ok=True)
            (job_dir / self._manifest_name(sequence)).unlink(missing_ok=True)

    def clear(self) -> None:
        if self.root.exists():
            shutil.rmtree(self.root)
        self.root.mkdir(parents=True, exist_ok=True)
