"""Atomic persistence for scheduler restart recovery."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any, Dict


class StateError(RuntimeError):
    pass


class StateMissing(StateError):
    pass


class StateCorrupt(StateError):
    pass


class StateStore:
    """A tiny crash-safe JSON state store.

    Writes go to a temporary file in the same directory, are fsynced, and are
    atomically renamed. A crash leaves either the prior snapshot or the new one.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def save(self, state: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(state, sort_keys=True, separators=(",", ":"), default=str).encode(
            "utf-8"
        )
        temp = self.path.with_name(f".{self.path.name}.tmp-{uuid.uuid4().hex}")
        try:
            with open(temp, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp, self.path)
            try:
                fd = os.open(self.path.parent, os.O_RDONLY)
            except OSError:
                fd = None
            if fd is not None:
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        finally:
            if temp.exists():
                temp.unlink(missing_ok=True)

    def load(self) -> Dict[str, Any]:
        if not self.path.exists():
            raise StateMissing(f"state file does not exist: {self.path}")
        try:
            return json.loads(self.path.read_text("utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise StateCorrupt(f"cannot read state file {self.path}: {exc}") from exc

    def exists(self) -> bool:
        return self.path.exists()

    def delete(self) -> None:
        self.path.unlink(missing_ok=True)
