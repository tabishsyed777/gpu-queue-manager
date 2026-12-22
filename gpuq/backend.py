"""Execution backends.

The simulator is the default and is always available. The real-GPU adapter is
strictly opt-in: it probes local NVIDIA hardware and refuses to enable when no
device is present. It never performs network access.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field
from typing import List, Optional, Protocol

from .models import GPU, Cluster
from .workload import Workload


class BackendUnavailable(RuntimeError):
    pass


class ExecutionBackend(Protocol):
    name: str
    simulated: bool

    def advance(self, workload: Workload, units: int) -> None: ...

    def cluster(self) -> Optional[Cluster]: ...


class SimulatedBackend:
    name = "simulated"
    simulated = True

    def advance(self, workload: Workload, units: int) -> None:
        workload.advance(units)

    def cluster(self) -> Optional[Cluster]:
        return None


@dataclass
class RealGPUAdapter:
    enabled: bool = False
    _gpus: Optional[List[GPU]] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.enabled:
            self._gpus = self._probe()
            if not self._gpus:
                raise BackendUnavailable(
                    "real-GPU adapter is enabled but no local NVIDIA GPU was detected; "
                    "it is disabled by default and the simulator remains the default backend"
                )

    @property
    def name(self) -> str:
        return "real-gpu"

    @property
    def simulated(self) -> bool:
        return False

    @property
    def available(self) -> bool:
        return bool(self.enabled and self._gpus)

    def _probe(self) -> List[GPU]:
        executable = shutil.which("nvidia-smi")
        if executable is None:
            return []
        try:
            completed = subprocess.run(
                [
                    executable,
                    "--query-gpu=index,name,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return []
        if completed.returncode != 0:
            return []
        gpus: List[GPU] = []
        for line in completed.stdout.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < 3:
                continue
            try:
                index = int(parts[0])
                memory_mb = int(float(parts[2]))
            except ValueError:
                continue
            gpus.append(GPU(f"cuda{index}", memory_mb, parts[1] or "nvidia"))
        return gpus

    def cluster(self) -> Optional[Cluster]:
        if not self.available or self._gpus is None:
            return None
        return Cluster(list(self._gpus))

    def advance(self, workload: Workload, units: int) -> None:
        if not self.enabled:
            raise BackendUnavailable("real-GPU adapter is disabled")
        # The portable workload is the reference kernel. A deployment can
        # replace this hook with an accelerator kernel; the checkpoint format
        # and deterministic output contract stay the same.
        workload.advance(units)


def make_backend(name: str, enabled: bool = False):
    normalized = name.lower().strip()
    if normalized in {"sim", "simulated", "simulator"}:
        return SimulatedBackend()
    if normalized in {"real", "real-gpu", "gpu"}:
        return RealGPUAdapter(enabled=enabled)
    raise ValueError(f"unknown backend {name!r}")
