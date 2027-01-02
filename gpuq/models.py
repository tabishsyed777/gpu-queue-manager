"""Core data model for the GPU queue manager.

The simulator models a heterogeneous cluster of whole GPUs. A job is assigned
exclusive GPUs, so two jobs can never share one GPU. ``memory_mb`` on a job is
the memory the job needs *on every GPU it receives*.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


class JobType(str, Enum):
    INTERACTIVE = "interactive"
    BATCH = "batch"


class JobState(str, Enum):
    QUEUED = "QUEUED"
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    CHECKPOINTING = "CHECKPOINTING"
    PAUSED = "PAUSED"
    RESUMING = "RESUMING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


TERMINAL_STATES = frozenset({JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED})
HOLDING_GPU_STATES = frozenset(
    {
        JobState.STARTING,
        JobState.RUNNING,
        JobState.CHECKPOINTING,
        JobState.RESUMING,
    }
)
QUEUEABLE_STATES = frozenset({JobState.QUEUED, JobState.PAUSED})


class WorkloadKind(str, Enum):
    COUNTING = "counting"
    TRAINING = "training"


@dataclass(frozen=True)
class GPU:
    gpu_id: str
    memory_mb: int
    kind: str = "generic"

    def __post_init__(self) -> None:
        if self.memory_mb <= 0:
            raise ValueError(f"GPU {self.gpu_id!r} memory must be positive")

    def to_dict(self) -> Dict[str, Any]:
        return {"gpu_id": self.gpu_id, "memory_mb": self.memory_mb, "kind": self.kind}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GPU":
        return cls(
            gpu_id=str(data["gpu_id"]),
            memory_mb=int(data["memory_mb"]),
            kind=str(data.get("kind", "generic")),
        )


@dataclass
class Cluster:
    gpus: List[GPU]

    def __post_init__(self) -> None:
        if not self.gpus:
            raise ValueError("cluster needs at least one GPU")
        ids = [g.gpu_id for g in self.gpus]
        if len(ids) != len(set(ids)):
            raise ValueError("GPU ids must be unique")

    @property
    def gpu_count(self) -> int:
        return len(self.gpus)

    @property
    def max_memory_mb(self) -> int:
        return max(g.memory_mb for g in self.gpus)

    @property
    def total_memory_mb(self) -> int:
        return sum(g.memory_mb for g in self.gpus)

    def by_id(self) -> Dict[str, GPU]:
        return {g.gpu_id: g for g in self.gpus}

    def to_dict(self) -> Dict[str, Any]:
        return {"gpus": [g.to_dict() for g in self.gpus]}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Cluster":
        return cls([GPU.from_dict(g) for g in data["gpus"]])


@dataclass
class JobSpec:
    job_id: str
    owner: str
    job_type: JobType
    arrival: float
    estimated_duration: float
    actual_duration: float
    gpu_count: int
    memory_mb: int
    deadline: Optional[float] = None
    checkpoint_interval: float = 15.0
    min_runtime: float = 3.0
    max_preemptions: int = 3
    workload: WorkloadKind = WorkloadKind.COUNTING
    workload_seed: int = 0

    def __post_init__(self) -> None:
        for name in ("arrival", "estimated_duration", "actual_duration", "checkpoint_interval",
                     "min_runtime", "deadline"):
            value = getattr(self, name)
            if value is None and name == "deadline":
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"job {self.job_id}: {name} must be finite")
        for name in ("gpu_count", "memory_mb", "max_preemptions"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"job {self.job_id}: {name} must be an integer")
        if not self.job_id:
            raise ValueError("job_id must not be empty")
        if not self.owner:
            raise ValueError(f"job {self.job_id}: owner must not be empty")
        if self.arrival < 0:
            raise ValueError(f"job {self.job_id}: arrival must be >= 0")
        if self.estimated_duration <= 0 or self.actual_duration <= 0:
            raise ValueError(f"job {self.job_id}: durations must be positive")
        if self.gpu_count <= 0:
            raise ValueError(f"job {self.job_id}: gpu_count must be positive")
        if self.memory_mb <= 0:
            raise ValueError(f"job {self.job_id}: memory_mb must be positive")
        if self.checkpoint_interval <= 0:
            raise ValueError(f"job {self.job_id}: checkpoint_interval must be positive")
        if self.min_runtime < 0:
            raise ValueError(f"job {self.job_id}: min_runtime must be >= 0")
        if self.max_preemptions < 0:
            raise ValueError(f"job {self.job_id}: max_preemptions must be >= 0")
        if self.deadline is not None and self.deadline < self.arrival:
            # A deadline before arrival is legal but immediately infeasible.
            pass

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "owner": self.owner,
            "job_type": self.job_type.value,
            "arrival": self.arrival,
            "estimated_duration": self.estimated_duration,
            "actual_duration": self.actual_duration,
            "gpu_count": self.gpu_count,
            "memory_mb": self.memory_mb,
            "deadline": self.deadline,
            "checkpoint_interval": self.checkpoint_interval,
            "min_runtime": self.min_runtime,
            "max_preemptions": self.max_preemptions,
            "workload": self.workload.value,
            "workload_seed": self.workload_seed,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "JobSpec":
        return cls(
            job_id=str(data["job_id"]),
            owner=str(data["owner"]),
            job_type=JobType(data["job_type"]),
            arrival=float(data["arrival"]),
            estimated_duration=float(data["estimated_duration"]),
            actual_duration=float(data["actual_duration"]),
            gpu_count=int(data["gpu_count"]),
            memory_mb=int(data["memory_mb"]),
            deadline=None if data.get("deadline") is None else float(data["deadline"]),
            checkpoint_interval=float(data.get("checkpoint_interval", 15.0)),
            min_runtime=float(data.get("min_runtime", 3.0)),
            max_preemptions=int(data.get("max_preemptions", 3)),
            workload=WorkloadKind(data.get("workload", "counting")),
            workload_seed=int(data.get("workload_seed", 0)),
        )


@dataclass
class Attempt:
    """One contiguous GPU allocation and run attempt for a job."""

    attempt_id: int
    start: float
    gpu_ids: Tuple[str, ...]
    progress_start: float
    state: str = "running"
    end: Optional[float] = None
    progress_end: float = 0.0
    compute_seconds: float = 0.0
    checkpoint_seconds: float = 0.0
    restore_seconds: float = 0.0
    preempt_checkpoint_ok: Optional[bool] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "attempt_id": self.attempt_id,
            "start": self.start,
            "gpu_ids": list(self.gpu_ids),
            "progress_start": self.progress_start,
            "state": self.state,
            "end": self.end,
            "progress_end": self.progress_end,
            "compute_seconds": self.compute_seconds,
            "checkpoint_seconds": self.checkpoint_seconds,
            "restore_seconds": self.restore_seconds,
            "preempt_checkpoint_ok": self.preempt_checkpoint_ok,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Attempt":
        return cls(
            attempt_id=int(data["attempt_id"]),
            start=float(data["start"]),
            gpu_ids=tuple(data["gpu_ids"]),
            progress_start=float(data["progress_start"]),
            state=str(data["state"]),
            end=None if data.get("end") is None else float(data["end"]),
            progress_end=float(data.get("progress_end", 0.0)),
            compute_seconds=float(data.get("compute_seconds", 0.0)),
            checkpoint_seconds=float(data.get("checkpoint_seconds", 0.0)),
            restore_seconds=float(data.get("restore_seconds", 0.0)),
            preempt_checkpoint_ok=data.get("preempt_checkpoint_ok"),
        )


@dataclass
class Job:
    spec: JobSpec
    state: JobState = JobState.QUEUED
    arrived: bool = False
    assigned_gpus: Tuple[str, ...] = ()
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    last_start_time: Optional[float] = None
    # Total actual compute progress. It only moves forward, even when work is
    # recomputed after a bad checkpoint (the recomputation is measured separately).
    progress_seconds: float = 0.0
    run_seconds_this_attempt: float = 0.0
    checkpoint_seq: int = 0
    last_checkpoint_seq: int = 0
    last_checkpoint_progress: float = 0.0
    last_checkpoint_time: Optional[float] = None
    next_checkpoint_progress: float = 0.0
    preemptions: int = 0
    cooldown_until: float = 0.0
    attempts: List[Attempt] = field(default_factory=list)
    phase_end: Optional[float] = None
    phase_start: Optional[float] = None
    checkpoint_reason: Optional[str] = None
    checkpoint_target_job: Optional[str] = None
    pause_requested: bool = False
    resume_requested: bool = False
    cancel_requested: bool = False
    user_paused: bool = False
    last_block_reason: str = ""
    deadline_infeasible: bool = False
    deadline_infeasible_reported: bool = False
    deadline_missed: bool = False
    priority_score: float = 0.0
    priority_components: Dict[str, float] = field(default_factory=dict)
    workload_state: Optional[Dict[str, Any]] = None
    output: Optional[Dict[str, Any]] = None
    recompute_until: float = 0.0
    recomputed_seconds: float = 0.0
    failed_compute_seconds: float = 0.0
    checkpoint_gpu_seconds: float = 0.0
    restore_gpu_seconds: float = 0.0
    restore_failures: int = 0
    checkpoint_failures: int = 0
    last_checkpoint_error: str = ""

    @property
    def job_id(self) -> str:
        return self.spec.job_id

    @property
    def owner(self) -> str:
        return self.spec.owner

    @property
    def job_type(self) -> JobType:
        return self.spec.job_type

    @property
    def gpu_count(self) -> int:
        return self.spec.gpu_count

    @property
    def memory_mb(self) -> int:
        return self.spec.memory_mb

    @property
    def deadline(self) -> Optional[float]:
        return self.spec.deadline

    @property
    def is_terminal(self) -> bool:
        return self.state in TERMINAL_STATES

    @property
    def is_holding_gpus(self) -> bool:
        return self.state in HOLDING_GPU_STATES

    @property
    def is_queueable(self) -> bool:
        return self.arrived and not self.is_terminal and self.state in QUEUEABLE_STATES

    @property
    def remaining_work(self) -> float:
        return max(0.0, self.spec.actual_duration - self.progress_seconds)

    def wait_time(self) -> Optional[float]:
        if self.start_time is None:
            return None
        return max(0.0, self.start_time - self.spec.arrival)

    def to_dict(self, include_runtime: bool = True) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "spec": self.spec.to_dict(),
            "state": self.state.value,
            "arrived": self.arrived,
            "assigned_gpus": list(self.assigned_gpus),
            "start_time": self.start_time,
            "end_time": self.end_time,
            "last_start_time": self.last_start_time,
            "progress_seconds": self.progress_seconds,
            "run_seconds_this_attempt": self.run_seconds_this_attempt,
            "checkpoint_seq": self.checkpoint_seq,
            "last_checkpoint_seq": self.last_checkpoint_seq,
            "last_checkpoint_progress": self.last_checkpoint_progress,
            "last_checkpoint_time": self.last_checkpoint_time,
            "next_checkpoint_progress": self.next_checkpoint_progress,
            "preemptions": self.preemptions,
            "cooldown_until": self.cooldown_until,
            "attempts": [a.to_dict() for a in self.attempts],
            "phase_end": self.phase_end,
            "phase_start": self.phase_start,
            "checkpoint_reason": self.checkpoint_reason,
            "checkpoint_target_job": self.checkpoint_target_job,
            "pause_requested": self.pause_requested,
            "resume_requested": self.resume_requested,
            "cancel_requested": self.cancel_requested,
            "user_paused": self.user_paused,
            "last_block_reason": self.last_block_reason,
            "deadline_infeasible": self.deadline_infeasible,
            "deadline_infeasible_reported": self.deadline_infeasible_reported,
            "deadline_missed": self.deadline_missed,
            "priority_score": self.priority_score,
            "priority_components": self.priority_components,
            "workload_state": self.workload_state,
            "output": self.output,
            "recompute_until": self.recompute_until,
            "recomputed_seconds": self.recomputed_seconds,
            "failed_compute_seconds": self.failed_compute_seconds,
            "checkpoint_gpu_seconds": self.checkpoint_gpu_seconds,
            "restore_gpu_seconds": self.restore_gpu_seconds,
            "restore_failures": self.restore_failures,
            "checkpoint_failures": self.checkpoint_failures,
            "last_checkpoint_error": self.last_checkpoint_error,
        }
        if not include_runtime:
            for key in (
                "workload_state",
                "output",
                "attempts",
                "priority_components",
            ):
                data.pop(key, None)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Job":
        job = cls(
            spec=JobSpec.from_dict(data["spec"]),
            state=JobState(data["state"]),
            arrived=bool(data.get("arrived", False)),
            assigned_gpus=tuple(data.get("assigned_gpus", [])),
            start_time=data.get("start_time"),
            end_time=data.get("end_time"),
            last_start_time=data.get("last_start_time"),
            progress_seconds=float(data.get("progress_seconds", 0.0)),
            run_seconds_this_attempt=float(data.get("run_seconds_this_attempt", 0.0)),
            checkpoint_seq=int(data.get("checkpoint_seq", 0)),
            last_checkpoint_seq=int(data.get("last_checkpoint_seq", 0)),
            last_checkpoint_progress=float(data.get("last_checkpoint_progress", 0.0)),
            last_checkpoint_time=data.get("last_checkpoint_time"),
            next_checkpoint_progress=float(data.get("next_checkpoint_progress", 0.0)),
            preemptions=int(data.get("preemptions", 0)),
            cooldown_until=float(data.get("cooldown_until", 0.0)),
            attempts=[Attempt.from_dict(a) for a in data.get("attempts", [])],
            phase_end=data.get("phase_end"),
            phase_start=data.get("phase_start"),
            checkpoint_reason=data.get("checkpoint_reason"),
            checkpoint_target_job=data.get("checkpoint_target_job"),
            pause_requested=bool(data.get("pause_requested", False)),
            resume_requested=bool(data.get("resume_requested", False)),
            cancel_requested=bool(data.get("cancel_requested", False)),
            user_paused=bool(data.get("user_paused", False)),
            last_block_reason=str(data.get("last_block_reason", "")),
            deadline_infeasible=bool(data.get("deadline_infeasible", False)),
            deadline_infeasible_reported=bool(data.get("deadline_infeasible_reported", False)),
            deadline_missed=bool(data.get("deadline_missed", False)),
            priority_score=float(data.get("priority_score", 0.0)),
            priority_components=dict(data.get("priority_components", {})),
            workload_state=data.get("workload_state"),
            output=data.get("output"),
            recompute_until=float(data.get("recompute_until", 0.0)),
            recomputed_seconds=float(data.get("recomputed_seconds", 0.0)),
            failed_compute_seconds=float(data.get("failed_compute_seconds", 0.0)),
            checkpoint_gpu_seconds=float(data.get("checkpoint_gpu_seconds", 0.0)),
            restore_gpu_seconds=float(data.get("restore_gpu_seconds", 0.0)),
            restore_failures=int(data.get("restore_failures", 0)),
            checkpoint_failures=int(data.get("checkpoint_failures", 0)),
            last_checkpoint_error=str(data.get("last_checkpoint_error", "")),
        )
        return job


@dataclass
class TimelineSegment:
    gpu_id: str
    job_id: str
    start: float
    end: float
    kind: str = "run"

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gpu_id": self.gpu_id,
            "job_id": self.job_id,
            "start": self.start,
            "end": self.end,
            "kind": self.kind,
        }


@dataclass
class Event:
    time: float
    kind: str
    job_id: Optional[str]
    message: str
    data: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "time": self.time,
            "kind": self.kind,
            "job_id": self.job_id,
            "message": self.message,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Event":
        return cls(
            time=float(data["time"]),
            kind=str(data["kind"]),
            job_id=data.get("job_id"),
            message=str(data["message"]),
            data=dict(data.get("data", {})),
        )


@dataclass
class SchedulingDecision:
    time: float
    action: str
    job_id: Optional[str]
    reason: str
    gpu_ids: Tuple[str, ...] = ()
    victim_id: Optional[str] = None
    score: float = 0.0
    components: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "time": self.time,
            "action": self.action,
            "job_id": self.job_id,
            "reason": self.reason,
            "gpu_ids": list(self.gpu_ids),
            "victim_id": self.victim_id,
            "score": self.score,
            "components": self.components,
        }


@dataclass
class Trace:
    name: str
    family: str
    seed: int
    cluster: Cluster
    jobs: List[JobSpec]
    description: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        ids = [j.job_id for j in self.jobs]
        if len(ids) != len(set(ids)):
            raise ValueError(f"trace {self.name}: duplicate job ids")
        for job in self.jobs:
            if job.gpu_count > self.cluster.gpu_count:
                raise ValueError(
                    f"job {job.job_id} requests {job.gpu_count} GPUs but cluster has "
                    f"only {self.cluster.gpu_count}"
                )
            qualifying = sum(1 for g in self.cluster.gpus if g.memory_mb >= job.memory_mb)
            if job.memory_mb > self.cluster.max_memory_mb:
                raise ValueError(
                    f"job {job.job_id} needs {job.memory_mb} MB per GPU but the largest "
                    f"GPU has {self.cluster.max_memory_mb} MB"
                )
            if qualifying < job.gpu_count:
                raise ValueError(
                    f"job {job.job_id} needs {job.gpu_count} GPUs with at least "
                    f"{job.memory_mb} MB, but only {qualifying} GPU(s) qualify"
                )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": 1,
            "name": self.name,
            "family": self.family,
            "seed": self.seed,
            "description": self.description,
            "metadata": self.metadata,
            "cluster": self.cluster.to_dict(),
            "jobs": [j.to_dict() for j in self.jobs],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Trace":
        if int(data.get("schema_version", 1)) != 1:
            raise ValueError(f"unsupported trace schema: {data.get('schema_version')}")
        return cls(
            name=str(data["name"]),
            family=str(data.get("family", "custom")),
            seed=int(data.get("seed", 0)),
            cluster=Cluster.from_dict(data["cluster"]),
            jobs=[JobSpec.from_dict(j) for j in data["jobs"]],
            description=str(data.get("description", "")),
            metadata=dict(data.get("metadata", {})),
        )


def p95(values: Sequence[float]) -> float:
    """Nearest-rank 95th percentile (deterministic and easy to explain)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, int(0.95 * len(ordered) + 0.999999))
    return ordered[min(rank, len(ordered)) - 1]


def median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    n = len(ordered)
    if n % 2:
        return ordered[n // 2]
    return (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0


def mean(values: Iterable[float]) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0
