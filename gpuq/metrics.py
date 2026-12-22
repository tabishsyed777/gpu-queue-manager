"""Run metrics and their aggregation for scheduler comparisons."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Sequence

from .models import JobState, mean, median, p95


@dataclass
class Distribution:
    count: int = 0
    median: float = 0.0
    p95: float = 0.0
    max: float = 0.0
    mean: float = 0.0

    @classmethod
    def from_values(cls, values: Sequence[float]) -> "Distribution":
        if not values:
            return cls()
        return cls(
            count=len(values),
            median=median(values),
            p95=p95(values),
            max=max(values),
            mean=mean(values),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RunMetrics:
    trace: str
    family: str
    scheduler: str
    seed: int
    jobs_total: int = 0
    completed: int = 0
    failed: int = 0
    cancelled: int = 0
    deadline_jobs: int = 0
    deadline_misses: int = 0
    deadline_infeasible: int = 0
    wait: Distribution = field(default_factory=Distribution)
    wait_by_type: Dict[str, Distribution] = field(default_factory=dict)
    wait_by_user: Dict[str, Distribution] = field(default_factory=dict)
    wait_values: List[float] = field(default_factory=list, repr=False)
    wait_values_by_type: Dict[str, List[float]] = field(default_factory=dict, repr=False)
    wait_values_by_user: Dict[str, List[float]] = field(default_factory=dict, repr=False)
    utilization: float = 0.0
    useful_utilization: float = 0.0
    busy_gpu_seconds: float = 0.0
    capacity_gpu_seconds: float = 0.0
    idle_gpu_seconds: float = 0.0
    idle_runnable_gpu_seconds: float = 0.0
    wasted_gpu_seconds: float = 0.0
    recomputed_gpu_seconds: float = 0.0
    checkpoint_gpu_seconds: float = 0.0
    restore_gpu_seconds: float = 0.0
    failed_attempt_gpu_seconds: float = 0.0
    makespan: float = 0.0
    preemptions: int = 0
    checkpoints: int = 0
    restores: int = 0

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data.pop("wait_values", None)
        data.pop("wait_values_by_type", None)
        data.pop("wait_values_by_user", None)
        return data

    @property
    def wasted_gpu_hours(self) -> float:
        return self.wasted_gpu_seconds / 3600.0

    @property
    def idle_runnable_gpu_hours(self) -> float:
        return self.idle_runnable_gpu_seconds / 3600.0

    def summary_row(self) -> Dict[str, Any]:
        return {
            "scheduler": self.scheduler,
            "completed": f"{self.completed}/{self.jobs_total}",
            "deadline_misses": self.deadline_misses,
            "utilization": round(self.utilization, 4),
            "wait_median": round(self.wait.median, 2),
            "wait_p95": round(self.wait.p95, 2),
            "wait_max": round(self.wait.max, 2),
            "wasted_gpu_hours": round(self.wasted_gpu_hours, 6),
            "idle_runnable_gpu_hours": round(self.idle_runnable_gpu_hours, 6),
        }


def compute_metrics(sim: Any) -> RunMetrics:
    jobs = list(sim.jobs.values())
    started = [j for j in jobs if j.start_time is not None]
    wait_values = [max(0.0, (j.start_time or 0.0) - j.spec.arrival) for j in started]
    by_type: Dict[str, List[float]] = {}
    by_user: Dict[str, List[float]] = {}
    for job in started:
        wait = max(0.0, (job.start_time or 0.0) - job.spec.arrival)
        by_type.setdefault(job.job_type.value, []).append(wait)
        by_user.setdefault(job.owner, []).append(wait)

    completed = sum(1 for j in jobs if j.state == JobState.SUCCEEDED)
    failed = sum(1 for j in jobs if j.state == JobState.FAILED)
    cancelled = sum(1 for j in jobs if j.state == JobState.CANCELLED)
    deadline_jobs = [j for j in jobs if j.deadline is not None]
    deadline_misses = 0
    for job in deadline_jobs:
        late = job.deadline_missed
        if job.state == JobState.SUCCEEDED:
            late = late or (job.end_time is not None and job.end_time > (job.deadline or 0))
        else:
            late = True
        if late:
            deadline_misses += 1
    infeasible = sum(1 for j in jobs if j.deadline_infeasible)

    if jobs:
        last = max([j.end_time or sim.now for j in jobs] + [sim.now])
        makespan = max(0.0, last)
    else:
        makespan = 0.0
    capacity = sim.cluster.gpu_count * makespan
    utilization = sim.busy_gpu_seconds / capacity if capacity > 0 else 0.0
    useful = sum(
        min(j.progress_seconds, j.spec.actual_duration) * j.gpu_count
        for j in jobs
        if j.state == JobState.SUCCEEDED
    )
    useful_utilization = useful / capacity if capacity > 0 else 0.0

    recomputed = sum(j.recomputed_seconds * j.gpu_count for j in jobs)
    checkpoint = sum(j.checkpoint_gpu_seconds for j in jobs)
    restore = sum(j.restore_gpu_seconds for j in jobs)
    failed_attempt = sum(j.failed_compute_seconds * j.gpu_count for j in jobs)
    wasted = recomputed + checkpoint + restore + failed_attempt
    checkpoints = sum(1 for e in sim.events if e.kind == "checkpoint_verified")
    restores = sum(1 for e in sim.events if e.kind in {"resumed", "restore_fallback"})

    return RunMetrics(
        trace=sim.trace.name,
        family=sim.trace.family,
        scheduler=sim.scheduler.name,
        seed=sim.trace.seed,
        jobs_total=len(jobs),
        completed=completed,
        failed=failed,
        cancelled=cancelled,
        deadline_jobs=len(deadline_jobs),
        deadline_misses=deadline_misses,
        deadline_infeasible=infeasible,
        wait=Distribution.from_values(wait_values),
        wait_by_type={k: Distribution.from_values(v) for k, v in sorted(by_type.items())},
        wait_by_user={k: Distribution.from_values(v) for k, v in sorted(by_user.items())},
        wait_values=wait_values,
        wait_values_by_type={k: list(v) for k, v in sorted(by_type.items())},
        wait_values_by_user={k: list(v) for k, v in sorted(by_user.items())},
        utilization=utilization,
        useful_utilization=useful_utilization,
        busy_gpu_seconds=sim.busy_gpu_seconds,
        capacity_gpu_seconds=capacity,
        idle_gpu_seconds=sim.idle_gpu_seconds,
        idle_runnable_gpu_seconds=sim.idle_runnable_gpu_seconds,
        wasted_gpu_seconds=wasted,
        recomputed_gpu_seconds=recomputed,
        checkpoint_gpu_seconds=checkpoint,
        restore_gpu_seconds=restore,
        failed_attempt_gpu_seconds=failed_attempt,
        makespan=makespan,
        preemptions=sum(j.preemptions for j in jobs),
        checkpoints=checkpoints,
        restores=restores,
    )
