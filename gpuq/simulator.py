"""Discrete virtual-clock cluster simulator.

The simulator owns GPU allocation, job state transitions, checkpoint timing,
and accounting. Schedulers only propose decisions.
"""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .backend import ExecutionBackend, SimulatedBackend
from .checkpoints import (
    CheckpointError,
    CheckpointFaults,
    CheckpointStore,
)
from .metrics import RunMetrics, compute_metrics
from .models import (
    GPU,
    HOLDING_GPU_STATES,
    TERMINAL_STATES,
    Cluster,
    Event,
    Job,
    JobSpec,
    JobState,
    SchedulingDecision,
    TimelineSegment,
    Trace,
)
from .scheduler import (
    FairScheduler,
    FIFOScheduler,
    Scheduler,
    SchedulingContext,
    make_scheduler,
    select_gpus,
)
from .workload import Workload, make_workload, workload_from_state


class SimulationError(RuntimeError):
    pass


class SimulationTimeout(SimulationError):
    pass


class InvariantError(SimulationError):
    pass


class JobRejectedError(ValueError):
    pass


@dataclass
class SimConfig:
    tick: float = 1.0
    startup_seconds: float = 1.0
    checkpoint_base_seconds: float = 2.0
    checkpoint_seconds_per_gpu: float = 0.25
    restore_base_seconds: float = 1.0
    restore_seconds_per_gpu: float = 0.1
    units_per_second: int = 2
    max_time: float = 100000.0
    check_invariants: bool = True
    keep_checkpoints: bool = True


@dataclass
class SimResult:
    metrics: RunMetrics
    events: List[Event]
    decisions: List[SchedulingDecision]
    timeline: List[TimelineSegment]
    jobs: Dict[str, Job]
    now: float

    def event_lines(self) -> List[str]:
        return [f"[{e.time:8.2f}] {e.kind:20s} {e.message}" for e in self.events]


def _round_time(value: float) -> float:
    return round(float(value), 9)


def _approx(a: float, b: float, eps: float = 1e-7) -> bool:
    return abs(a - b) <= eps


def validate_job_fits_cluster(job: JobSpec, cluster: Cluster) -> None:
    if job.gpu_count > cluster.gpu_count:
        raise JobRejectedError(
            f"job {job.job_id} requests {job.gpu_count} GPUs, but the cluster has "
            f"only {cluster.gpu_count}"
        )
    qualifying = [g for g in cluster.gpus if g.memory_mb >= job.memory_mb]
    if job.memory_mb > cluster.max_memory_mb:
        raise JobRejectedError(
            f"job {job.job_id} needs {job.memory_mb} MB per GPU, but the largest GPU "
            f"in the cluster has {cluster.max_memory_mb} MB"
        )
    if len(qualifying) < job.gpu_count:
        raise JobRejectedError(
            f"job {job.job_id} needs {job.gpu_count} GPUs with at least "
            f"{job.memory_mb} MB, but the cluster has only {len(qualifying)} such GPU(s)"
        )


class Simulator:
    def __init__(
        self,
        trace: Trace,
        scheduler: Scheduler | str,
        config: Optional[SimConfig] = None,
        checkpoint_root: Optional[Path | str] = None,
        checkpoint_store: Optional[CheckpointStore] = None,
        checkpoint_capacity_bytes: Optional[int] = None,
        checkpoint_faults: Optional[CheckpointFaults] = None,
        backend: Optional[ExecutionBackend] = None,
    ) -> None:
        self.trace = trace
        self.cluster = trace.cluster
        self.scheduler = make_scheduler(scheduler) if isinstance(scheduler, str) else scheduler
        self.config = config or SimConfig()
        self.backend = backend or SimulatedBackend()
        if self.config.tick <= 0:
            raise ValueError("tick must be positive")
        if self.config.units_per_second <= 0:
            raise ValueError("units_per_second must be positive")
        self.jobs: Dict[str, Job] = {spec.job_id: Job(spec=spec) for spec in trace.jobs}
        self.now = 0.0
        self.gpu_assignment: Dict[str, str] = {}
        self.open_segments: Dict[str, TimelineSegment] = {}
        self.timeline: List[TimelineSegment] = []
        self.events: List[Event] = []
        self.decisions: List[SchedulingDecision] = []
        self.workloads: Dict[str, Workload] = {}
        self.user_gpu_seconds: Dict[str, float] = {}
        self.busy_gpu_seconds = 0.0
        self.idle_gpu_seconds = 0.0
        self.idle_runnable_gpu_seconds = 0.0
        self.completed_ids: set[str] = set()
        self.reserved_job_id: Optional[str] = None
        self.reservation_until: float = 0.0
        self.last_preemption_time: Optional[float] = None
        self.ticks = 0
        self._owns_checkpoint_root = False
        if checkpoint_store is None:
            if checkpoint_root is None:
                checkpoint_root = tempfile.mkdtemp(prefix="gpuq-checkpoints-")
                self._owns_checkpoint_root = True
            checkpoint_store = CheckpointStore(
                checkpoint_root,
                capacity_bytes=checkpoint_capacity_bytes,
                faults=checkpoint_faults,
            )
        self.checkpoint_store = checkpoint_store
        for spec in trace.jobs:
            validate_job_fits_cluster(spec, self.cluster)

    # ------------------------------------------------------------------
    # Basic cluster helpers
    # ------------------------------------------------------------------
    @property
    def free_gpu_ids(self) -> Tuple[str, ...]:
        return tuple(g.gpu_id for g in self.cluster.gpus if g.gpu_id not in self.gpu_assignment)

    def _gpu(self, gpu_id: str) -> GPU:
        for gpu in self.cluster.gpus:
            if gpu.gpu_id == gpu_id:
                return gpu
        raise KeyError(gpu_id)

    def _event(
        self,
        kind: str,
        job_id: Optional[str],
        message: str,
        at_time: Optional[float] = None,
        **data: Any,
    ) -> Event:
        event = Event(
            time=_round_time(self.now if at_time is None else at_time),
            kind=kind,
            job_id=job_id,
            message=message,
            data=data,
        )
        self.events.append(event)
        return event

    def _transition_segments(self, job: Job, kind: str, at_time: float) -> None:
        for gpu_id in job.assigned_gpus:
            old = self.open_segments.pop(gpu_id, None)
            if old is not None:
                old.end = at_time
                if old.duration > 1e-9:
                    self.timeline.append(old)
            self.open_segments[gpu_id] = TimelineSegment(
                gpu_id=gpu_id, job_id=job.job_id, start=at_time, end=at_time, kind=kind
            )

    def _close_segments(self, job: Job, at_time: float) -> None:
        for gpu_id in job.assigned_gpus:
            old = self.open_segments.pop(gpu_id, None)
            if old is not None:
                old.end = at_time
                if old.duration > 1e-9:
                    self.timeline.append(old)

    def _assign_gpus(self, job: Job, gpu_ids: Sequence[str], at_time: float, kind: str) -> None:
        if job.assigned_gpus:
            raise InvariantError(f"{job.job_id} already holds GPUs")
        for gpu_id in gpu_ids:
            if gpu_id in self.gpu_assignment:
                raise InvariantError(f"GPU {gpu_id} already assigned to {self.gpu_assignment[gpu_id]}")
            gpu = self._gpu(gpu_id)
            if gpu.memory_mb < job.memory_mb:
                raise InvariantError(
                    f"{job.job_id} needs {job.memory_mb} MB but {gpu_id} has {gpu.memory_mb} MB"
                )
            self.gpu_assignment[gpu_id] = job.job_id
        job.assigned_gpus = tuple(gpu_ids)
        for gpu_id in job.assigned_gpus:
            self.open_segments[gpu_id] = TimelineSegment(
                gpu_id=gpu_id, job_id=job.job_id, start=at_time, end=at_time, kind=kind
            )

    def _release_gpus(self, job: Job, at_time: float) -> None:
        self._close_segments(job, at_time)
        for gpu_id in job.assigned_gpus:
            if self.gpu_assignment.get(gpu_id) == job.job_id:
                del self.gpu_assignment[gpu_id]
        job.assigned_gpus = ()

    def timeline_snapshot(self) -> List[TimelineSegment]:
        result = list(self.timeline)
        for segment in self.open_segments.values():
            copy = TimelineSegment(
                gpu_id=segment.gpu_id,
                job_id=segment.job_id,
                start=segment.start,
                end=self.now,
                kind=segment.kind,
            )
            if copy.duration > 1e-9:
                result.append(copy)
        result.sort(key=lambda s: (s.start, s.gpu_id, s.job_id))
        return result

    # ------------------------------------------------------------------
    # Job control API
    # ------------------------------------------------------------------
    def submit(self, spec: JobSpec) -> Job:
        if spec.job_id in self.jobs:
            raise JobRejectedError(f"job id {spec.job_id!r} already exists")
        validate_job_fits_cluster(spec, self.cluster)
        job = Job(spec=spec)
        self.jobs[spec.job_id] = job
        self._event(
            "submitted",
            spec.job_id,
            f"submitted by {spec.owner} ({spec.job_type.value}), arrival={spec.arrival:.2f}",
            **{
                "gpu_count": spec.gpu_count,
                "memory_mb": spec.memory_mb,
                "deadline": spec.deadline,
            },
        )
        if spec.arrival <= self.now:
            self._arrive(job, self.now)
        return job

    def _arrive(self, job: Job, at_time: float) -> None:
        if job.arrived:
            return
        job.arrived = True
        job.state = JobState.QUEUED
        job.next_checkpoint_progress = job.progress_seconds + job.spec.checkpoint_interval
        self._event(
            "queued",
            job.job_id,
            f"arrived: {job.gpu_count} GPU(s), {job.memory_mb} MB each, "
            f"est {job.spec.estimated_duration:.1f}s",
            at_time,
        )

    def pause(self, job_id: str) -> None:
        job = self._require_job(job_id)
        if job.is_terminal:
            raise SimulationError(f"cannot pause terminal job {job_id}")
        job.pause_requested = True
        self._event("pause_requested", job_id, f"pause requested for {job_id}")
        self._apply_controls(self.now)

    def resume(self, job_id: str) -> None:
        job = self._require_job(job_id)
        if job.is_terminal:
            raise SimulationError(f"cannot resume terminal job {job_id}")
        job.resume_requested = True
        if job.state == JobState.PAUSED:
            job.user_paused = False
        self._event("resume_requested", job_id, f"resume requested for {job_id}")
        self._apply_controls(self.now)

    def cancel(self, job_id: str) -> None:
        job = self._require_job(job_id)
        if job.is_terminal:
            raise SimulationError(f"job {job_id} is already {job.state.value}")
        job.cancel_requested = True
        self._event("cancel_requested", job_id, f"cancel requested for {job_id}")
        self._apply_controls(self.now)

    def fail(self, job_id: str, reason: str = "requested failure") -> None:
        """Terminate a job as FAILED (used by fault handling and the shell)."""
        job = self._require_job(job_id)
        if job.is_terminal:
            raise SimulationError(f"job {job_id} is already {job.state.value}")
        if job.state == JobState.CHECKPOINTING and job.phase_start is not None:
            job.checkpoint_gpu_seconds += max(0.0, self.now - job.phase_start) * job.gpu_count
        attempt = self._current_attempt(job)
        if attempt is not None:
            attempt.end = self.now
            attempt.progress_end = job.progress_seconds
            attempt.state = "failed"
            job.failed_compute_seconds += attempt.compute_seconds
        if job.assigned_gpus:
            self._release_gpus(job, self.now)
        job.state = JobState.FAILED
        job.end_time = self.now
        job.phase_end = None
        job.phase_start = None
        job.checkpoint_reason = None
        job.checkpoint_target_job = None
        job.cancel_requested = False
        job.pause_requested = False
        self.workloads.pop(job.job_id, None)
        if self.reserved_job_id == job.job_id:
            self.reserved_job_id = None
            self.reservation_until = 0.0
        self._event("failed", job_id, f"{job_id} FAILED: {reason}")

    def _require_job(self, job_id: str) -> Job:
        try:
            return self.jobs[job_id]
        except KeyError as exc:
            raise SimulationError(f"unknown job {job_id!r}") from exc

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def _finished(self) -> bool:
        return all(job.is_terminal for job in self.jobs.values())

    def _quiescent(self) -> bool:
        if not self._finished():
            for job in self.jobs.values():
                if job.is_terminal:
                    continue
                if job.user_paused and not job.is_holding_gpus:
                    continue
                return False
        return True

    def run(
        self,
        max_ticks: Optional[int] = None,
        on_tick: Optional[Callable[["Simulator"], None]] = None,
        stop_when_quiescent: bool = False,
    ) -> SimResult:
        limit = max_ticks if max_ticks is not None else int(self.config.max_time / self.config.tick)
        for _ in range(limit):
            if stop_when_quiescent and self._quiescent():
                break
            if not stop_when_quiescent and self._finished():
                break
            self.tick()
            if on_tick is not None:
                on_tick(self)
        else:
            if not self._finished() and not (stop_when_quiescent and self._quiescent()):
                raise SimulationTimeout(
                    f"simulation exceeded {limit} ticks ({self.now:.1f}s); "
                    f"unfinished jobs: "
                    + ", ".join(
                        f"{j.job_id}={j.state.value}"
                        for j in self.jobs.values()
                        if not j.is_terminal
                    )[:500]
                )
        return self.result()

    def step(self, seconds: float) -> None:
        ticks = max(0, round(seconds / self.config.tick))
        for _ in range(ticks):
            self.tick()

    def tick(self) -> None:
        if self.config.check_invariants:
            self._check_invariants()
        t0 = self.now
        dt = self.config.tick
        self._process_arrivals(t0)
        self._apply_controls(t0)
        self._complete_phases(t0)
        self._check_deadlines(t0)
        self._run_scheduler(t0)
        snapshot = dict(self.gpu_assignment)
        self._advance(dt, t0)
        self._record_interval(dt, snapshot)
        self.now = _round_time(t0 + dt)
        self.ticks += 1
        if self.config.check_invariants:
            self._check_invariants()

    # ------------------------------------------------------------------
    # Per-tick stages
    # ------------------------------------------------------------------
    def _process_arrivals(self, at_time: float) -> None:
        for job in self.jobs.values():
            if not job.arrived and job.spec.arrival <= at_time + 1e-9:
                self._arrive(job, at_time)

    def _apply_controls(self, at_time: float) -> None:
        for job in list(self.jobs.values()):
            if job.is_terminal:
                continue
            if job.cancel_requested:
                self._cancel_job(job, at_time)
                continue
            if job.pause_requested:
                if job.state in {JobState.QUEUED, JobState.PAUSED}:
                    job.pause_requested = False
                    job.state = JobState.PAUSED
                    job.user_paused = True
                    self._event("paused", job.job_id, f"{job.job_id} paused by user (queued)", at_time)
                elif job.state == JobState.RUNNING:
                    job.pause_requested = False
                    if not self._begin_checkpoint(job, "pause", at_time=at_time):
                        self._event(
                            "pause_failed",
                            job.job_id,
                            f"could not pause {job.job_id}: checkpoint failed safely; job keeps running",
                            at_time,
                        )
                # A pause request during startup/restore waits for RUNNING.
            if job.resume_requested:
                if job.state == JobState.PAUSED:
                    job.user_paused = False
                    job.resume_requested = False
                    self._event("resume_queued", job.job_id, f"{job.job_id} queued for resume", at_time)
                else:
                    job.resume_requested = False

    def _cancel_job(self, job: Job, at_time: float) -> None:
        if job.is_terminal:
            return
        partial_checkpoint = 0.0
        if job.state == JobState.CHECKPOINTING and job.phase_start is not None:
            partial_checkpoint = max(0.0, at_time - job.phase_start)
            job.checkpoint_gpu_seconds += partial_checkpoint * job.gpu_count
        if job.assigned_gpus:
            attempt = self._current_attempt(job)
            if attempt is not None and attempt.end is None:
                attempt.end = at_time
                attempt.progress_end = job.progress_seconds
                attempt.state = "cancelled"
            self._release_gpus(job, at_time)
        job.cancel_requested = False
        job.pause_requested = False
        job.phase_end = None
        job.phase_start = None
        job.checkpoint_reason = None
        job.checkpoint_target_job = None
        job.state = JobState.CANCELLED
        job.end_time = at_time
        self.workloads.pop(job.job_id, None)
        if self.reserved_job_id == job.job_id:
            self.reserved_job_id = None
            self.reservation_until = 0.0
        self._event(
            "cancelled",
            job.job_id,
            f"{job.job_id} cancelled"
            + (f" during checkpoint ({partial_checkpoint:.2f}s partial)" if partial_checkpoint else ""),
            at_time,
        )

    def _current_attempt(self, job: Job):
        if job.attempts and job.attempts[-1].end is None:
            return job.attempts[-1]
        return None

    def _complete_phases(self, at_time: float) -> None:
        for job in list(self.jobs.values()):
            if job.phase_end is None or job.phase_end > at_time + 1e-9:
                continue
            if job.state == JobState.STARTING:
                self._finish_starting(job, at_time)
            elif job.state == JobState.RESUMING:
                self._finish_resuming(job, at_time)
            elif job.state == JobState.CHECKPOINTING:
                self._finish_checkpointing(job, at_time)

    def _finish_starting(self, job: Job, at_time: float) -> None:
        job.phase_end = None
        job.phase_start = None
        if job.last_checkpoint_seq > 0:
            job.state = JobState.RESUMING
            job.phase_start = at_time
            job.phase_end = at_time + self._restore_cost(job)
            self._transition_segments(job, "restoring", at_time)
            self._event(
                "restore_started",
                job.job_id,
                f"{job.job_id} restoring checkpoint #{job.last_checkpoint_seq}",
                at_time,
            )
        else:
            job.state = JobState.RUNNING
            self._transition_segments(job, "running", at_time)
            self._event("started", job.job_id, f"{job.job_id} started running", at_time)

    def _finish_resuming(self, job: Job, at_time: float) -> None:
        wall = max(0.0, at_time - (job.phase_start or at_time))
        job.restore_gpu_seconds += wall * job.gpu_count
        attempt = self._current_attempt(job)
        if attempt is not None:
            attempt.restore_seconds += wall
        job.phase_end = None
        job.phase_start = None
        job.state = JobState.RUNNING
        job.next_checkpoint_progress = job.progress_seconds + job.spec.checkpoint_interval
        self._transition_segments(job, "running", at_time)
        self._event(
            "resumed",
            job.job_id,
            f"{job.job_id} resumed from checkpoint #{job.last_checkpoint_seq} "
            f"(restore {wall:.2f}s)",
            at_time,
        )

    def _finish_checkpointing(self, job: Job, at_time: float) -> None:
        reason = job.checkpoint_reason or "periodic"
        target = job.checkpoint_target_job
        wall = max(0.0, at_time - (job.phase_start or at_time))
        job.checkpoint_gpu_seconds += wall * job.gpu_count
        attempt = self._current_attempt(job)
        if attempt is not None:
            attempt.checkpoint_seconds += wall
        seq = job.checkpoint_seq
        try:
            loaded = self.checkpoint_store.load(job.job_id, seq)
        except CheckpointError as exc:
            self._checkpoint_verification_failed(job, reason, target, str(exc), at_time)
            return
        job.last_checkpoint_seq = seq
        job.last_checkpoint_progress = job.progress_seconds
        job.last_checkpoint_time = at_time
        job.last_checkpoint_error = ""
        self._event(
            "checkpoint_verified",
            job.job_id,
            f"{job.job_id} checkpoint #{seq} verified sha256={loaded.record.sha256[:12]} "
            f"({reason}, {wall:.2f}s)",
            at_time,
            sequence=seq,
            sha256=loaded.record.sha256,
            reason=reason,
        )
        job.phase_end = None
        job.phase_start = None
        job.checkpoint_reason = None
        job.checkpoint_target_job = None
        if reason == "preempt":
            if attempt is not None:
                attempt.state = "preempted"
                attempt.end = at_time
                attempt.progress_end = job.progress_seconds
                attempt.preempt_checkpoint_ok = True
            self._release_gpus(job, at_time)
            job.state = JobState.PAUSED
            job.preemptions += 1
            cooldown = float(
                getattr(getattr(self.scheduler, "config", None), "preempt_cooldown", 8.0)
            )
            job.cooldown_until = at_time + cooldown
            self.workloads.pop(job.job_id, None)
            self._event(
                "preempted",
                job.job_id,
                f"{job.job_id} paused after verified checkpoint #{seq}"
                + (f" to make room for {target}" if target else ""),
                at_time,
                target=target,
                preemptions=job.preemptions,
            )
        elif reason == "pause":
            if attempt is not None:
                attempt.state = "paused"
                attempt.end = at_time
                attempt.progress_end = job.progress_seconds
            self._release_gpus(job, at_time)
            job.state = JobState.PAUSED
            job.user_paused = True
            self.workloads.pop(job.job_id, None)
            self._event("paused", job.job_id, f"{job.job_id} paused by user", at_time)
        else:
            job.state = JobState.RUNNING
            job.next_checkpoint_progress = job.progress_seconds + job.spec.checkpoint_interval
            self._transition_segments(job, "running", at_time)
            self._event(
                "checkpoint_done",
                job.job_id,
                f"{job.job_id} periodic checkpoint #{seq} done; running continues",
                at_time,
            )

    def _checkpoint_verification_failed(
        self,
        job: Job,
        reason: str,
        target: Optional[str],
        error: str,
        at_time: float,
    ) -> None:
        job.checkpoint_failures += 1
        job.last_checkpoint_error = error
        job.phase_end = None
        job.phase_start = None
        job.checkpoint_reason = None
        job.checkpoint_target_job = None
        attempt = self._current_attempt(job)
        if attempt is not None and reason == "preempt":
            attempt.preempt_checkpoint_ok = False
        job.state = JobState.RUNNING
        job.next_checkpoint_progress = job.progress_seconds + job.spec.checkpoint_interval
        self._transition_segments(job, "running", at_time)
        self._event(
            "checkpoint_failed",
            job.job_id,
            f"{job.job_id} checkpoint verification FAILED ({reason}); "
            f"job keeps running, no preemption/pause: {error}",
            at_time,
            reason=reason,
            target=target,
        )

    def _check_deadlines(self, at_time: float) -> None:
        for job in self.jobs.values():
            if not job.arrived or job.is_terminal or job.deadline is None:
                continue
            remaining_est = max(0.0, job.spec.estimated_duration - job.progress_seconds)
            overhead = (
                self._checkpoint_cost(job)
                + self._restore_cost(job)
                + self.config.startup_seconds
            )
            if (
                not job.deadline_infeasible
                and at_time + remaining_est + overhead > job.deadline
            ):
                job.deadline_infeasible = True
                if not job.deadline_infeasible_reported:
                    job.deadline_infeasible_reported = True
                    self._event(
                        "deadline_infeasible",
                        job.job_id,
                        f"{job.job_id} deadline {job.deadline:.1f} is already infeasible: "
                        f"remaining est {remaining_est:.1f}s + overhead {overhead:.1f}s "
                        f"from t={at_time:.1f}",
                        at_time,
                    )
            if at_time > job.deadline and not job.deadline_missed:
                job.deadline_missed = True
                self._event(
                    "deadline_missed",
                    job.job_id,
                    f"{job.job_id} missed deadline {job.deadline:.1f} (still {job.state.value})",
                    at_time,
                )

    # ------------------------------------------------------------------
    # Scheduler bridge
    # ------------------------------------------------------------------
    def _run_scheduler(self, at_time: float) -> None:
        if self.reserved_job_id is not None:
            target = self.jobs.get(self.reserved_job_id)
            if (
                at_time > self.reservation_until
                or target is None
                or target.is_terminal
                or target.user_paused
            ):
                self.reserved_job_id = None
        context = SchedulingContext(
            now=at_time,
            cluster=self.cluster,
            free_gpu_ids=self.free_gpu_ids,
            jobs=self.jobs,
            user_gpu_seconds=dict(self.user_gpu_seconds),
            preemption_in_progress=any(
                j.state == JobState.CHECKPOINTING and j.checkpoint_reason == "preempt"
                for j in self.jobs.values()
            ),
            reserved_job_id=self.reserved_job_id,
            last_preemption_time=self.last_preemption_time,
        )
        plan = self.scheduler.plan(context)
        for job_id, score in plan.scores.items():
            job = self.jobs.get(job_id)
            if job is not None:
                job.priority_score = score
                job.priority_components = plan.components.get(job_id, {})
        for job_id, reason in plan.blocked.items():
            job = self.jobs.get(job_id)
            if job is None or job.is_terminal:
                continue
            if job.last_block_reason != reason:
                job.last_block_reason = reason
                self._event("waiting", job_id, f"{job_id} waiting: {reason}", at_time)
        for decision in plan.decisions:
            self.decisions.append(decision)
            if decision.action == "admit" and decision.job_id:
                job = self.jobs.get(decision.job_id)
                if job is not None:
                    self._admit(job, list(decision.gpu_ids), at_time, decision.reason)
            elif decision.action == "preempt" and decision.victim_id and decision.job_id:
                victim = self.jobs.get(decision.victim_id)
                if victim is None:
                    continue
                self._event(
                    "preempt_requested",
                    victim.job_id,
                    f"preemption requested for {victim.job_id} by {decision.job_id}: "
                    f"{decision.reason}",
                    at_time,
                )
                if not self._begin_checkpoint(
                    victim,
                    "preempt",
                    target_job=decision.job_id,
                    at_time=at_time,
                ):
                    self._event(
                        "preempt_aborted",
                        victim.job_id,
                        f"preemption of {victim.job_id} aborted: checkpoint was not usable",
                        at_time,
                    )
                else:
                    self.reserved_job_id = decision.job_id
                    self.reservation_until = at_time + 60.0
                    self.last_preemption_time = at_time

    def _admit(
        self,
        job: Job,
        gpu_ids: Sequence[str],
        at_time: float,
        reason: str,
    ) -> bool:
        if job.is_terminal or job.is_holding_gpus or not job.is_queueable:
            self._event(
                "admit_failed",
                job.job_id,
                f"cannot admit {job.job_id}: state {job.state.value}",
                at_time,
            )
            return False
        free = set(self.free_gpu_ids)
        if any(gpu_id not in free for gpu_id in gpu_ids):
            self._event(
                "admit_failed",
                job.job_id,
                f"cannot admit {job.job_id}: planned GPU is no longer free",
                at_time,
            )
            return False
        if len(gpu_ids) != job.gpu_count:
            raise InvariantError(f"admit {job.job_id} with {len(gpu_ids)} GPUs, needs {job.gpu_count}")
        for gpu_id in gpu_ids:
            if self._gpu(gpu_id).memory_mb < job.memory_mb:
                raise InvariantError(f"admit {job.job_id}: GPU {gpu_id} has insufficient memory")

        self._prepare_workload(job, at_time)
        self._assign_gpus(job, gpu_ids, at_time, "starting")
        job.state = JobState.STARTING
        job.phase_start = at_time
        job.phase_end = at_time + self.config.startup_seconds
        job.run_seconds_this_attempt = 0.0
        job.last_start_time = at_time
        if job.start_time is None:
            job.start_time = at_time
        if job.next_checkpoint_progress <= job.progress_seconds:
            job.next_checkpoint_progress = job.progress_seconds + job.spec.checkpoint_interval
        if self.reserved_job_id == job.job_id:
            self.reserved_job_id = None
            self.reservation_until = 0.0
        attempt = self._current_attempt(job)
        if attempt is None:
            attempt = self._new_attempt(job, at_time, gpu_ids)
        job.last_block_reason = ""
        self._event(
            "admitted",
            job.job_id,
            f"{job.job_id} admitted on {','.join(gpu_ids)}: {reason}",
            at_time,
            gpu_ids=list(gpu_ids),
        )
        return True

    def _new_attempt(self, job: Job, at_time: float, gpu_ids: Sequence[str]):
        from .models import Attempt

        attempt = Attempt(
            attempt_id=len(job.attempts) + 1,
            start=at_time,
            gpu_ids=tuple(gpu_ids),
            progress_start=job.progress_seconds,
        )
        job.attempts.append(attempt)
        return attempt

    # ------------------------------------------------------------------
    # Workload preparation and checkpointing
    # ------------------------------------------------------------------
    def _total_units(self, job: Job) -> int:
        return max(1, round(job.spec.actual_duration * self.config.units_per_second))

    def _prepare_workload(self, job: Job, at_time: float) -> None:
        old_progress = job.progress_seconds
        if job.last_checkpoint_seq > 0:
            try:
                loaded = self.checkpoint_store.load_latest(job.job_id)
                payload = loaded.payload
                if payload.get("job_id") != job.job_id:
                    raise CheckpointError("checkpoint belongs to a different job")
                progress = float(payload.get("progress_seconds", 0.0))
                if progress > old_progress + 1e-9:
                    raise CheckpointError(
                        f"checkpoint progress {progress:.2f}s is ahead of job progress "
                        f"{old_progress:.2f}s"
                    )
                workload = workload_from_state(
                    job.spec.workload,
                    job.spec.workload_seed,
                    self._total_units(job),
                    dict(payload["workload"]),
                )
                job.progress_seconds = max(0.0, progress)
                job.last_checkpoint_seq = loaded.record.sequence
                job.last_checkpoint_progress = job.progress_seconds
                job.last_checkpoint_time = loaded.record.created_at
                job.checkpoint_seq = max(job.checkpoint_seq, loaded.record.sequence)
                job.workload_state = workload.state()
                self.workloads[job.job_id] = workload
                if loaded.skipped:
                    lost = max(0.0, old_progress - job.progress_seconds)
                    job.recompute_until = max(job.recompute_until, old_progress)
                    self._event(
                        "restore_fallback",
                        job.job_id,
                        f"{job.job_id} skipped corrupt checkpoint(s) and restored #{loaded.record.sequence}; "
                        f"{lost:.1f}s will be recomputed: {'; '.join(loaded.skipped)[:300]}",
                        at_time,
                    )
                elif job.progress_seconds < old_progress - 1e-7:
                    lost = old_progress - job.progress_seconds
                    job.recompute_until = max(job.recompute_until, old_progress)
                    self._event(
                        "restore_fallback",
                        job.job_id,
                        f"{job.job_id} restored older checkpoint #{loaded.record.sequence}; "
                        f"{lost:.1f}s will be recomputed",
                        at_time,
                    )
                return
            except (CheckpointError, ValueError, KeyError) as exc:
                job.restore_failures += 1
                job.last_checkpoint_error = str(exc)
                self._event(
                    "restore_failed",
                    job.job_id,
                    f"{job.job_id} has no usable checkpoint ({exc}); restarting from zero",
                    at_time,
                )
        if old_progress > 0:
            job.recompute_until = max(job.recompute_until, old_progress)
            self._event(
                "restore_failed",
                job.job_id,
                f"{job.job_id} has progress {old_progress:.1f}s but no verified checkpoint; "
                "restarting from zero",
                at_time,
            )
        job.progress_seconds = 0.0
        job.last_checkpoint_seq = 0
        job.last_checkpoint_progress = 0.0
        workload = make_workload(job.spec.workload, job.spec.workload_seed, self._total_units(job))
        job.workload_state = workload.state()
        self.workloads[job.job_id] = workload
        job.next_checkpoint_progress = job.spec.checkpoint_interval

    def _checkpoint_cost(self, job: Job) -> float:
        return (
            self.config.checkpoint_base_seconds
            + self.config.checkpoint_seconds_per_gpu * job.gpu_count
        )

    def _restore_cost(self, job: Job) -> float:
        return (
            self.config.restore_base_seconds
            + self.config.restore_seconds_per_gpu * job.gpu_count
        )

    def _begin_checkpoint(
        self,
        job: Job,
        reason: str,
        target_job: Optional[str] = None,
        at_time: Optional[float] = None,
    ) -> bool:
        at_time = self.now if at_time is None else at_time
        if job.state != JobState.RUNNING:
            return False
        workload = self.workloads.get(job.job_id)
        if workload is None:
            return False
        sequence = job.checkpoint_seq + 1
        payload = {
            "schema_version": 1,
            "job_id": job.job_id,
            "sequence": sequence,
            "progress_seconds": job.progress_seconds,
            "attempt_id": job.attempts[-1].attempt_id if job.attempts else 0,
            "owner": job.owner,
            "workload": workload.state(),
        }
        metadata = {
            "reason": reason,
            "time": at_time,
            "gpu_ids": list(job.assigned_gpus),
            "target_job": target_job,
        }
        try:
            record = self.checkpoint_store.save(
                job.job_id, sequence, payload, metadata=metadata, verify=True
            )
        except CheckpointError as exc:
            job.checkpoint_failures += 1
            job.last_checkpoint_error = str(exc)
            self._event(
                "checkpoint_failed",
                job.job_id,
                f"{job.job_id} checkpoint #{sequence} failed safely ({reason}): {exc}",
                at_time,
                reason=reason,
                target=target_job,
            )
            if reason == "periodic":
                job.next_checkpoint_progress = job.progress_seconds + job.spec.checkpoint_interval
            return False
        job.checkpoint_seq = sequence
        job.workload_state = workload.state()
        job.state = JobState.CHECKPOINTING
        job.phase_start = at_time
        job.phase_end = at_time + self._checkpoint_cost(job)
        job.checkpoint_reason = reason
        job.checkpoint_target_job = target_job
        self._transition_segments(job, "checkpoint", at_time)
        self._event(
            "checkpoint_started",
            job.job_id,
            f"{job.job_id} checkpoint #{sequence} written atomically "
            f"(sha256={record.sha256[:12]}), verifying before {reason}",
            at_time,
            reason=reason,
            target=target_job,
            sequence=sequence,
        )
        return True

    # ------------------------------------------------------------------
    # Running work
    # ------------------------------------------------------------------
    def _advance(self, dt: float, t0: float) -> None:
        t1 = _round_time(t0 + dt)
        for job in list(self.jobs.values()):
            if not job.arrived or job.is_terminal:
                continue
            if job.state == JobState.RUNNING:
                self._advance_running(job, dt, t1)

    def _advance_running(self, job: Job, dt: float, t1: float) -> None:
        workload = self.workloads.get(job.job_id)
        if workload is None:
            raise InvariantError(f"running job {job.job_id} has no workload")
        old_progress = job.progress_seconds
        target_units = min(
            workload.total_units,
            workload.units_done + max(0, round(dt * self.config.units_per_second)),
        )
        if target_units > workload.units_done:
            self.backend.advance(workload, target_units - workload.units_done)
        new_progress = workload.units_done / self.config.units_per_second
        if new_progress > old_progress and old_progress < job.recompute_until - 1e-9:
            overlap = max(0.0, min(new_progress, job.recompute_until) - old_progress)
            job.recomputed_seconds += overlap
        job.progress_seconds = max(old_progress, new_progress)
        job.run_seconds_this_attempt += dt
        attempt = self._current_attempt(job)
        if attempt is not None:
            attempt.compute_seconds += dt
        if workload.done:
            job.progress_seconds = max(job.progress_seconds, workload.total_units / self.config.units_per_second)
            self._finish_success(job, t1)
            return
        if job.progress_seconds + 1e-9 >= job.next_checkpoint_progress > 0:
            self._begin_checkpoint(job, "periodic", at_time=t1)

    def _finish_success(self, job: Job, at_time: float) -> None:
        workload = self.workloads.get(job.job_id)
        if workload is None:
            raise InvariantError(f"success for {job.job_id} without workload")
        output = workload.output()
        job.output = output
        job.workload_state = workload.state()
        attempt = self._current_attempt(job)
        if attempt is not None:
            attempt.state = "succeeded"
            attempt.end = at_time
            attempt.progress_end = job.progress_seconds
        if job.job_id in self.completed_ids:
            raise InvariantError(f"job {job.job_id} completed twice")
        self.completed_ids.add(job.job_id)
        self._release_gpus(job, at_time)
        job.state = JobState.SUCCEEDED
        job.end_time = at_time
        job.phase_end = None
        job.phase_start = None
        job.checkpoint_reason = None
        job.checkpoint_target_job = None
        if self.reserved_job_id == job.job_id:
            self.reserved_job_id = None
            self.reservation_until = 0.0
        late = job.deadline is not None and at_time > job.deadline
        if late:
            job.deadline_missed = True
        self._event(
            "completed",
            job.job_id,
            f"{job.job_id} SUCCEEDED at t={at_time:.2f} output={output}"
            + (f" (MISSED deadline {job.deadline:.1f})" if late else ""),
            at_time,
            output=output,
            deadline_missed=late,
        )
        self.workloads.pop(job.job_id, None)

    # ------------------------------------------------------------------
    # Accounting and invariants
    # ------------------------------------------------------------------
    def _record_interval(self, dt: float, assignment_snapshot: Dict[str, str]) -> None:
        assigned = len(assignment_snapshot)
        self.busy_gpu_seconds += assigned * dt
        idle = self.cluster.gpu_count - assigned
        self.idle_gpu_seconds += idle * dt
        for _gpu_id, job_id in assignment_snapshot.items():
            job = self.jobs.get(job_id)
            if job is not None:
                self.user_gpu_seconds[job.owner] = (
                    self.user_gpu_seconds.get(job.owner, 0.0) + dt
                )
        if idle > 0:
            free_ids = [g.gpu_id for g in self.cluster.gpus if g.gpu_id not in assignment_snapshot]
            runnable_fits = False
            for job in self.jobs.values():
                if not job.is_queueable or job.user_paused or job.cancel_requested:
                    continue
                if select_gpus(self.cluster, free_ids, job.gpu_count, job.memory_mb):
                    runnable_fits = True
                    break
            if runnable_fits:
                self.idle_runnable_gpu_seconds += idle * dt

    def _check_invariants(self) -> None:
        # GPU assignment is a bijection between assigned GPU ids and the GPUs
        # listed on running jobs.
        seen: Dict[str, str] = {}
        for gpu_id, job_id in self.gpu_assignment.items():
            if gpu_id in seen:
                raise InvariantError(f"GPU {gpu_id} double-assigned")
            seen[gpu_id] = job_id
            job = self.jobs.get(job_id)
            if job is None:
                raise InvariantError(f"GPU {gpu_id} assigned to unknown job {job_id}")
            if gpu_id not in job.assigned_gpus:
                raise InvariantError(f"GPU {gpu_id} assignment disagrees with {job_id}")
            if job.state not in HOLDING_GPU_STATES:
                raise InvariantError(f"{job_id} holds GPU while in state {job.state.value}")
            gpu = self._gpu(gpu_id)
            if job.memory_mb > gpu.memory_mb:
                raise InvariantError(f"memory oversubscribed on {gpu_id}")
        for job in self.jobs.values():
            if job.assigned_gpus:
                if len(job.assigned_gpus) != job.gpu_count:
                    raise InvariantError(
                        f"{job.job_id} holds {len(job.assigned_gpus)} GPUs, needs {job.gpu_count}"
                    )
                for gpu_id in job.assigned_gpus:
                    if self.gpu_assignment.get(gpu_id) != job.job_id:
                        raise InvariantError(f"{job.job_id} lists unassigned GPU {gpu_id}")
            elif job.state in HOLDING_GPU_STATES:
                raise InvariantError(f"{job.job_id} in {job.state.value} without GPUs")
            if job.state in TERMINAL_STATES and job.assigned_gpus:
                raise InvariantError(f"terminal job {job.job_id} still holds GPUs")
            if job.progress_seconds < -1e-9:
                raise InvariantError(f"{job.job_id} has negative progress")
            if job.state == JobState.SUCCEEDED:
                if job.output is None:
                    raise InvariantError(f"{job.job_id} succeeded without output")
                if job.job_id not in self.completed_ids:
                    raise InvariantError(f"{job.job_id} succeeded but is not recorded complete")
            if job.state == JobState.FAILED and job.end_time is None:
                raise InvariantError(f"{job.job_id} failed without end time")

    # ------------------------------------------------------------------
    # Results and state
    # ------------------------------------------------------------------
    def result(self) -> SimResult:
        return SimResult(
            metrics=compute_metrics(self),
            events=list(self.events),
            decisions=list(self.decisions),
            timeline=self.timeline_snapshot(),
            jobs={k: v for k, v in self.jobs.items()},
            now=self.now,
        )

    def schedule_signature(self) -> List[Tuple[Any, ...]]:
        rows: List[Tuple[Any, ...]] = []
        for job in sorted(self.jobs.values(), key=lambda j: j.spec.job_id):
            rows.append(
                (
                    job.job_id,
                    job.start_time,
                    job.end_time,
                    job.state.value,
                    job.preemptions,
                    tuple((a.attempt_id, a.start, a.end, a.state) for a in job.attempts),
                )
            )
        return rows

    def close(self) -> None:
        if self._owns_checkpoint_root and not self.config.keep_checkpoints:
            shutil.rmtree(self.checkpoint_store.root, ignore_errors=True)

    # ------------------------------------------------------------------
    # Restart recovery
    # ------------------------------------------------------------------
    def export_state(self, event_limit: int = 200) -> Dict[str, Any]:
        """Serialize enough state to restart safely.

        Jobs that are holding GPUs are represented by their last verified
        checkpoint, not by their live progress. On import they are requeued,
        which guarantees no GPU is double-assigned after a restart.
        """
        return {
            "schema_version": 1,
            "now": self.now,
            "ticks": self.ticks,
            "trace": self.trace.to_dict(),
            "scheduler": self.scheduler.config_dict(),
            "sim_config": asdict(self.config),
            "jobs": [job.to_dict() for job in self.jobs.values()],
            "user_gpu_seconds": dict(self.user_gpu_seconds),
            "busy_gpu_seconds": self.busy_gpu_seconds,
            "idle_gpu_seconds": self.idle_gpu_seconds,
            "idle_runnable_gpu_seconds": self.idle_runnable_gpu_seconds,
            "reserved_job_id": self.reserved_job_id,
            "reservation_until": self.reservation_until,
            "last_preemption_time": self.last_preemption_time,
            "events": [e.to_dict() for e in self.events[-event_limit:]],
            "checkpoint_root": str(self.checkpoint_store.root),
        }

    def save_state(self, path: Path | str) -> None:
        from .recovery import StateStore

        StateStore(path).save(self.export_state())

    @classmethod
    def from_state(
        cls,
        state: Dict[str, Any],
        checkpoint_store: Optional[CheckpointStore] = None,
        config: Optional[SimConfig] = None,
        scheduler: Optional[Scheduler] = None,
    ) -> "Simulator":
        if int(state.get("schema_version", 0)) != 1:
            raise SimulationError(f"unsupported state schema: {state.get('schema_version')}")
        trace = Trace.from_dict(state["trace"])
        if config is None and state.get("sim_config"):
            config = SimConfig(**state["sim_config"])
        if scheduler is None:
            scheduler = _scheduler_from_state(state.get("scheduler", {"scheduler": "fair"}))
        sim = cls(
            trace,
            scheduler,
            config=config,
            checkpoint_store=checkpoint_store,
        )
        sim.now = float(state.get("now", 0.0))
        sim.ticks = int(state.get("ticks", 0))
        sim.user_gpu_seconds = {
            str(k): float(v) for k, v in state.get("user_gpu_seconds", {}).items()
        }
        sim.busy_gpu_seconds = float(state.get("busy_gpu_seconds", 0.0))
        sim.idle_gpu_seconds = float(state.get("idle_gpu_seconds", 0.0))
        sim.idle_runnable_gpu_seconds = float(state.get("idle_runnable_gpu_seconds", 0.0))
        sim.reserved_job_id = state.get("reserved_job_id")
        sim.reservation_until = float(state.get("reservation_until", 0.0))
        last_preempt = state.get("last_preemption_time")
        sim.last_preemption_time = None if last_preempt is None else float(last_preempt)
        sim.gpu_assignment.clear()
        sim.open_segments.clear()
        sim.timeline.clear()
        sim.workloads.clear()
        sim.decisions.clear()
        sim.events = [Event.from_dict(e) for e in state.get("events", [])]
        sim.jobs = {}
        sim.completed_ids = set()
        for job_data in state.get("jobs", []):
            job = Job.from_dict(job_data)
            if job.job_id in sim.jobs:
                raise SimulationError(f"duplicate job {job.job_id} in saved state")
            sim.jobs[job.job_id] = job
        for spec in trace.jobs:
            if spec.job_id not in sim.jobs:
                sim.jobs[spec.job_id] = Job(spec=spec)
        for job in sim.jobs.values():
            if job.state == JobState.SUCCEEDED:
                sim.completed_ids.add(job.job_id)
            if job.state in HOLDING_GPU_STATES or job.assigned_gpus:
                sim._recover_interrupted_job(job)
        sim._event(
            "scheduler_restart",
            None,
            f"scheduler restart recovered at t={sim.now:.1f}; "
            f"{len(sim.jobs)} job(s), running work requeued from verified checkpoints",
        )
        if sim.config.check_invariants:
            sim._check_invariants()
        return sim

    @classmethod
    def load_state(
        cls,
        path: Path | str,
        checkpoint_store: Optional[CheckpointStore] = None,
        config: Optional[SimConfig] = None,
        scheduler: Optional[Scheduler] = None,
    ) -> "Simulator":
        from .recovery import StateStore

        return cls.from_state(
            StateStore(path).load(),
            checkpoint_store=checkpoint_store,
            config=config,
            scheduler=scheduler,
        )

    def _recover_interrupted_job(self, job: Job) -> None:
        old_progress = job.progress_seconds
        pause_intent = job.checkpoint_reason == "pause" or job.pause_requested
        if job.state == JobState.CHECKPOINTING and job.phase_start is not None:
            partial = max(0.0, self.now - job.phase_start)
            job.checkpoint_gpu_seconds += partial * job.gpu_count
            if job.attempts and job.attempts[-1].end is None:
                job.attempts[-1].checkpoint_seconds += partial
        attempt = self._current_attempt(job)
        if attempt is not None:
            attempt.state = "interrupted"
            attempt.end = self.now
            attempt.progress_end = old_progress
        restored = False
        if job.last_checkpoint_seq > 0 or self.checkpoint_store.sequences(job.job_id):
            try:
                loaded = self.checkpoint_store.load_latest(job.job_id)
                payload = loaded.payload
                if payload.get("job_id") != job.job_id:
                    raise CheckpointError("checkpoint belongs to a different job")
                progress = float(payload.get("progress_seconds", 0.0))
                if progress > old_progress + 1e-9:
                    raise CheckpointError(
                        f"checkpoint progress {progress:.2f}s is ahead of job progress "
                        f"{old_progress:.2f}s"
                    )
                job.progress_seconds = max(0.0, progress)
                job.last_checkpoint_seq = loaded.record.sequence
                job.last_checkpoint_progress = job.progress_seconds
                job.last_checkpoint_time = loaded.record.created_at
                job.checkpoint_seq = max(job.checkpoint_seq, loaded.record.sequence)
                job.workload_state = dict(payload["workload"])
                restored = True
            except CheckpointError as exc:
                job.restore_failures += 1
                job.last_checkpoint_error = str(exc)
                self._event(
                    "restore_failed",
                    job.job_id,
                    f"restart could not use checkpoint: {exc}",
                )
        if restored:
            if old_progress > job.progress_seconds + 1e-7:
                job.recompute_until = max(job.recompute_until, old_progress)
            job.state = JobState.PAUSED
            if pause_intent:
                job.user_paused = True
        else:
            if old_progress > 0:
                job.recompute_until = max(job.recompute_until, old_progress)
            if attempt is not None and attempt.compute_seconds > 0:
                job.failed_compute_seconds += attempt.compute_seconds
            job.progress_seconds = 0.0
            job.last_checkpoint_seq = 0
            job.last_checkpoint_progress = 0.0
            if pause_intent:
                job.user_paused = True
            job.state = JobState.PAUSED if job.user_paused else JobState.QUEUED
        job.assigned_gpus = ()
        job.phase_end = None
        job.phase_start = None
        job.checkpoint_reason = None
        job.checkpoint_target_job = None
        job.run_seconds_this_attempt = 0.0


def _scheduler_from_state(data: Dict[str, Any]) -> Scheduler:
    from dataclasses import fields

    from .scheduler import FairConfig, FIFOConfig

    name = str(data.get("scheduler", "fair"))
    if name == "fifo":
        valid = {f.name for f in fields(FIFOConfig)}
        cfg = {k: v for k, v in data.items() if k in valid}
        return FIFOScheduler(FIFOConfig(**cfg))
    valid = {f.name for f in fields(FairConfig)}
    cfg = {k: v for k, v in data.items() if k in valid}
    return FairScheduler(FairConfig(**cfg))

