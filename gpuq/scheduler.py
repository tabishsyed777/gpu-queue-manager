"""Scheduling policies.

Both policies receive exactly the same context and return a plan. The simulator
is responsible for actually allocating GPUs, checkpointing victims, and
releasing resources; schedulers never mutate the cluster directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .models import Cluster, Job, JobState, JobType, SchedulingDecision


@dataclass
class FairConfig:
    interactive_base: float = 100.0
    batch_base: float = 15.0
    aging_rate: float = 1.5
    deadline_weight: float = 80.0
    fairshare_weight: float = 15.0
    starvation_threshold: float = 45.0
    urgent_horizon: float = 60.0
    preempt_cooldown: float = 8.0
    preemption_backoff: float = 12.0
    preempt_penalty: float = 2.0
    allow_interactive_preemption_at_starvation: bool = True
    max_admissions_per_tick: int = 8


@dataclass
class FIFOConfig:
    # FIFO intentionally has no preemption and no priority knobs.
    max_admissions_per_tick: int = 8


@dataclass
class SchedulingContext:
    now: float
    cluster: Cluster
    free_gpu_ids: Tuple[str, ...]
    jobs: Dict[str, Job]
    user_gpu_seconds: Dict[str, float] = field(default_factory=dict)
    preemption_in_progress: bool = False
    reserved_job_id: Optional[str] = None
    last_preemption_time: Optional[float] = None


@dataclass
class SchedulerPlan:
    decisions: List[SchedulingDecision] = field(default_factory=list)
    blocked: Dict[str, str] = field(default_factory=dict)
    scores: Dict[str, float] = field(default_factory=dict)
    components: Dict[str, Dict[str, float]] = field(default_factory=dict)


def select_gpus(
    cluster: Cluster,
    available_ids: Sequence[str],
    count: int,
    memory_mb: int,
) -> Tuple[str, ...]:
    """Deterministic best-fit selection.

    Smallest sufficient GPUs are used first, preserving large GPUs for jobs
    that can only run on them. Whole GPUs are assigned exclusively.
    """
    by_id = cluster.by_id()
    candidates = [
        by_id[gpu_id]
        for gpu_id in available_ids
        if gpu_id in by_id and by_id[gpu_id].memory_mb >= memory_mb
    ]
    candidates.sort(key=lambda g: (g.memory_mb, g.gpu_id))
    if len(candidates) < count:
        return ()
    return tuple(g.gpu_id for g in candidates[:count])


def explain_no_fit(
    job: Job,
    cluster: Cluster,
    available_ids: Sequence[str],
) -> str:
    by_id = cluster.by_id()
    available = [by_id[g] for g in available_ids if g in by_id]
    large_enough = [g for g in available if g.memory_mb >= job.memory_mb]
    if not available:
        return f"all {cluster.gpu_count} GPUs are allocated"
    if len(available) < job.gpu_count:
        return (
            f"needs {job.gpu_count} GPUs but only {len(available)} are free "
            f"(memory would also need {job.memory_mb} MB each)"
        )
    if not large_enough:
        largest = max(g.memory_mb for g in available)
        return (
            f"needs {job.memory_mb} MB per GPU but largest free GPU has {largest} MB"
        )
    if len(large_enough) < job.gpu_count:
        return (
            f"needs {job.gpu_count} GPUs with >= {job.memory_mb} MB but only "
            f"{len(large_enough)} free GPUs qualify"
        )
    return "waiting for a deterministic GPU selection"


def cluster_can_ever_run(job: Job, cluster: Cluster) -> bool:
    qualifying = sum(1 for g in cluster.gpus if g.memory_mb >= job.memory_mb)
    return job.gpu_count <= cluster.gpu_count and qualifying >= job.gpu_count


class Scheduler:
    name = "base"

    def plan(self, context: SchedulingContext) -> SchedulerPlan:  # pragma: no cover
        raise NotImplementedError

    def config_dict(self) -> Dict[str, object]:
        return {}


class FIFOScheduler(Scheduler):
    name = "fifo"

    def __init__(self, config: Optional[FIFOConfig] = None) -> None:
        self.config = config or FIFOConfig()

    def config_dict(self) -> Dict[str, object]:
        return {"scheduler": self.name, "max_admissions_per_tick": self.config.max_admissions_per_tick}

    def plan(self, context: SchedulingContext) -> SchedulerPlan:
        plan = SchedulerPlan()
        queue = [
            job
            for job in context.jobs.values()
            if job.is_queueable and not job.user_paused and not job.cancel_requested
        ]
        queue.sort(key=lambda j: (j.spec.arrival, j.job_id))
        available = list(context.free_gpu_ids)
        admitted = 0
        for job in queue:
            if admitted >= self.config.max_admissions_per_tick:
                break
            gpus = select_gpus(context.cluster, available, job.gpu_count, job.memory_mb)
            if not gpus:
                plan.blocked[job.job_id] = explain_no_fit(job, context.cluster, available)
                # Strict FIFO: the head of the queue blocks everything behind it.
                break
            for gpu_id in gpus:
                available.remove(gpu_id)
            plan.decisions.append(
                SchedulingDecision(
                    time=context.now,
                    action="admit",
                    job_id=job.job_id,
                    reason=(
                        f"FIFO head {job.job_id} fits {len(gpus)} GPU(s) "
                        f"({job.memory_mb} MB each); no preemption in FIFO"
                    ),
                    gpu_ids=gpus,
                )
            )
            admitted += 1
        return plan


class FairScheduler(Scheduler):
    name = "fair"

    def __init__(self, config: Optional[FairConfig] = None) -> None:
        self.config = config or FairConfig()

    def config_dict(self) -> Dict[str, object]:
        return {
            "scheduler": self.name,
            "interactive_base": self.config.interactive_base,
            "batch_base": self.config.batch_base,
            "aging_rate": self.config.aging_rate,
            "deadline_weight": self.config.deadline_weight,
            "fairshare_weight": self.config.fairshare_weight,
            "starvation_threshold": self.config.starvation_threshold,
            "urgent_horizon": self.config.urgent_horizon,
            "preempt_cooldown": self.config.preempt_cooldown,
            "preemption_backoff": self.config.preemption_backoff,
            "preempt_penalty": self.config.preempt_penalty,
            "allow_interactive_preemption_at_starvation": (
                self.config.allow_interactive_preemption_at_starvation
            ),
        }

    def _score(
        self,
        job: Job,
        now: float,
        user_gpu_seconds: Dict[str, float],
        mean_usage: float,
    ) -> Tuple[float, Dict[str, float]]:
        cfg = self.config
        age = max(0.0, now - job.spec.arrival)
        base = cfg.interactive_base if job.job_type == JobType.INTERACTIVE else cfg.batch_base
        aging = cfg.aging_rate * age
        deadline_component = 0.0
        slack = None
        if job.deadline is not None:
            remaining_est = max(0.0, job.spec.estimated_duration - job.progress_seconds)
            # Approximate checkpoint + restore + startup cost.
            overhead_est = 3.0 + 0.5 * job.gpu_count
            slack = job.deadline - now - remaining_est - overhead_est
            if slack <= 0:
                deadline_component = cfg.deadline_weight + min(60.0, -slack)
            else:
                deadline_component = cfg.deadline_weight * max(
                    0.0, 1.0 - slack / cfg.urgent_horizon
                )
        usage = user_gpu_seconds.get(job.owner, 0.0)
        if mean_usage > 0:
            fairshare = cfg.fairshare_weight * max(
                -1.0, min(1.0, (mean_usage - usage) / max(1.0, mean_usage))
            )
        else:
            fairshare = 0.0
        penalty = cfg.preempt_penalty * job.preemptions
        total = base + aging + deadline_component + fairshare - penalty
        components = {
            "base": base,
            "aging": aging,
            "deadline": deadline_component,
            "fairshare": fairshare,
            "preempt_penalty": -penalty,
        }
        if slack is not None:
            components["deadline_slack"] = slack
        return total, components

    def _should_preempt(self, job: Job, now: float) -> bool:
        if job.preemptions >= job.spec.max_preemptions:
            return False
        if now < job.cooldown_until:
            return False
        waited = now - job.spec.arrival
        if job.job_type == JobType.INTERACTIVE:
            return True
        if waited >= self.config.starvation_threshold:
            return True
        if job.deadline is not None:
            remaining_est = max(0.0, job.spec.estimated_duration - job.progress_seconds)
            overhead_est = 3.0 + 0.5 * job.gpu_count
            if job.deadline - now <= remaining_est + overhead_est:
                return True
        return False

    def _choose_victim(
        self,
        candidate: Job,
        context: SchedulingContext,
    ) -> Optional[Job]:
        cfg = self.config
        now = context.now
        waited = now - candidate.spec.arrival
        running = [
            job
            for job in context.jobs.values()
            if job.state == JobState.RUNNING and job.assigned_gpus and not job.cancel_requested
        ]
        eligible: List[Job] = []
        for victim in running:
            if victim.preemptions >= victim.spec.max_preemptions:
                continue
            if victim.run_seconds_this_attempt < victim.spec.min_runtime:
                continue
            if now < victim.cooldown_until:
                continue
            if victim.job_id == candidate.job_id:
                continue
            if candidate.job_type == JobType.INTERACTIVE and victim.job_type != JobType.BATCH:
                continue
            if candidate.job_type == JobType.BATCH and victim.job_type == JobType.INTERACTIVE:
                if not (
                    cfg.allow_interactive_preemption_at_starvation
                    and waited >= cfg.starvation_threshold
                ):
                    continue
            combined = list(context.free_gpu_ids) + list(victim.assigned_gpus)
            if not select_gpus(context.cluster, combined, candidate.gpu_count, candidate.memory_mb):
                continue
            eligible.append(victim)
        if not eligible:
            return None
        # Prefer batch victims, then the lowest-priority victim. Deterministic
        # tie-breakers: youngest attempt first, then job id.
        eligible.sort(
            key=lambda v: (
                0 if v.job_type == JobType.BATCH else 1,
                v.priority_score,
                -(v.last_start_time or 0.0),
                v.job_id,
            )
        )
        return eligible[0]

    def plan(self, context: SchedulingContext) -> SchedulerPlan:
        cfg = self.config
        plan = SchedulerPlan()
        queue = [
            job
            for job in context.jobs.values()
            if job.is_queueable and not job.user_paused and not job.cancel_requested
        ]
        reserved = context.jobs.get(context.reserved_job_id) if context.reserved_job_id else None
        if reserved is not None and (not reserved.is_queueable or reserved.user_paused):
            reserved = None
        if reserved is not None:
            # A preemption was performed for this job. Do not let another
            # waiting job consume the freed GPUs before it gets a chance.
            queue = [reserved]
        usages = [context.user_gpu_seconds.get(j.owner, 0.0) for j in queue]
        mean_usage = sum(usages) / len(usages) if usages else 0.0
        scored: List[Tuple[float, Dict[str, float], Job]] = []
        for job in queue:
            score, components = self._score(job, context.now, context.user_gpu_seconds, mean_usage)
            plan.scores[job.job_id] = score
            plan.components[job.job_id] = components
            scored.append((score, components, job))
        scored.sort(key=lambda item: (-item[0], item[2].spec.arrival, item[2].job_id))

        available = list(context.free_gpu_ids)
        admitted = 0
        for score, components, job in scored:
            if admitted >= cfg.max_admissions_per_tick:
                break
            gpus = select_gpus(context.cluster, available, job.gpu_count, job.memory_mb)
            if gpus:
                for gpu_id in gpus:
                    available.remove(gpu_id)
                mode = "resume" if job.last_checkpoint_seq > 0 else "start"
                plan.decisions.append(
                    SchedulingDecision(
                        time=context.now,
                        action="admit",
                        job_id=job.job_id,
                        reason=(
                            f"{mode} {job.job_id} ({job.job_type.value}) score={score:.2f} "
                            f"[base={components['base']:.1f}, age={components['aging']:.1f}, "
                            f"deadline={components['deadline']:.1f}, "
                            f"fairshare={components['fairshare']:.1f}]; "
                            f"{len(gpus)} GPU(s) fit {job.memory_mb} MB"
                        ),
                        gpu_ids=gpus,
                        score=score,
                        components=components,
                    )
                )
                admitted += 1
                continue

            reason = explain_no_fit(job, context.cluster, available)
            plan.blocked[job.job_id] = reason
            if context.preemption_in_progress or not self._should_preempt(job, context.now):
                continue
            if (
                context.last_preemption_time is not None
                and context.now - context.last_preemption_time < cfg.preemption_backoff
            ):
                continue
            victim = self._choose_victim(job, context)
            if victim is None:
                continue
            guard = (
                job.job_type == JobType.BATCH
                and victim.job_type == JobType.INTERACTIVE
            )
            plan.decisions.append(
                SchedulingDecision(
                    time=context.now,
                    action="preempt",
                    job_id=job.job_id,
                    victim_id=victim.job_id,
                    reason=(
                        f"preempt {victim.job_id} for {job.job_id}: {reason}; "
                        f"candidate score={score:.2f} waited={context.now - job.spec.arrival:.1f}s; "
                        f"victim ran {victim.run_seconds_this_attempt:.1f}s "
                        f"(min {victim.spec.min_runtime:.1f}s)"
                        + ("; starvation guard permits interactive victim" if guard else "")
                    ),
                    score=score,
                    components=components,
                )
            )
            # Do not admit lower-priority work while a higher-priority job is
            # waiting on this preemption.
            break
        return plan


def make_scheduler(name: str) -> Scheduler:
    normalized = name.lower().strip()
    if normalized == "fifo":
        return FIFOScheduler()
    if normalized in {"fair", "fair-share", "fairshare"}:
        return FairScheduler()
    raise ValueError(f"unknown scheduler {name!r}; choose 'fair' or 'fifo'")
