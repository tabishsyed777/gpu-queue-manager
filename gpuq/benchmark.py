"""Run both schedulers on identical saved traces and aggregate the results."""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .metrics import Distribution, RunMetrics
from .models import Trace
from .simulator import SimConfig, Simulator
from .traces import load_all, load_family


@dataclass
class AggregateMetrics:
    scheduler: str
    runs: int = 0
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
    utilization: float = 0.0
    useful_utilization: float = 0.0
    wasted_gpu_seconds: float = 0.0
    recomputed_gpu_seconds: float = 0.0
    checkpoint_gpu_seconds: float = 0.0
    restore_gpu_seconds: float = 0.0
    failed_attempt_gpu_seconds: float = 0.0
    idle_runnable_gpu_seconds: float = 0.0
    preemptions: int = 0
    checkpoints: int = 0
    restores: int = 0

    @property
    def wasted_gpu_hours(self) -> float:
        return self.wasted_gpu_seconds / 3600.0

    @property
    def idle_runnable_gpu_hours(self) -> float:
        return self.idle_runnable_gpu_seconds / 3600.0

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["wasted_gpu_hours"] = self.wasted_gpu_hours
        data["idle_runnable_gpu_hours"] = self.idle_runnable_gpu_hours
        return data


@dataclass
class FamilyReport:
    family: str
    seeds: List[int]
    aggregates: Dict[str, AggregateMetrics]
    fifo_advantages: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "family": self.family,
            "seeds": self.seeds,
            "aggregates": {k: v.to_dict() for k, v in self.aggregates.items()},
            "fifo_advantages": self.fifo_advantages,
        }


@dataclass
class BenchmarkReport:
    families: List[FamilyReport]
    overall: Dict[str, AggregateMetrics]
    runs: int
    traces: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "traces": self.traces,
            "runs": self.runs,
            "overall": {k: v.to_dict() for k, v in self.overall.items()},
            "families": [f.to_dict() for f in self.families],
            "fifo_advantages": {
                f.family: f.fifo_advantages for f in self.families if f.fifo_advantages
            },
        }


def _aggregate(scheduler: str, runs: Sequence[RunMetrics]) -> AggregateMetrics:
    waits: List[float] = []
    by_type: Dict[str, List[float]] = {}
    by_user: Dict[str, List[float]] = {}
    capacity = busy = useful = 0.0
    for run in runs:
        waits.extend(run.wait_values)
        for key, values in run.wait_values_by_type.items():
            by_type.setdefault(key, []).extend(values)
        for key, values in run.wait_values_by_user.items():
            by_user.setdefault(key, []).extend(values)
        capacity += run.capacity_gpu_seconds
        busy += run.busy_gpu_seconds
        useful += run.useful_utilization * run.capacity_gpu_seconds
    return AggregateMetrics(
        scheduler=scheduler,
        runs=len(runs),
        jobs_total=sum(r.jobs_total for r in runs),
        completed=sum(r.completed for r in runs),
        failed=sum(r.failed for r in runs),
        cancelled=sum(r.cancelled for r in runs),
        deadline_jobs=sum(r.deadline_jobs for r in runs),
        deadline_misses=sum(r.deadline_misses for r in runs),
        deadline_infeasible=sum(r.deadline_infeasible for r in runs),
        wait=Distribution.from_values(waits),
        wait_by_type={k: Distribution.from_values(v) for k, v in sorted(by_type.items())},
        wait_by_user={k: Distribution.from_values(v) for k, v in sorted(by_user.items())},
        utilization=busy / capacity if capacity else 0.0,
        useful_utilization=useful / capacity if capacity else 0.0,
        wasted_gpu_seconds=sum(r.wasted_gpu_seconds for r in runs),
        recomputed_gpu_seconds=sum(r.recomputed_gpu_seconds for r in runs),
        checkpoint_gpu_seconds=sum(r.checkpoint_gpu_seconds for r in runs),
        restore_gpu_seconds=sum(r.restore_gpu_seconds for r in runs),
        failed_attempt_gpu_seconds=sum(r.failed_attempt_gpu_seconds for r in runs),
        idle_runnable_gpu_seconds=sum(r.idle_runnable_gpu_seconds for r in runs),
        preemptions=sum(r.preemptions for r in runs),
        checkpoints=sum(r.checkpoints for r in runs),
        restores=sum(r.restores for r in runs),
    )


def _fifo_advantages(fair: AggregateMetrics, fifo: AggregateMetrics) -> List[str]:
    checks: List[Tuple[str, bool]] = [
        ("median wait", fifo.wait.median <= fair.wait.median + 1e-9),
        ("p95 wait", fifo.wait.p95 <= fair.wait.p95 + 1e-9),
        ("max wait", fifo.wait.max <= fair.wait.max + 1e-9),
        ("deadline misses", fifo.deadline_misses <= fair.deadline_misses),
        ("completed", fifo.completed >= fair.completed),
        ("utilization", fifo.utilization >= fair.utilization - 1e-9),
        ("wasted GPU hours", fifo.wasted_gpu_seconds <= fair.wasted_gpu_seconds + 1e-9),
        ("idle-while-runnable", fifo.idle_runnable_gpu_seconds <= fair.idle_runnable_gpu_seconds + 1e-9),
        ("preemptions", fifo.preemptions <= fair.preemptions),
    ]
    return [name for name, ok in checks if ok]


def run_single(
    trace: Trace,
    scheduler: str,
    config: Optional[SimConfig] = None,
    checkpoint_root: Optional[Path | str] = None,
) -> RunMetrics:
    if checkpoint_root is None:
        with tempfile.TemporaryDirectory(prefix="gpuq-bench-") as directory:
            sim = Simulator(trace, scheduler, config=config, checkpoint_root=directory)
            return sim.run().metrics
    sim = Simulator(trace, scheduler, config=config, checkpoint_root=checkpoint_root)
    return sim.run().metrics


def run_benchmark(
    traces: Iterable[Trace],
    schedulers: Sequence[str] = ("fair", "fifo"),
    config: Optional[SimConfig] = None,
    progress: Optional[Any] = None,
) -> BenchmarkReport:
    traces = list(traces)
    families: Dict[str, List[Trace]] = {}
    all_runs: Dict[str, List[RunMetrics]] = {name: [] for name in schedulers}
    for trace in traces:
        families.setdefault(trace.family, []).append(trace)
    for trace in traces:
        for name in schedulers:
            run = run_single(trace, name, config=config)
            all_runs[name].append(run)
            if progress is not None:
                progress(trace, run)
    family_reports: List[FamilyReport] = []
    for family in sorted(families):
        family_traces = sorted(families[family], key=lambda t: t.seed)
        family_runs = {
            name: [
                run
                for run, trace in zip(all_runs[name], traces, strict=False)
                if trace.family == family
            ]
            for name in schedulers
        }
        aggregates = {name: _aggregate(name, runs) for name, runs in family_runs.items()}
        advantages: List[str] = []
        if "fair" in aggregates and "fifo" in aggregates:
            advantages = _fifo_advantages(aggregates["fair"], aggregates["fifo"])
        family_reports.append(
            FamilyReport(
                family=family,
                seeds=[t.seed for t in family_traces],
                aggregates=aggregates,
                fifo_advantages=advantages,
            )
        )
    overall = {name: _aggregate(name, runs) for name, runs in all_runs.items()}
    return BenchmarkReport(
        families=family_reports,
        overall=overall,
        runs=len(traces) * len(schedulers),
        traces=len(traces),
    )


def run_benchmark_from_dir(
    root: Path | str,
    seeds: Optional[Sequence[int]] = None,
    families: Optional[Sequence[str]] = None,
    schedulers: Sequence[str] = ("fair", "fifo"),
    config: Optional[SimConfig] = None,
) -> BenchmarkReport:
    root = Path(root)
    traces: List[Trace] = []
    if families:
        for family in families:
            traces.extend(load_family(root, family))
    else:
        traces = load_all(root)
    if seeds is not None:
        allowed = set(seeds)
        traces = [t for t in traces if t.seed in allowed]
    return run_benchmark(traces, schedulers=schedulers, config=config)


def _fmt_dist(dist: Distribution) -> str:
    return f"{dist.median:7.1f}/{dist.p95:7.1f}/{dist.max:7.1f}"


def _summary_line(agg: AggregateMetrics) -> str:
    return (
        f"{agg.scheduler:5s} done={agg.completed:4d}/{agg.jobs_total:<4d} "
        f"miss={agg.deadline_misses:3d} util={agg.utilization:5.3f} "
        f"wait={_fmt_dist(agg.wait)} "
        f"waste={agg.wasted_gpu_hours:7.4f}h idle-run={agg.idle_runnable_gpu_hours:7.4f}h "
        f"preempt={agg.preemptions:4d}"
    )


def render_text(report: BenchmarkReport) -> str:
    lines: List[str] = []
    lines.append("GPU Queue Manager - scheduler comparison")
    lines.append(
        f"{report.traces} saved traces, {report.runs} runs; wait columns are median/p95/max seconds"
    )
    lines.append("")
    lines.append("OVERALL (pooled)")
    for name in ("fair", "fifo"):
        if name in report.overall:
            lines.append("  " + _summary_line(report.overall[name]))
    lines.append("")
    lines.append("WASTE BREAKDOWN (pooled GPU-hours)")
    for name in ("fair", "fifo"):
        agg = report.overall.get(name)
        if agg is None:
            continue
        lines.append(
            f"  {name:5s} total={agg.wasted_gpu_hours:8.4f} "
            f"recompute={agg.recomputed_gpu_seconds / 3600:8.4f} "
            f"checkpoint={agg.checkpoint_gpu_seconds / 3600:8.4f} "
            f"restore={agg.restore_gpu_seconds / 3600:8.4f} "
            f"failed-attempts={agg.failed_attempt_gpu_seconds / 3600:8.4f} "
            f"idle-while-runnable={agg.idle_runnable_gpu_hours:8.4f}"
        )
    lines.append("")
    lines.append("WAIT BY JOB TYPE (pooled)")
    for job_type in ("batch", "interactive"):
        for name in ("fair", "fifo"):
            agg = report.overall.get(name)
            if agg and job_type in agg.wait_by_type:
                lines.append(f"  {job_type:11s} {name:5s} {_fmt_dist(agg.wait_by_type[job_type])}")
    lines.append("")
    lines.append("WAIT BY USER (pooled)")
    users = sorted(
        {
            user
            for agg in report.overall.values()
            for user in agg.wait_by_user
        }
    )
    for user in users:
        for name in ("fair", "fifo"):
            agg = report.overall.get(name)
            if agg and user in agg.wait_by_user:
                lines.append(f"  {user:11s} {name:5s} {_fmt_dist(agg.wait_by_user[user])}")
    lines.append("")
    lines.append("PER FAMILY")
    for family in report.families:
        lines.append(f"  {family.family} (seeds {min(family.seeds)}-{max(family.seeds)})")
        for name in ("fair", "fifo"):
            if name in family.aggregates:
                lines.append("    " + _summary_line(family.aggregates[name]))
        if family.fifo_advantages:
            lines.append("    FIFO as good or better on: " + ", ".join(family.fifo_advantages))
        else:
            lines.append("    FIFO as good or better on: (none of the tracked metrics)")
    lines.append("")
    fifo_families = [f.family for f in report.families if f.fifo_advantages]
    lines.append(
        "FIFO matched or beat the fair scheduler in at least one metric for: "
        + (", ".join(fifo_families) if fifo_families else "no family")
    )
    return "\n".join(lines)


def render_json(report: BenchmarkReport) -> str:
    return json.dumps(report.to_dict(), indent=2, sort_keys=True)
