"""Command-line interface for the GPU queue manager."""

from __future__ import annotations

import argparse
import json
import math
import shlex
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .backend import BackendUnavailable, make_backend
from .benchmark import render_json, render_text, run_benchmark_from_dir
from .checkpoints import CheckpointStore
from .models import (
    GPU,
    Cluster,
    JobSpec,
    JobType,
    TimelineSegment,
    Trace,
    WorkloadKind,
)
from .scheduler import FairConfig, FairScheduler, make_scheduler
from .simulator import (
    JobRejectedError,
    SimConfig,
    SimulationError,
    Simulator,
)
from .traces import (
    DEFAULT_SEEDS,
    generate_all,
    load_trace,
)

CHARACTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


# ---------------------------------------------------------------------------
# Shared rendering helpers
# ---------------------------------------------------------------------------
def _fmt_seconds(value: float) -> str:
    if value >= 3600:
        return f"{value / 3600:.2f}h"
    if value >= 120:
        return f"{value / 60:.1f}m"
    return f"{value:.1f}s"


def _print_timeline(segments: Sequence[TimelineSegment], now: float, width: int = 76) -> None:
    if not segments or now <= 0:
        print("(no GPU timeline)")
        return
    jobs: List[str] = []
    for segment in sorted(segments, key=lambda s: (s.start, s.job_id)):
        if segment.job_id not in jobs:
            jobs.append(segment.job_id)
    symbols: Dict[str, str] = {}
    for index, job_id in enumerate(jobs):
        symbols[job_id] = CHARACTERS[index] if index < len(CHARACTERS) else "?"
    gpu_ids = sorted({s.gpu_id for s in segments})
    span = max(now, max(s.end for s in segments))
    grid: Dict[str, List[str]] = {gpu: [" "] * width for gpu in gpu_ids}
    for segment in segments:
        if segment.duration <= 0:
            continue
        char = symbols[segment.job_id]
        start_col = max(0, min(width - 1, math.floor(segment.start / span * width)))
        end_col = max(start_col + 1, min(width, math.ceil(segment.end / span * width)))
        for gpu in [segment.gpu_id]:
            for col in range(start_col, end_col):
                grid[gpu][col] = char
    name_width = max(len(g) for g in gpu_ids)
    print(f"GPU timeline (0 .. {_fmt_seconds(span)}, 1 column ~= {span / width:.1f}s)")
    for gpu in gpu_ids:
        print(f"  {gpu:<{name_width}} |{''.join(grid[gpu])}|")
    axis = [" "] * width
    axis[0] = "0"
    label = _fmt_seconds(span)
    for index, char in enumerate(label):
        pos = width - len(label) + index
        if 0 <= pos < width:
            axis[pos] = char
    print(f"  {'':<{name_width}}  {''.join(axis)}")
    legend = "  ".join(f"{symbols[j]}={j}" for j in jobs)
    if legend:
        print("  legend: " + legend)


def _print_events(events: Sequence[Any]) -> None:
    for event in events:
        print(f"[{event.time:8.2f}] {event.kind:20s} {event.message}")


def _print_summary(sim: Simulator, result: Any) -> None:
    metrics = result.metrics
    print(
        f"scheduler={metrics.scheduler} trace={metrics.trace} seed={metrics.seed} "
        f"t={sim.now:.1f}s"
    )
    print(
        f"  completed {metrics.completed}/{metrics.jobs_total}  "
        f"deadline misses {metrics.deadline_misses}/{metrics.deadline_jobs}  "
        f"infeasible {metrics.deadline_infeasible}  preemptions {metrics.preemptions}"
    )
    print(
        f"  wait median/p95/max {metrics.wait.median:.1f}/{metrics.wait.p95:.1f}/"
        f"{metrics.wait.max:.1f}s  utilization {metrics.utilization:.3f} "
        f"(useful {metrics.useful_utilization:.3f})"
    )
    print(
        f"  wasted {metrics.wasted_gpu_hours:.4f} GPU-h "
        f"(recompute {metrics.recomputed_gpu_seconds / 3600:.4f}, "
        f"checkpoint {metrics.checkpoint_gpu_seconds / 3600:.4f}, "
        f"restore {metrics.restore_gpu_seconds / 3600:.4f}, "
        f"failed attempts {metrics.failed_attempt_gpu_seconds / 3600:.4f})"
    )
    print(f"  idle while a runnable job fits: {metrics.idle_runnable_gpu_hours:.4f} GPU-h")


def _print_status(sim: Simulator) -> None:
    print(f"t={sim.now:.1f}  scheduler={sim.scheduler.name}  ticks={sim.ticks}")
    if sim.gpu_assignment:
        for gpu in sim.cluster.gpus:
            job_id = sim.gpu_assignment.get(gpu.gpu_id)
            if job_id:
                job = sim.jobs[job_id]
                print(f"  {gpu.gpu_id:<6} {gpu.memory_mb:5d}MB -> {job_id} ({job.state.value})")
            else:
                print(f"  {gpu.gpu_id:<6} {gpu.memory_mb:5d}MB -> idle")
    else:
        print("  all GPUs idle")
    pending = sorted(
        [j for j in sim.jobs.values() if not j.is_terminal],
        key=lambda j: (j.spec.arrival, j.job_id),
    )
    if pending:
        print("  jobs:")
        for job in pending:
            if job.arrived:
                timing = f"wait={max(0.0, sim.now - job.spec.arrival):6.1f}"
            else:
                timing = f"arrives_in={job.spec.arrival - sim.now:6.1f}"
            deadline = ""
            if job.deadline is not None:
                flag = " MISSED" if job.deadline_missed else (" INFEASIBLE" if job.deadline_infeasible else "")
                deadline = f" deadline={job.deadline:.1f}{flag}"
            print(
                f"    {job.job_id:<24} {job.owner:<6} {job.job_type.value:<11} "
                f"{job.state.value:<13} {timing} progress={job.progress_seconds:6.1f}/"
                f"{job.spec.actual_duration:<6.1f}{deadline}"
            )
            if job.last_block_reason:
                print(f"      reason: {job.last_block_reason}")
    else:
        print("  no pending jobs")


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
def _resolve_trace(argument: str, traces_dir: Path) -> Trace:
    path = Path(argument)
    if path.exists():
        return load_trace(path)
    candidate = traces_dir / argument / "seed-00.json"
    if candidate.exists():
        return load_trace(candidate)
    if ":" in argument:
        family, seed_text = argument.split(":", 1)
        candidate = traces_dir / family / f"seed-{int(seed_text):02d}.json"
        if candidate.exists():
            return load_trace(candidate)
    raise SystemExit(
        f"trace not found: {argument!r} (looked at {path} and under {traces_dir})"
    )


def cmd_run(args: argparse.Namespace) -> int:
    trace = _resolve_trace(args.trace, Path(args.traces_dir))
    config = SimConfig(check_invariants=not args.no_invariants)
    scheduler = make_scheduler(args.scheduler)
    backend = make_backend(args.backend, enabled=args.backend == "real-gpu")
    sim = Simulator(trace, scheduler, config=config, backend=backend)
    result = sim.run()
    if args.json:
        print(
            json.dumps(
                {
                    "metrics": result.metrics.to_dict(),
                    "timeline": [s.to_dict() for s in result.timeline],
                    "events": [e.to_dict() for e in result.events],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    _print_summary(sim, result)
    if args.events:
        print()
        _print_events(result.events)
    if args.timeline:
        print()
        _print_timeline(result.timeline, result.now)
    return 0


# ---------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------
def _parse_seeds(text: Optional[str]) -> Optional[List[int]]:
    if not text:
        return None
    seeds: List[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            seeds.extend(range(int(start), int(end) + 1))
        else:
            seeds.append(int(part))
    return sorted(set(seeds))


def cmd_compare(args: argparse.Namespace) -> int:
    traces_dir = Path(args.traces_dir)
    if not traces_dir.exists() or not any(traces_dir.glob("*/seed-*.json")):
        generate_all(traces_dir)
    families = [f.strip() for f in args.families.split(",")] if args.families else None
    report = run_benchmark_from_dir(
        traces_dir,
        seeds=_parse_seeds(args.seeds),
        families=families,
        schedulers=("fair", "fifo"),
    )
    text = render_json(report) if args.format == "json" else render_text(report)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    if not args.quiet:
        print(text)
    return 0


# ---------------------------------------------------------------------------
# demo
# ---------------------------------------------------------------------------
def _demo_trace() -> Trace:
    cluster = Cluster([GPU("gpu0", 24 * 1024), GPU("gpu1", 24 * 1024)])
    jobs = [
        JobSpec(
            "batch-train",
            "ada",
            JobType.BATCH,
            0.0,
            60.0,
            60.0,
            2,
            8192,
            checkpoint_interval=40.0,
            min_runtime=5.0,
            max_preemptions=2,
            workload=WorkloadKind.TRAINING,
            workload_seed=7,
        ),
        JobSpec(
            "interactive-1",
            "grace",
            JobType.INTERACTIVE,
            12.0,
            6.0,
            6.0,
            1,
            8192,
            deadline=40.0,
            checkpoint_interval=20.0,
            min_runtime=2.0,
            max_preemptions=1,
        ),
        JobSpec(
            "batch-eval",
            "linus",
            JobType.BATCH,
            5.0,
            18.0,
            18.0,
            1,
            8192,
            checkpoint_interval=40.0,
            min_runtime=5.0,
            max_preemptions=2,
        ),
    ]
    return Trace("demo", "demo", 0, cluster, jobs, "batch job is preempted, checkpointed, paused, and resumed")


def cmd_demo(args: argparse.Namespace) -> int:
    trace = _demo_trace()
    sim = Simulator(trace, FairScheduler(FairConfig()), SimConfig(check_invariants=True))
    seen = 0
    interesting = {
        "admitted",
        "preempt_requested",
        "checkpoint_started",
        "checkpoint_verified",
        "preempted",
        "paused",
        "resumed",
        "completed",
        "deadline_missed",
        "checkpoint_failed",
    }
    if args.watch:
        while not sim._finished():
            sim.tick()
            new = sim.events[seen:]
            seen = len(sim.events)
            for event in new:
                if event.kind in interesting:
                    print(f"[{event.time:7.1f}] {event.message}")
            if args.delay:
                time.sleep(args.delay)
    else:
        sim.run()
    result = sim.result()
    if not args.watch:
        _print_events([e for e in result.events if e.kind in interesting])
    print()
    _print_timeline(result.timeline, result.now)
    print()
    batch = sim.jobs["batch-train"]
    pauses = [e for e in result.events if e.job_id == "batch-train" and e.kind == "preempted"]
    resumes = [e for e in result.events if e.job_id == "batch-train" and e.kind == "resumed"]
    print(
        f"batch-train: {len(pauses)} pause(s), {len(resumes)} resume(s), "
        f"{batch.preemptions} preemption(s), final={batch.state.value}"
    )
    return 0


# ---------------------------------------------------------------------------
# shell
# ---------------------------------------------------------------------------
class _Shell:
    def __init__(self, sim: Simulator, state_path: Optional[Path], checkpoint_root: Path) -> None:
        self.sim = sim
        self.state_path = state_path
        self.checkpoint_root = checkpoint_root
        self.submitted = 0
        self.event_cursor = 0

    def save(self) -> None:
        if self.state_path is not None:
            self.sim.save_state(self.state_path)
            print(f"(saved scheduler state to {self.state_path})")

    def _new_events(self) -> List[Any]:
        events = self.sim.events[self.event_cursor :]
        self.event_cursor = len(self.sim.events)
        return events

    def command(self, line: str) -> bool:
        line = line.strip()
        if not line or line.startswith("#"):
            return True
        try:
            parts = shlex.split(line)
        except ValueError as exc:
            print(f"parse error: {exc}")
            return True
        if not parts:
            return True
        cmd = parts[0].lower()
        args = parts[1:]
        if cmd in {"quit", "exit", "q"}:
            self.save()
            return False
        if cmd in {"help", "?"}:
            print(
                "commands: status, queue, timeline, events [N], step N, run, "
                "submit key=value..., pause ID, resume ID, cancel ID, fail ID, save [PATH], quit"
            )
            return True
        if cmd == "status":
            _print_status(self.sim)
            return True
        if cmd == "queue":
            pending = sorted(
                [j for j in self.sim.jobs.values() if j.is_queueable and not j.user_paused],
                key=lambda j: (-j.priority_score, j.spec.arrival, j.job_id),
            )
            if not pending:
                print("(queue empty)")
            for job in pending:
                print(
                    f"{job.job_id:<24} {job.owner:<6} {job.job_type.value:<11} "
                    f"{job.state.value:<8} wait={self.sim.now - job.spec.arrival:7.1f} "
                    f"score={job.priority_score:7.2f} {job.last_block_reason}"
                )
            return True
        if cmd == "timeline":
            _print_timeline(self.sim.timeline_snapshot(), self.sim.now)
            return True
        if cmd == "events":
            limit = int(args[0]) if args else 20
            for event in self.sim.events[-limit:]:
                print(f"[{event.time:7.1f}] {event.kind:20s} {event.message}")
            return True
        if cmd == "step":
            seconds = float(args[0]) if args else self.sim.config.tick
            self.sim.step(seconds)
            for event in self._new_events():
                print(f"[{event.time:7.1f}] {event.kind:20s} {event.message}")
            self.save()
            return True
        if cmd == "run":
            result = self.sim.run(stop_when_quiescent=True)
            for event in self._new_events():
                print(f"[{event.time:7.1f}] {event.kind:20s} {event.message}")
            _print_summary(self.sim, result)
            self.save()
            return True
        if cmd == "submit":
            self._submit(args)
            self.save()
            return True
        if cmd in {"pause", "resume", "cancel"}:
            if not args:
                print(f"usage: {cmd} JOB_ID")
                return True
            job_id = args[0]
            try:
                getattr(self.sim, cmd)(job_id)
            except SimulationError as exc:
                print(f"error: {exc}")
                return True
            for event in self._new_events():
                print(f"[{event.time:7.1f}] {event.kind:20s} {event.message}")
            self.save()
            return True
        if cmd == "fail":
            if not args:
                print("usage: fail JOB_ID [reason]")
                return True
            try:
                self.sim.fail(args[0], " ".join(args[1:]) or "requested failure")
            except SimulationError as exc:
                print(f"error: {exc}")
                return True
            for event in self._new_events():
                print(f"[{event.time:7.1f}] {event.kind:20s} {event.message}")
            self.save()
            return True
        if cmd == "save":
            path = Path(args[0]) if args else self.state_path
            if path is None:
                print("usage: save PATH")
            else:
                self.sim.save_state(path)
                print(f"saved state to {path}")
            return True
        print(f"unknown command {cmd!r}; type 'help'")
        return True

    def _submit(self, args: Sequence[str]) -> None:
        params: Dict[str, str] = {}
        for token in args:
            if "=" not in token:
                print(f"ignoring {token!r}; expected key=value")
                continue
            key, value = token.split("=", 1)
            params[key] = value
        owner = params.get("owner", "user")
        gpu_count = int(params.get("gpu_count", "1"))
        memory_mb = int(params.get("memory_mb", "8192"))
        duration = float(params.get("duration", "30"))
        estimated = float(params.get("estimated", duration))
        job_type = JobType(params.get("type", "batch"))
        arrival = float(params.get("arrival", self.sim.now))
        deadline = params.get("deadline")
        if deadline is None and "deadline_in" in params:
            deadline = str(arrival + duration + float(params["deadline_in"]))
        workload = WorkloadKind(params.get("workload", "counting"))
        self.submitted += 1
        job_id = params.get("name", f"user-{self.submitted:03d}")
        spec = JobSpec(
            job_id=job_id,
            owner=owner,
            job_type=job_type,
            arrival=arrival,
            estimated_duration=estimated,
            actual_duration=duration,
            gpu_count=gpu_count,
            memory_mb=memory_mb,
            deadline=None if deadline is None else float(deadline),
            checkpoint_interval=float(params.get("checkpoint_interval", "30")),
            min_runtime=float(params.get("min_runtime", "5")),
            max_preemptions=int(params.get("max_preemptions", "2")),
            workload=workload,
            workload_seed=int(params.get("seed", self.submitted)),
        )
        try:
            self.sim.submit(spec)
        except (JobRejectedError, ValueError) as exc:
            print(f"rejected: {exc}")
            return
        for event in self._new_events():
            print(f"[{event.time:7.1f}] {event.kind:20s} {event.message}")


def cmd_shell(args: argparse.Namespace) -> int:
    state_path = Path(args.state) if args.state else None
    if state_path is not None:
        checkpoint_root = Path(args.checkpoint_dir) / state_path.stem
    else:
        checkpoint_root = Path(tempfile.mkdtemp(prefix="gpuq-shell-checkpoints-"))
    config = SimConfig(check_invariants=not args.no_invariants)
    store = CheckpointStore(checkpoint_root)
    if state_path is not None and state_path.exists():
        sim = Simulator.load_state(state_path, checkpoint_store=store, config=config)
        print(f"(recovered scheduler state from {state_path})")
    else:
        if not args.trace:
            print("error: TRACE is required when no saved state exists", file=sys.stderr)
            return 2
        trace = _resolve_trace(args.trace, Path(args.traces_dir))
        sim = Simulator(trace, make_scheduler(args.scheduler), config=config, checkpoint_store=store)
        print(f"(new session: {trace.name}, checkpoint store {checkpoint_root})")
    shell = _Shell(sim, state_path, checkpoint_root)
    shell.event_cursor = len(sim.events)
    if args.commands:
        for line in args.commands.replace(";", "\n").splitlines():
            if not shell.command(line):
                break
        return 0
    interactive = sys.stdin.isatty()
    while True:
        try:
            line = input("gpuq> " if interactive else "")
        except EOFError:
            shell.save()
            break
        if not shell.command(line):
            break
    return 0


# ---------------------------------------------------------------------------
# traces / entrypoint
# ---------------------------------------------------------------------------
def cmd_generate_traces(args: argparse.Namespace) -> int:
    seeds = _parse_seeds(args.seeds) or list(range(args.count))
    written = generate_all(args.out, seeds, force=args.force)
    print(f"wrote/kept {len(written)} traces under {Path(args.out).resolve()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gpuq",
        description="GPU Queue Manager: heterogeneous GPU scheduling simulator",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    traces = sub.add_parser("generate-traces", help="generate the saved trace families")
    traces.add_argument("--out", default="traces")
    traces.add_argument("--seeds", default=None, help="e.g. 0-11 or 0,1,2")
    traces.add_argument("--count", type=int, default=DEFAULT_SEEDS)
    traces.add_argument("--force", action="store_true")
    traces.set_defaults(func=cmd_generate_traces)

    run = sub.add_parser("run", help="run one saved trace")
    run.add_argument("trace")
    run.add_argument("--traces-dir", default="traces")
    run.add_argument("--scheduler", choices=["fair", "fifo"], default="fair")
    run.add_argument(
        "--backend",
        choices=["simulated", "real-gpu"],
        default="simulated",
        help="execution backend; real-gpu is disabled by default and requires local NVIDIA hardware",
    )
    run.add_argument("--events", action="store_true")
    run.add_argument("--timeline", action="store_true")
    run.add_argument("--json", action="store_true")
    run.add_argument("--no-invariants", action="store_true")
    run.set_defaults(func=cmd_run)

    compare = sub.add_parser("compare", help="run fair vs FIFO on identical saved traces")
    compare.add_argument("--traces-dir", default="traces")
    compare.add_argument("--seeds", default=None, help="e.g. 0-11 or 0,3,7")
    compare.add_argument("--families", default=None, help="comma-separated family names")
    compare.add_argument("--format", choices=["text", "json"], default="text")
    compare.add_argument("--out", default=None)
    compare.add_argument("--quiet", action="store_true")
    compare.set_defaults(func=cmd_compare)

    demo = sub.add_parser("demo", help="watch a batch job checkpoint, pause, and resume")
    demo.add_argument("--watch", action="store_true")
    demo.add_argument("--delay", type=float, default=0.05)
    demo.set_defaults(func=cmd_demo)

    shell = sub.add_parser("shell", help="submit/cancel/pause/resume against a live simulation")
    shell.add_argument("trace", nargs="?")
    shell.add_argument("--traces-dir", default="traces")
    shell.add_argument("--scheduler", choices=["fair", "fifo"], default="fair")
    shell.add_argument("--state", default=None, help="persist scheduler state between commands")
    shell.add_argument("--checkpoint-dir", default="artifacts/shell-checkpoints")
    shell.add_argument("--commands", default=None, help="semicolon/newline separated commands")
    shell.add_argument("--no-invariants", action="store_true")
    shell.set_defaults(func=cmd_shell)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (SimulationError, JobRejectedError, BackendUnavailable, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
