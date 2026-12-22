"""Reproducible trace families used by the scheduler comparison.

Traces are plain JSON and are generated once, then both schedulers consume the
exact same files. Each family stresses a different failure mode.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from .models import GPU, Cluster, JobSpec, JobType, Trace, WorkloadKind

FAMILIES: Dict[str, str] = {
    "light": "Sparse arrivals with free capacity; both schedulers should do well.",
    "saturated": "All GPUs busy; long batch jobs compete with steady interactive work.",
    "deadline-heavy": "Many tight absolute deadlines, including intentionally infeasible ones.",
    "memory-fragmented": "Heterogeneous GPU memory; some queued jobs fit only specific GPUs.",
    "interactive-burst": "Bursts of short interactive jobs arrive while batch jobs run.",
}

DEFAULT_SEEDS = 12
OWNERS = ("alice", "bob", "carol", "dave")


def _cluster_for(family: str) -> Cluster:
    memories: Dict[str, Sequence[int]] = {
        "light": (24 * 1024, 16 * 1024, 12 * 1024, 8 * 1024),
        "saturated": (
            24 * 1024,
            24 * 1024,
            16 * 1024,
            16 * 1024,
            12 * 1024,
            8 * 1024,
        ),
        "deadline-heavy": (40 * 1024, 24 * 1024, 16 * 1024, 12 * 1024, 8 * 1024),
        "memory-fragmented": (24 * 1024, 16 * 1024, 8 * 1024, 8 * 1024, 4 * 1024),
        "interactive-burst": (16 * 1024, 16 * 1024, 12 * 1024, 8 * 1024),
    }
    return Cluster(
        [GPU(f"gpu{i}", memory, "sim") for i, memory in enumerate(memories[family])]
    )


def _choose_memory(cluster: Cluster, gpu_count: int, rng: random.Random, low_bias: bool) -> int:
    counts: Dict[int, int] = {}
    for gpu in cluster.gpus:
        counts[gpu.memory_mb] = counts.get(gpu.memory_mb, 0) + 1
    options = sorted(m for m, count in counts.items() if count >= gpu_count)
    if not options:
        options = [min(g.memory_mb for g in cluster.gpus)]
    if low_bias:
        # Prefer the lower end to create small holes that big jobs cannot use.
        index = min(len(options) - 1, int(rng.random() ** 2 * len(options)))
    else:
        index = rng.randrange(len(options))
    return options[index]


def _job_count(family: str) -> int:
    return {
        "light": 12,
        "saturated": 34,
        "deadline-heavy": 32,
        "memory-fragmented": 28,
        "interactive-burst": 46,
    }[family]


def _duration(family: str, job_type: JobType, rng: random.Random) -> int:
    if job_type == JobType.INTERACTIVE:
        base = rng.randint(5, 18) if family != "interactive-burst" else rng.randint(4, 12)
    else:
        if family == "saturated":
            base = rng.randint(45, 140)
        elif family == "deadline-heavy":
            base = rng.randint(30, 100)
        elif family == "memory-fragmented":
            base = rng.randint(35, 120)
        else:
            base = rng.randint(20, 90)
    return max(2, base)


def _gpu_count(family: str, rng: random.Random) -> int:
    roll = rng.random()
    if family == "memory-fragmented":
        if roll < 0.35:
            return 1
        if roll < 0.75:
            return 2
        return 3
    if family in {"saturated", "deadline-heavy"}:
        if roll < 0.45:
            return 1
        if roll < 0.85:
            return 2
        return 3
    if roll < 0.6:
        return 1
    if roll < 0.9:
        return 2
    return 3


def _interactive_probability(family: str) -> float:
    return {
        "light": 0.4,
        "saturated": 0.2,
        "deadline-heavy": 0.35,
        "memory-fragmented": 0.2,
        "interactive-burst": 0.65,
    }[family]


def _arrivals(family: str, count: int, rng: random.Random) -> List[float]:
    arrivals: List[float] = []
    current = 0.0
    if family == "interactive-burst":
        burst_index = 0
        while len(arrivals) < count:
            burst_start = burst_index * 18.0 + rng.uniform(0, 3)
            burst_size = rng.randint(3, 5)
            for _ in range(burst_size):
                if len(arrivals) >= count:
                    break
                arrivals.append(round(burst_start + rng.uniform(0, 2.0), 1))
            burst_index += 1
        return sorted(arrivals)
    gap = {
        "light": 14.0,
        "saturated": 5.0,
        "deadline-heavy": 5.5,
        "memory-fragmented": 7.5,
    }[family]
    for _ in range(count):
        arrivals.append(round(current, 1))
        current += max(0.3, rng.expovariate(1.0 / gap))
    return arrivals


def generate_trace(family: str, seed: int) -> Trace:
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    rng = random.Random(10_000 * seed + sum(ord(c) for c in family))
    cluster = _cluster_for(family)
    count = _job_count(family)
    arrivals = _arrivals(family, count, rng)
    interactive_p = _interactive_probability(family)
    jobs: List[JobSpec] = []
    for index, arrival in enumerate(arrivals):
        job_type = JobType.INTERACTIVE if rng.random() < interactive_p else JobType.BATCH
        gpu_count = _gpu_count(family, rng)
        memory = _choose_memory(
            cluster,
            gpu_count,
            rng,
            low_bias=family == "memory-fragmented",
        )
        actual = _duration(family, job_type, rng)
        estimate_factor = rng.uniform(0.78, 1.28)
        estimated = max(1.0, round(actual * estimate_factor, 1))
        deadline = None
        if family == "deadline-heavy":
            if rng.random() < 0.82:
                slack = rng.choice([-8.0, -3.0, 0.0, 3.0, 8.0, 15.0, 25.0, 45.0])
                deadline = round(arrival + estimated + slack, 1)
        elif family == "interactive-burst":
            if job_type == JobType.INTERACTIVE or rng.random() < 0.12:
                deadline = round(arrival + estimated + rng.uniform(2.0, 30.0), 1)
        elif rng.random() < 0.3:
            deadline = round(arrival + estimated + rng.uniform(40.0, 180.0), 1)

        workload = WorkloadKind.TRAINING if (index + seed) % 3 == 0 else WorkloadKind.COUNTING
        jobs.append(
            JobSpec(
                job_id=f"{family}-s{seed:02d}-{index:03d}",
                owner=OWNERS[(index + seed) % len(OWNERS)],
                job_type=job_type,
                arrival=arrival,
                estimated_duration=estimated,
                actual_duration=float(actual),
                gpu_count=gpu_count,
                memory_mb=memory,
                deadline=deadline,
                checkpoint_interval=30.0,
                min_runtime=5.0,
                max_preemptions=2,
                workload=workload,
                workload_seed=seed * 10_000 + index,
            )
        )
    return Trace(
        name=f"{family}/seed-{seed:02d}",
        family=family,
        seed=seed,
        cluster=cluster,
        jobs=jobs,
        description=FAMILIES[family],
        metadata={"generator": "gpuq.traces.v1", "owners": list(OWNERS)},
    )


def trace_path(root: Path | str, family: str, seed: int) -> Path:
    return Path(root) / family / f"seed-{seed:02d}.json"


def generate_all(
    root: Path | str,
    seeds: Iterable[int] = range(DEFAULT_SEEDS),
    force: bool = False,
) -> List[Path]:
    root = Path(root)
    written: List[Path] = []
    for family in FAMILIES:
        for seed in seeds:
            path = trace_path(root, family, seed)
            if path.exists() and not force:
                written.append(path)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            trace = generate_trace(family, seed)
            path.write_text(
                json.dumps(trace.to_dict(), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            written.append(path)
    return written


def load_trace(path: Path | str) -> Trace:
    return Trace.from_dict(json.loads(Path(path).read_text("utf-8")))


def load_family(root: Path | str, family: str) -> List[Trace]:
    directory = Path(root) / family
    return [load_trace(path) for path in sorted(directory.glob("seed-*.json"))]


def load_all(root: Path | str) -> List[Trace]:
    traces: List[Trace] = []
    for family in FAMILIES:
        traces.extend(load_family(root, family))
    return traces


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate saved GPU scheduling traces")
    parser.add_argument("--out", default="traces")
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    written = generate_all(args.out, range(args.seeds), force=args.force)
    print(f"wrote/kept {len(written)} traces under {Path(args.out).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
