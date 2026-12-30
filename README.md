# GPU Queue Manager

<!-- LIVE_SITE_OVERVIEW:START -->
## Live Demo & Web Showcase

> **Live Site:** [https://tabishsyed777.github.io/gpu-queue-manager/](https://tabishsyed777.github.io/gpu-queue-manager/)  
> *Fair vs. FIFO scheduling on heterogeneous GPUs.*

This repository includes a self-contained, zero-build static web showcase published automatically to **GitHub Pages** from [`site/`](site/) via [`.github/workflows/pages.yml`](.github/workflows/pages.yml).

### What's Inside the Live Page
- **Interactive Experience:** Pooled Fair vs. FIFO comparison across 60 deterministic traces and 1,824 jobs (52.4s vs 253.2s median wait, 0.800 vs 0.698 utilization, candid preemption/waste tradeoffs).
- **Architecture & Capabilities:** Animated end-to-end SVG pipeline diagram, core engineering guarantees, and intended buyer/user personas.
- **Transparent Readiness & Quickstart:** Clear separation between verified local/benchmark evidence and remaining production milestones, plus copyable CLI setup commands.
- **Production Frontend Standards:** Responsive desktop/tablet/mobile layout, `prefers-reduced-motion` support, light/dark readability, OpenGraph & Twitter Card metadata, canonical URL, inline SVG favicon, `robots.txt`, and optimized portrait loading (`loading="lazy"`, `decoding="async"`).
- **Important Disclosure:** The GitHub Pages site runs entirely client-side as an interactive browser demo backed by real repository artifacts and rule models. Run the Python stack locally (see below) for full backend execution.

### Deployment & Verification
- **Source:** `site/index.html`, `site/assets/tabish-syed.jpg`, `site/robots.txt`, `site/.nojekyll`
- **CI/CD:** `.github/workflows/pages.yml` deploys automatically on pushes to `main` touching `site/**` or the workflow file (`workflow_dispatch` supported).
- **Manual Redeploy:** `gh workflow run pages.yml -R tabishsyed777/gpu-queue-manager --ref main`

### About the Founder
**Tabish Syed** — AI Agent Architect · Founder of GPU Queue Manager  
- **Phone:** [+91 78750 12501](tel:+917875012501)  
- **Email:** [tabishsyed05@gmail.com](mailto:tabishsyed05@gmail.com?subject=Inquiry%20%E2%80%94%20GPU%20Queue%20Manager)  
- **LinkedIn:** [linkedin.com/in/tabish-syed-52970325b](https://www.linkedin.com/in/tabish-syed-52970325b/)

---
<!-- LIVE_SITE_OVERVIEW:END -->


[Browse the file guide](FILES.md)

**Try the workflow** — Replay the same workloads under two schedulers and see when a batch job pauses to make room for another job.

After setup, run `make demo-watch`. Watch the checkpoint and resume events. Then run `make compare-quick` to compare policies on identical seeds. These are simulated GPU jobs.

A deterministic, heterogeneous-GPU cluster simulator with two schedulers:

- **fair** - deadline- and memory-aware, interactive-first, aging, per-user fair
  share, and safe preemption.
- **fifo** - strict first-in-first-out with the same simulator, job model, costs,
  checkpoint format, and metrics.

Jobs are assigned **whole GPUs exclusively**. A job's `memory_mb` is the memory it
needs on *every* GPU it receives, so memory is never oversubscribed and a GPU is
never double-assigned.

## Quick start

Requires Python 3.11+ and no third-party runtime packages.

```bash
cd gpu-queue-manager
# For tests and linting, install the development tools.
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'

# Watch a batch job get checkpointed, paused for interactive work, and resumed.
python -m gpuq demo

# Reproduce the fair-vs-FIFO comparison on all 60 saved traces.
python -m gpuq compare
# or, using the Makefile:
make compare
```

`make compare` writes the complete report to
`artifacts/fifo-comparison.txt`. The checked-in snapshot is
[docs/benchmark-results.txt](docs/benchmark-results.txt).

## What the comparison shows

All 1,824 jobs across 60 traces complete under both schedulers. The fair
scheduler trades more checkpoint overhead for much lower waiting and fewer
deadline misses; FIFO is cheaper and leaves far more idle GPU time while a
runnable job fits.

| pooled metric | fair | FIFO |
|---|---:|---:|
| completed | 1824/1824 | 1824/1824 |
| deadline misses | 670 | 843 |
| utilization | 0.800 | 0.698 |
| wait median / p95 / max (s) | 52.4 / 406.2 / 1065.9 | 253.2 / 723.4 / 1328.4 |
| wasted GPU-hours | 7.0678 | 3.0242 |
| idle GPU-hours while runnable | 0.6408 | 14.2356 |
| preemptions | 1808 | 0 |

FIFO is included as a real baseline, not a straw man: it has lower waste and
preemption in every family, ties the fair scheduler on light-trace deadline
misses and completions, and wins on max wait for the interactive-burst family.
See the full report for per-family, per-job-type, and per-user breakdowns.

## Commands

```bash
python -m gpuq demo [--watch] [--delay 0.05]
python -m gpuq run traces/saturated/seed-00.json --scheduler fair --events --timeline
python -m gpuq compare [--seeds 0-3] [--families light,saturated] [--format json]
python -m gpuq generate-traces --out traces --seeds 0-11
python -m gpuq shell traces/light/seed-00.json --state artifacts/session.json
```

The shell accepts:

```text
status
queue
timeline
events [N]
step N
run
submit owner=alice type=batch gpu_count=2 memory_mb=8192 duration=45 deadline_in=60
pause JOB_ID
resume JOB_ID
cancel JOB_ID
fail JOB_ID [reason]
save [PATH]
quit
```

With `--state`, the scheduler is persisted after every mutating command and
recovered from checkpoints on the next invocation.

## Architecture

```mermaid
flowchart TD
    T[Saved trace JSON] --> S[Simulator / virtual clock]
    C[Cluster: mixed GPU memory] --> S
    P[Fair or FIFO scheduler] -->|admit / preempt| S
    S --> G[Exclusive GPU assignment]
    S --> J[Job state machine]
    J --> W[Counting or training workload]
    J --> K[Atomic checkpoint store]
    K -->|verify sha256| S
    S --> M[Metrics: waits, misses, utilization, waste]
    M --> B[Benchmark report]
    S --> R[Atomic scheduler state snapshot]
    R -->|restart| S
```

## Job lifecycle

`QUEUED -> STARTING -> RESUMING -> RUNNING -> CHECKPOINTING -> PAUSED -> ...`

Terminal states are `SUCCEEDED`, `FAILED`, and `CANCELLED`. `RESUMING` is entered
only when restoring a verified checkpoint. A preemption or user pause holds the
job's GPUs during `CHECKPOINTING`; the GPUs are released only after the
checkpoint is verified.

## Scheduling policy

The fair score for a queued job is:

```text
score = type_base + aging_rate * wait + deadline_urgency + fairshare - preempt_penalty
```

- **Interactive first:** interactive jobs start with a much larger base score.
- **Deadline awareness:** urgency rises as slack against the deadline shrinks;
  jobs that can no longer make their deadline are marked `INFEASIBLE` once.
- **Aging:** every waiting job gains score with age, so batch work eventually
  outranks fresh interactive work.
- **Per-user fair share:** each owner's allocated GPU-seconds are compared with
  the mean; heavily served owners receive a bounded penalty and lightly served
  owners a bounded boost.
- **Memory fit:** GPU selection is deterministic best-fit, using the smallest
  sufficient GPUs first to preserve large GPUs for jobs that need them.
- **FIFO:** strictly arrival-ordered, no preemption and no backfill. A blocked
  head job intentionally blocks later jobs.

### Preemption and anti-thrash

A preemption is only requested when a job is urgent (interactive, near its
deadline, or aged past the starvation threshold). The victim must have run at
least `min_runtime`, be under `max_preemptions`, and be outside its cooldown.
Checkpoint wall time is charged to the victim's GPU allocation.

Additional brakes:

- one preemption at a time,
- a global preemption backoff,
- per-job cooldown and preemption cap,
- a short reservation for the job that triggered the preemption, so another
  waiting job cannot steal the freed GPUs.

Batch jobs are preferred victims. An interactive victim is allowed only as a
last-resort starvation guard after the batch job has waited past the threshold.

### Starvation bound

The starvation regression trace has two GPUs, continuous interactive arrivals,
and a batch job that arrives once the GPUs are full. With defaults:

```text
bound = starvation_threshold(45s) + victim min_runtime(5s)
      + checkpoint wall(<=3s) + startup(1s) + one tick(1s) = 55s
```

The test asserts the batch job's first start is within 55 seconds of arrival
(observed: 48 seconds), then verifies it eventually succeeds. The bound is
documented and enforced in `tests/test_simulation.py`.

## Checkpoints and recovery

A checkpoint is written as:

1. JSON payload to a temporary file, flush + `fsync`;
2. atomic rename to `checkpoint-NNNNNN.json`;
3. manifest containing the SHA-256 and size, also fsynced and atomically renamed;
4. checksum verification before the checkpoint is considered usable.

A crash at any point leaves the previous manifest/payload pair intact. On
restore the latest manifest is verified; corrupt or missing checkpoints are
skipped for older valid ones. If none are valid, the job restarts from zero and
the lost work is counted as recomputation. Disk-full and injected crash faults
are covered by tests.

Scheduler restart snapshots are written with the same temp-file + fsync +
rename pattern. On recovery, jobs that held GPUs are requeued as paused from
their last verified checkpoint - never with a stale GPU assignment - and
terminal jobs are not run again.

## Trace corpus

12 seeds of each family are saved under `traces/` (60 files):

| family | stress |
|---|---|
| `light` | sparse arrivals, free capacity |
| `saturated` | all GPUs busy, long batch jobs |
| `deadline-heavy` | tight and intentionally infeasible deadlines |
| `memory-fragmented` | mixed memory sizes, jobs that only fit specific GPUs |
| `interactive-burst` | bursts of short interactive work under batch load |

Both schedulers load the exact same saved JSON trace for a given seed.

## Metrics

- **Wait:** first start time minus arrival, pooled across jobs that started.
- **Deadline miss:** a job with a deadline that did not succeed by it.
- **Utilization:** GPU-seconds allocated (including checkpoint/restore) divided
  by cluster GPU capacity over the wall-clock makespan.
- **Useful utilization:** successful compute progress multiplied by GPU count,
  divided by capacity.
- **Wasted GPU-hours:**
  `recomputed work + checkpoint overhead + restore overhead + failed-attempt compute`,
  all in GPU-seconds, divided by 3600.
- **Idle while runnable:** idle GPU-seconds during which at least one queued job
  could have fit on the free GPUs. This is reported separately because it is a
  scheduling loss, not checkpoint overhead.

## Testing

```bash
make test
make lint
```

The suite covers memory and assignment invariants, no lost/double-completed
jobs, resumed output equality, checkpoint crashes/corruption/missing files/disk
full, scheduler restart, oversized-job rejection, the starvation bound,
determinism, user pause/resume, both schedulers, and the benchmark report.

## Real-GPU adapter

`gpuq.backend.RealGPUAdapter` is optional and **disabled by default**. It probes
local NVIDIA hardware through `nvidia-smi`, performs no network access, and
refuses to enable when no GPU is present. The simulator is always the default
backend; the adapter is an execution hook for deployments that supply an
accelerator kernel. Select it explicitly with:

```bash
python -m gpuq run traces/light/seed-00.json --backend real-gpu
```

## Limitations

- The simulator advances in one-second ticks, so checkpoint/restore wall times
  are quantized to tick boundaries (the actual held time is charged).
- Estimated durations are separate from actual durations, but the workload
  model is small and deterministic by design.
- The real-GPU adapter exposes inventory and a hook; it does not ship a CUDA
  training kernel.
- Fair-share is based on allocated GPU-seconds in the current run, not a
  historical multi-run quota.
