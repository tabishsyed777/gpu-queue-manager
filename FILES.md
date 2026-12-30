# File guide

[Back to the README](README.md) · 86 tracked paths, grouped by folder. Generated dependencies and local settings are excluded.

## Root

- [`.gitignore`](.gitignore) — Local artifacts excluded from version control
- [`FILES.md`](FILES.md) — Navigation index for the repository
- [`Makefile`](Makefile) — Shortcuts for local workflows
- [`README.md`](README.md) — Project overview, setup and operating notes
- [`pyproject.toml`](pyproject.toml) — Python packaging, dependencies and tool settings

## docs

- [`benchmark-results.txt`](docs/benchmark-results.txt) — Reference text for benchmark results

## gpuq

- [`__init__.py`](gpuq/__init__.py) — Python package entry point for gpuq
- [`__main__.py`](gpuq/__main__.py) — Command-line module entry point
- [`backend.py`](gpuq/backend.py) — Execution backends.
- [`benchmark.py`](gpuq/benchmark.py) — Run both schedulers on identical saved traces and aggregate the results.
- [`checkpoints.py`](gpuq/checkpoints.py) — Crash-safe, checksum-verified checkpoint storage.
- [`cli.py`](gpuq/cli.py) — Command-line interface for the GPU queue manager.
- [`metrics.py`](gpuq/metrics.py) — Run metrics and their aggregation for scheduler comparisons.
- [`models.py`](gpuq/models.py) — Core data model for the GPU queue manager.
- [`recovery.py`](gpuq/recovery.py) — Atomic persistence for scheduler restart recovery.
- [`scheduler.py`](gpuq/scheduler.py) — Scheduling policies.
- [`simulator.py`](gpuq/simulator.py) — Discrete virtual-clock cluster simulator.
- [`traces.py`](gpuq/traces.py) — Reproducible trace families used by the scheduler comparison.
- [`workload.py`](gpuq/workload.py) — Small, real workloads used by the simulator's checkpoints.

## tests

- [`conftest.py`](tests/conftest.py) — Conftest
- [`test_benchmark.py`](tests/test_benchmark.py) — Checks benchmark · test_saved_trace_corpus_is_present_and_identical_inputs_load, test_benchmark_reports_required_metrics_and_fifo_cases
- [`test_checkpoints.py`](tests/test_checkpoints.py) — Checks checkpoints · test_crash_after_temp_write_keeps_previous_checkpoint, test_crash_after_rename_leaves_no_manifest, test_corrupt_latest_falls_back_to_previous
- [`test_cli.py`](tests/test_cli.py) — Checks cli · test_demo_shows_batch_pause_and_resume, test_compare_quick_light_trace, test_shell_rejects_oversized_submit
- [`test_recovery.py`](tests/test_recovery.py) — Checks recovery · test_scheduler_restart_recovers_from_checkpoints_and_keeps_terminal_jobs, test_corrupt_or_missing_checkpoint_recovers_safely, test_disk_full_during_preemption_keeps_job_running
- [`test_simulation.py`](tests/test_simulation.py) — Checks simulation · test_invariants_across_every_trace_family, test_same_seed_gives_same_schedule, test_fifo_never_preempts_and_uses_same_job_model
- [`test_workload.py`](tests/test_workload.py) — Checks workload · test_checkpoint_resume_matches_uninterrupted_counting, test_checkpoint_resume_matches_uninterrupted_training, test_multiple_resumes_are_exact

## traces/deadline-heavy

- [`seed-00.json`](traces/deadline-heavy/seed-00.json) — Saved deadline-heavy workload for repeatable scheduler comparisons
- [`seed-01.json`](traces/deadline-heavy/seed-01.json) — Saved deadline-heavy workload for repeatable scheduler comparisons
- [`seed-02.json`](traces/deadline-heavy/seed-02.json) — Saved deadline-heavy workload for repeatable scheduler comparisons
- [`seed-03.json`](traces/deadline-heavy/seed-03.json) — Saved deadline-heavy workload for repeatable scheduler comparisons
- [`seed-04.json`](traces/deadline-heavy/seed-04.json) — Saved deadline-heavy workload for repeatable scheduler comparisons
- [`seed-05.json`](traces/deadline-heavy/seed-05.json) — Saved deadline-heavy workload for repeatable scheduler comparisons
- [`seed-06.json`](traces/deadline-heavy/seed-06.json) — Saved deadline-heavy workload for repeatable scheduler comparisons
- [`seed-07.json`](traces/deadline-heavy/seed-07.json) — Saved deadline-heavy workload for repeatable scheduler comparisons
- [`seed-08.json`](traces/deadline-heavy/seed-08.json) — Saved deadline-heavy workload for repeatable scheduler comparisons
- [`seed-09.json`](traces/deadline-heavy/seed-09.json) — Saved deadline-heavy workload for repeatable scheduler comparisons
- [`seed-10.json`](traces/deadline-heavy/seed-10.json) — Saved deadline-heavy workload for repeatable scheduler comparisons
- [`seed-11.json`](traces/deadline-heavy/seed-11.json) — Saved deadline-heavy workload for repeatable scheduler comparisons

## traces/interactive-burst

- [`seed-00.json`](traces/interactive-burst/seed-00.json) — Saved interactive-burst workload for repeatable scheduler comparisons
- [`seed-01.json`](traces/interactive-burst/seed-01.json) — Saved interactive-burst workload for repeatable scheduler comparisons
- [`seed-02.json`](traces/interactive-burst/seed-02.json) — Saved interactive-burst workload for repeatable scheduler comparisons
- [`seed-03.json`](traces/interactive-burst/seed-03.json) — Saved interactive-burst workload for repeatable scheduler comparisons
- [`seed-04.json`](traces/interactive-burst/seed-04.json) — Saved interactive-burst workload for repeatable scheduler comparisons
- [`seed-05.json`](traces/interactive-burst/seed-05.json) — Saved interactive-burst workload for repeatable scheduler comparisons
- [`seed-06.json`](traces/interactive-burst/seed-06.json) — Saved interactive-burst workload for repeatable scheduler comparisons
- [`seed-07.json`](traces/interactive-burst/seed-07.json) — Saved interactive-burst workload for repeatable scheduler comparisons
- [`seed-08.json`](traces/interactive-burst/seed-08.json) — Saved interactive-burst workload for repeatable scheduler comparisons
- [`seed-09.json`](traces/interactive-burst/seed-09.json) — Saved interactive-burst workload for repeatable scheduler comparisons
- [`seed-10.json`](traces/interactive-burst/seed-10.json) — Saved interactive-burst workload for repeatable scheduler comparisons
- [`seed-11.json`](traces/interactive-burst/seed-11.json) — Saved interactive-burst workload for repeatable scheduler comparisons

## traces/light

- [`seed-00.json`](traces/light/seed-00.json) — Saved light workload for repeatable scheduler comparisons
- [`seed-01.json`](traces/light/seed-01.json) — Saved light workload for repeatable scheduler comparisons
- [`seed-02.json`](traces/light/seed-02.json) — Saved light workload for repeatable scheduler comparisons
- [`seed-03.json`](traces/light/seed-03.json) — Saved light workload for repeatable scheduler comparisons
- [`seed-04.json`](traces/light/seed-04.json) — Saved light workload for repeatable scheduler comparisons
- [`seed-05.json`](traces/light/seed-05.json) — Saved light workload for repeatable scheduler comparisons
- [`seed-06.json`](traces/light/seed-06.json) — Saved light workload for repeatable scheduler comparisons
- [`seed-07.json`](traces/light/seed-07.json) — Saved light workload for repeatable scheduler comparisons
- [`seed-08.json`](traces/light/seed-08.json) — Saved light workload for repeatable scheduler comparisons
- [`seed-09.json`](traces/light/seed-09.json) — Saved light workload for repeatable scheduler comparisons
- [`seed-10.json`](traces/light/seed-10.json) — Saved light workload for repeatable scheduler comparisons
- [`seed-11.json`](traces/light/seed-11.json) — Saved light workload for repeatable scheduler comparisons

## traces/memory-fragmented

- [`seed-00.json`](traces/memory-fragmented/seed-00.json) — Saved memory-fragmented workload for repeatable scheduler comparisons
- [`seed-01.json`](traces/memory-fragmented/seed-01.json) — Saved memory-fragmented workload for repeatable scheduler comparisons
- [`seed-02.json`](traces/memory-fragmented/seed-02.json) — Saved memory-fragmented workload for repeatable scheduler comparisons
- [`seed-03.json`](traces/memory-fragmented/seed-03.json) — Saved memory-fragmented workload for repeatable scheduler comparisons
- [`seed-04.json`](traces/memory-fragmented/seed-04.json) — Saved memory-fragmented workload for repeatable scheduler comparisons
- [`seed-05.json`](traces/memory-fragmented/seed-05.json) — Saved memory-fragmented workload for repeatable scheduler comparisons
- [`seed-06.json`](traces/memory-fragmented/seed-06.json) — Saved memory-fragmented workload for repeatable scheduler comparisons
- [`seed-07.json`](traces/memory-fragmented/seed-07.json) — Saved memory-fragmented workload for repeatable scheduler comparisons
- [`seed-08.json`](traces/memory-fragmented/seed-08.json) — Saved memory-fragmented workload for repeatable scheduler comparisons
- [`seed-09.json`](traces/memory-fragmented/seed-09.json) — Saved memory-fragmented workload for repeatable scheduler comparisons
- [`seed-10.json`](traces/memory-fragmented/seed-10.json) — Saved memory-fragmented workload for repeatable scheduler comparisons
- [`seed-11.json`](traces/memory-fragmented/seed-11.json) — Saved memory-fragmented workload for repeatable scheduler comparisons

## traces/saturated

- [`seed-00.json`](traces/saturated/seed-00.json) — Saved saturated workload for repeatable scheduler comparisons
- [`seed-01.json`](traces/saturated/seed-01.json) — Saved saturated workload for repeatable scheduler comparisons
- [`seed-02.json`](traces/saturated/seed-02.json) — Saved saturated workload for repeatable scheduler comparisons
- [`seed-03.json`](traces/saturated/seed-03.json) — Saved saturated workload for repeatable scheduler comparisons
- [`seed-04.json`](traces/saturated/seed-04.json) — Saved saturated workload for repeatable scheduler comparisons
- [`seed-05.json`](traces/saturated/seed-05.json) — Saved saturated workload for repeatable scheduler comparisons
- [`seed-06.json`](traces/saturated/seed-06.json) — Saved saturated workload for repeatable scheduler comparisons
- [`seed-07.json`](traces/saturated/seed-07.json) — Saved saturated workload for repeatable scheduler comparisons
- [`seed-08.json`](traces/saturated/seed-08.json) — Saved saturated workload for repeatable scheduler comparisons
- [`seed-09.json`](traces/saturated/seed-09.json) — Saved saturated workload for repeatable scheduler comparisons
- [`seed-10.json`](traces/saturated/seed-10.json) — Saved saturated workload for repeatable scheduler comparisons
- [`seed-11.json`](traces/saturated/seed-11.json) — Saved saturated workload for repeatable scheduler comparisons
