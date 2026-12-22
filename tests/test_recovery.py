from pathlib import Path

import pytest

from gpuq.checkpoints import CheckpointStore
from gpuq.models import GPU, Cluster, JobSpec, JobState, JobType, Trace, WorkloadKind
from gpuq.scheduler import FairScheduler
from gpuq.simulator import SimConfig, Simulator
from gpuq.traces import generate_trace
from gpuq.workload import make_workload


def _two_gpu_cluster():
    return Cluster([GPU("g0", 24 * 1024), GPU("g1", 24 * 1024)])


def _preempt_trace():
    return Trace(
        "preempt-recovery",
        "test",
        0,
        _two_gpu_cluster(),
        [
            JobSpec(
                "batch-a",
                "ada",
                JobType.BATCH,
                0,
                70,
                70,
                2,
                8192,
                checkpoint_interval=20,
                min_runtime=5,
                max_preemptions=3,
                workload=WorkloadKind.TRAINING,
                workload_seed=4,
            ),
            JobSpec(
                "interactive-a",
                "grace",
                JobType.INTERACTIVE,
                10,
                5,
                5,
                1,
                8192,
                checkpoint_interval=1000,
                min_runtime=2,
            ),
        ],
    )


def _expected_output(trace: Trace, job_id: str, units_per_second: int = 2) -> dict:
    spec = next(j for j in trace.jobs if j.job_id == job_id)
    total = max(1, round(spec.actual_duration * units_per_second))
    workload = make_workload(spec.workload, spec.workload_seed, total)
    workload.advance(total)
    return workload.output()


def test_scheduler_restart_recovers_from_checkpoints_and_keeps_terminal_jobs(tmp_path: Path):
    trace = generate_trace("saturated", 0)
    baseline = Simulator(trace, FairScheduler()).run()
    store = CheckpointStore(tmp_path / "checkpoints")
    sim = Simulator(trace, FairScheduler(), checkpoint_store=store)
    sim.step(75)
    assert any(job.is_holding_gpus or job.state == JobState.RUNNING for job in sim.jobs.values())
    state_path = tmp_path / "scheduler-state.json"
    sim.save_state(state_path)
    restored = Simulator.load_state(state_path, checkpoint_store=store)
    assert restored.now == pytest.approx(sim.now)
    assert not restored.gpu_assignment
    result = restored.run()
    assert all(job.is_terminal for job in result.jobs.values())
    successes = [job for job in result.jobs.values() if job.state == JobState.SUCCEEDED]
    assert len(restored.completed_ids) == len(successes)
    for job in successes:
        assert job.output == baseline.jobs[job.job_id].output


@pytest.mark.parametrize("damage", ["corrupt", "missing"])
def test_corrupt_or_missing_checkpoint_recovers_safely(tmp_path: Path, damage: str):
    trace = _preempt_trace()
    expected = _expected_output(trace, "batch-a")
    store = CheckpointStore(tmp_path / "checkpoints")
    sim = Simulator(trace, FairScheduler(), checkpoint_store=store, config=SimConfig(check_invariants=True))
    for _ in range(40):
        if sim.jobs["batch-a"].state == JobState.PAUSED:
            break
        sim.tick()
    batch = sim.jobs["batch-a"]
    assert batch.state == JobState.PAUSED
    loaded = store.load_latest("batch-a")
    if damage == "corrupt":
        loaded.record.payload_path.write_bytes(loaded.record.payload_path.read_bytes() + b"broken")
    else:
        loaded.record.payload_path.unlink()
    result = sim.run()
    assert result.jobs["batch-a"].state == JobState.SUCCEEDED
    assert result.jobs["batch-a"].output == expected
    assert any(
        e.kind in {"restore_fallback", "restore_failed"} for e in result.events
    )


def test_disk_full_during_preemption_keeps_job_running(tmp_path: Path):
    trace = _preempt_trace()
    store = CheckpointStore(tmp_path / "checkpoints", capacity_bytes=1)
    sim = Simulator(trace, FairScheduler(), checkpoint_store=store, config=SimConfig(check_invariants=True))
    result = sim.run()
    batch = result.jobs["batch-a"]
    assert batch.preemptions == 0
    assert batch.state == JobState.SUCCEEDED
    assert any(e.kind == "checkpoint_failed" for e in result.events)
    assert not any(e.kind == "preempted" and e.job_id == "batch-a" for e in result.events)


def test_restart_with_corrupt_checkpoint_still_produces_correct_output(tmp_path: Path):
    trace = _preempt_trace()
    expected = _expected_output(trace, "batch-a")
    store = CheckpointStore(tmp_path / "checkpoints")
    sim = Simulator(trace, FairScheduler(), checkpoint_store=store)
    for _ in range(40):
        if sim.jobs["batch-a"].state == JobState.PAUSED:
            break
        sim.tick()
    loaded = store.load_latest("batch-a")
    loaded.record.payload_path.write_bytes(loaded.record.payload_path.read_bytes() + b"bad")
    state = sim.export_state()
    restored = Simulator.from_state(state, checkpoint_store=store)
    result = restored.run()
    assert result.jobs["batch-a"].state == JobState.SUCCEEDED
    assert result.jobs["batch-a"].output == expected


def test_state_store_roundtrip_and_corruption(tmp_path: Path):
    from gpuq.recovery import StateCorrupt, StateStore

    path = tmp_path / "state.json"
    store = StateStore(path)
    store.save({"a": 1, "b": [2]})
    assert store.load() == {"a": 1, "b": [2]}
    path.write_text("{not json")
    with pytest.raises(StateCorrupt):
        store.load()
