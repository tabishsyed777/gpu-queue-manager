from pathlib import Path

import pytest

from gpuq.models import GPU, Cluster, Job, JobSpec, JobState, JobType, Trace
from gpuq.scheduler import FairScheduler, FIFOScheduler, SchedulingContext
from gpuq.simulator import JobRejectedError, SimConfig, Simulator
from gpuq.traces import FAMILIES, generate_trace, load_trace

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _two_gpu_cluster():
    return Cluster([GPU("g0", 24 * 1024), GPU("g1", 24 * 1024)])


def test_invariants_across_every_trace_family():
    for family in FAMILIES:
        trace = generate_trace(family, 0)
        for scheduler in (FairScheduler(), FIFOScheduler()):
            sim = Simulator(trace, scheduler, SimConfig(check_invariants=True))
            result = sim.run()
            assert set(result.jobs) == {job.job_id for job in trace.jobs}
            assert all(job.is_terminal for job in result.jobs.values())
            assert len(sim.completed_ids) == sum(
                1 for job in result.jobs.values() if job.state == JobState.SUCCEEDED
            )
            assert not sim.gpu_assignment
            for job in result.jobs.values():
                if job.state == JobState.SUCCEEDED:
                    assert job.output is not None
                    assert job.end_time is not None


def test_same_seed_gives_same_schedule():
    trace = load_trace(PROJECT_ROOT / "traces/saturated/seed-00.json")
    signatures = []
    metrics = []
    for _ in range(2):
        sim = Simulator(trace, FairScheduler(), SimConfig(check_invariants=True))
        result = sim.run()
        signatures.append(sim.schedule_signature())
        metrics.append(result.metrics)
    assert signatures[0] == signatures[1]
    assert metrics[0].wait.to_dict() == metrics[1].wait.to_dict()
    assert metrics[0].preemptions == metrics[1].preemptions
    assert metrics[0].wasted_gpu_seconds == pytest.approx(metrics[1].wasted_gpu_seconds)


def test_fifo_never_preempts_and_uses_same_job_model():
    trace = load_trace(PROJECT_ROOT / "traces/saturated/seed-00.json")
    sim = Simulator(trace, FIFOScheduler(), SimConfig(check_invariants=True))
    result = sim.run()
    assert result.metrics.preemptions == 0
    assert all(job.preemptions == 0 for job in result.jobs.values())
    assert result.metrics.completed == len(trace.jobs)


def test_preemption_checkpoints_and_pauses_before_interactive_runs():
    cluster = _two_gpu_cluster()
    jobs = [
        JobSpec(
            "batch-a",
            "ada",
            JobType.BATCH,
            0,
            80,
            80,
            2,
            8192,
            checkpoint_interval=1000,
            min_runtime=5,
            max_preemptions=2,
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
    ]
    trace = Trace("preempt", "test", 1, cluster, jobs)
    sim = Simulator(trace, FairScheduler(), SimConfig(check_invariants=True))
    result = sim.run()
    kinds = [(e.time, e.kind) for e in result.events if e.job_id == "batch-a"]
    ordered = [kind for _, kind in kinds if kind in {
        "preempt_requested", "checkpoint_started", "checkpoint_verified", "preempted", "resumed"
    }]
    assert ordered.index("preempt_requested") < ordered.index("checkpoint_started")
    assert ordered.index("checkpoint_started") < ordered.index("checkpoint_verified")
    assert ordered.index("checkpoint_verified") < ordered.index("preempted")
    assert "resumed" in ordered
    batch = result.jobs["batch-a"]
    assert batch.preemptions >= 1
    assert batch.state == JobState.SUCCEEDED
    preempted_attempts = [a for a in batch.attempts if a.state == "preempted"]
    assert preempted_attempts
    assert all(a.preempt_checkpoint_ok is True for a in preempted_attempts)
    # The interactive job started only after the verified checkpoint.
    interactive = result.jobs["interactive-a"]
    verified = next(e.time for e in result.events if e.kind == "checkpoint_verified")
    assert interactive.start_time is not None and interactive.start_time >= verified


def test_oversized_jobs_are_rejected_clearly():
    cluster = Cluster([GPU("only", 8 * 1024)])
    trace = Trace("tiny", "test", 0, cluster, [])
    sim = Simulator(trace, FairScheduler())
    oversized = JobSpec("too-big", "alice", JobType.BATCH, 0, 10, 10, 2, 4096)
    with pytest.raises(JobRejectedError, match="requests 2 GPUs"):
        sim.submit(oversized)
    too_much_memory = JobSpec("too-much", "alice", JobType.BATCH, 0, 10, 10, 1, 16 * 1024)
    with pytest.raises(JobRejectedError, match="needs 16384 MB"):
        sim.submit(too_much_memory)
    with pytest.raises(ValueError):
        Trace("bad", "test", 0, cluster, [oversized])


def test_deadline_infeasible_and_missed_are_reported():
    cluster = Cluster([GPU("g0", 16 * 1024)])
    jobs = [
        JobSpec(
            "late",
            "alice",
            JobType.BATCH,
            0,
            30,
            30,
            1,
            8192,
            deadline=5,
            checkpoint_interval=1000,
        )
    ]
    trace = Trace("deadline", "test", 0, cluster, jobs)
    sim = Simulator(trace, FairScheduler(), SimConfig(check_invariants=True))
    result = sim.run()
    job = result.jobs["late"]
    assert job.deadline_infeasible
    assert job.deadline_missed
    assert result.metrics.deadline_misses == 1
    assert any(e.kind == "deadline_infeasible" for e in result.events)
    assert any(e.kind == "deadline_missed" for e in result.events)


def test_low_priority_job_runs_under_continuous_interactive_load_within_bound():
    cluster = _two_gpu_cluster()
    jobs = []
    for index in range(30):
        jobs.append(
            JobSpec(
                f"i{index:02d}",
                "burst-group",
                JobType.INTERACTIVE,
                float(index * 2),
                12,
                12,
                1,
                8192,
                min_runtime=2,
                max_preemptions=1,
                checkpoint_interval=1000,
            )
        )
    jobs.append(
        JobSpec(
            "starved-batch",
            "lab",
            JobType.BATCH,
            10,
            80,
            80,
            1,
            8192,
            min_runtime=5,
            max_preemptions=2,
            checkpoint_interval=1000,
        )
    )
    trace = Trace("starvation", "test", 0, cluster, jobs)
    sim = Simulator(trace, FairScheduler(), SimConfig(check_invariants=True))
    result = sim.run()
    batch = result.jobs["starved-batch"]
    # Stated bound: starvation_threshold (45) + victim min runtime (5)
    # + checkpoint wall time (<=3) + startup (1) + one tick (1) = 55 seconds.
    assert batch.start_time is not None
    assert batch.start_time - batch.spec.arrival <= 55.0
    assert batch.state == JobState.SUCCEEDED


def test_user_pause_and_resume_round_trip():
    cluster = Cluster([GPU("g0", 16 * 1024)])
    jobs = [
        JobSpec(
            "pausable",
            "alice",
            JobType.BATCH,
            0,
            25,
            25,
            1,
            8192,
            checkpoint_interval=1000,
            min_runtime=1,
        )
    ]
    trace = Trace("pause", "test", 0, cluster, jobs)
    sim = Simulator(trace, FairScheduler(), SimConfig(check_invariants=True))
    sim.step(3)
    sim.pause("pausable")
    sim.step(8)
    job = sim.jobs["pausable"]
    assert job.state == JobState.PAUSED
    assert job.user_paused
    assert job.last_checkpoint_seq >= 1
    sim.resume("pausable")
    sim.step(1)
    assert not job.user_paused
    result = sim.run()
    assert result.jobs["pausable"].state == JobState.SUCCEEDED


def test_real_gpu_adapter_is_disabled_by_default():
    from gpuq.backend import RealGPUAdapter, SimulatedBackend, make_backend

    adapter = RealGPUAdapter()
    assert adapter.enabled is False
    assert adapter.available is False
    assert adapter.cluster() is None
    assert make_backend("simulated").simulated is True
    assert SimulatedBackend().cluster() is None


def test_failed_job_state_releases_gpus_and_is_counted():
    cluster = Cluster([GPU("g0", 16 * 1024)])
    trace = Trace(
        "fail",
        "test",
        0,
        cluster,
        [JobSpec("doomed", "alice", JobType.BATCH, 0, 50, 50, 1, 8192)],
    )
    sim = Simulator(trace, FairScheduler(), SimConfig(check_invariants=True))
    sim.step(3)
    sim.fail("doomed", "unit-test fault")
    assert sim.jobs["doomed"].state == JobState.FAILED
    assert not sim.gpu_assignment
    metrics = sim.result().metrics
    assert metrics.failed == 1
    assert metrics.completed == 0


def test_cancel_is_immediate_and_releases_gpus():
    cluster = Cluster([GPU("g0", 16 * 1024)])
    trace = Trace(
        "cancel",
        "test",
        0,
        cluster,
        [JobSpec("cancel-me", "alice", JobType.BATCH, 0, 50, 50, 1, 8192)],
    )
    sim = Simulator(trace, FairScheduler(), SimConfig(check_invariants=True))
    sim.step(3)
    sim.cancel("cancel-me")
    assert sim.jobs["cancel-me"].state == JobState.CANCELLED
    assert not sim.gpu_assignment
    assert sim.result().metrics.cancelled == 1


def test_fairshare_penalizes_a_heavily_served_user():
    cluster = _two_gpu_cluster()
    heavy = Job(JobSpec("heavy-job", "heavy", JobType.BATCH, 0, 20, 20, 1, 8192), arrived=True)
    light = Job(JobSpec("light-job", "light", JobType.BATCH, 0, 20, 20, 1, 8192), arrived=True)
    jobs = {heavy.job_id: heavy, light.job_id: light}
    context = SchedulingContext(
        now=10.0,
        cluster=cluster,
        free_gpu_ids=("g0", "g1"),
        jobs=jobs,
        user_gpu_seconds={"heavy": 1000.0, "light": 0.0},
    )
    plan = FairScheduler().plan(context)
    assert plan.scores["light-job"] > plan.scores["heavy-job"]
