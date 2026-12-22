from gpuq.models import WorkloadKind
from gpuq.workload import make_workload, workload_from_state


def _run(kind: WorkloadKind, total: int, seed: int) -> dict:
    workload = make_workload(kind, seed, total)
    workload.advance(total)
    return workload.output()


def test_checkpoint_resume_matches_uninterrupted_counting():
    expected = _run(WorkloadKind.COUNTING, 137, 3)
    workload = make_workload(WorkloadKind.COUNTING, 3, 137)
    workload.advance(61)
    state = workload.state()
    resumed = workload_from_state(WorkloadKind.COUNTING, 3, 137, state)
    resumed.advance(76)
    assert resumed.output() == expected


def test_checkpoint_resume_matches_uninterrupted_training():
    expected = _run(WorkloadKind.TRAINING, 211, 11)
    workload = make_workload(WorkloadKind.TRAINING, 11, 211)
    workload.advance(93)
    state = workload.state()
    resumed = workload_from_state(WorkloadKind.TRAINING, 11, 211, state)
    resumed.advance(118)
    assert resumed.output() == expected


def test_multiple_resumes_are_exact():
    expected = _run(WorkloadKind.TRAINING, 50, 5)
    workload = make_workload(WorkloadKind.TRAINING, 5, 50)
    for _ in range(10):
        workload.advance(5)
        workload = workload_from_state(WorkloadKind.TRAINING, 5, 50, workload.state())
    assert workload.output() == expected


def test_restore_rejects_wrong_workload_identity():
    workload = make_workload(WorkloadKind.TRAINING, 1, 20)
    state = workload.state()
    try:
        workload_from_state(WorkloadKind.TRAINING, 2, 20, state)
    except ValueError as exc:
        assert "seed" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected seed mismatch")
