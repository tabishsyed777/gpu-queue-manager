import pytest

from gpuq.models import JobSpec, JobType


def test_invalid_job_parameters():
    base = dict(job_id="j", owner="team", job_type=JobType.BATCH, arrival=0,
                estimated_duration=12, actual_duration=10, gpu_count=1, memory_mb=16)
    for key, value in (("arrival", float("nan")), ("deadline", float("inf")),
                       ("gpu_count", True), ("memory_mb", 2.5)):
        with pytest.raises(ValueError):
            JobSpec(**{**base, key: value})
