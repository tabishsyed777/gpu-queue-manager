import json
from pathlib import Path

from gpuq.benchmark import render_json, render_text, run_benchmark_from_dir
from gpuq.traces import FAMILIES, generate_all, load_all

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_saved_trace_corpus_is_present_and_identical_inputs_load():
    traces = load_all(PROJECT_ROOT / "traces")
    assert len(traces) == 5 * 12
    assert {t.family for t in traces} == set(FAMILIES)


def test_benchmark_reports_required_metrics_and_fifo_cases(tmp_path: Path):
    generate_all(tmp_path / "traces", seeds=range(2))
    report = run_benchmark_from_dir(tmp_path / "traces", seeds=[0, 1])
    assert report.traces == 10
    assert report.runs == 20
    assert set(report.overall) == {"fair", "fifo"}
    for aggregate in report.overall.values():
        assert aggregate.completed == aggregate.jobs_total
        assert aggregate.wait.count > 0
        assert set(aggregate.wait_by_type) >= {"batch", "interactive"}
        assert aggregate.wait_by_user
        assert 0 <= aggregate.utilization <= 1
        assert aggregate.wasted_gpu_seconds >= 0
        assert aggregate.idle_runnable_gpu_seconds >= 0
    fifo_families = [f.family for f in report.families if f.fifo_advantages]
    assert fifo_families, "expected at least one family where FIFO is as good or better"
    assert report.overall["fair"].checkpoint_gpu_seconds > 0
    assert report.overall["fifo"].idle_runnable_gpu_seconds > 0
    text = render_text(report)
    assert "WAIT BY JOB TYPE" in text
    assert "WAIT BY USER" in text
    assert "FIFO matched or beat" in text
    data = json.loads(render_json(report))
    assert len(data["families"]) == 5
    assert "wasted_gpu_hours" in data["overall"]["fair"]
