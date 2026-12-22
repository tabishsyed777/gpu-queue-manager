from pathlib import Path

from gpuq.cli import main

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_demo_shows_batch_pause_and_resume(capsys):
    code = main(["demo"])
    out = capsys.readouterr().out
    assert code == 0
    assert "checkpoint_verified" in out
    assert "preempted" in out
    assert "resumed" in out
    assert "batch-train: 1 pause(s), 1 resume(s)" in out


def test_compare_quick_light_trace(capsys):
    code = main(["compare", "--seeds", "0", "--families", "light", "--quiet"])
    assert code == 0


def test_shell_rejects_oversized_submit(capsys):
    code = main(
        [
            "shell",
            str(PROJECT_ROOT / "traces/light/seed-00.json"),
            "--commands",
            "submit owner=alice type=batch gpu_count=99 memory_mb=8192 duration=10; quit",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "rejected" in out
    assert "requests 99 GPUs" in out
