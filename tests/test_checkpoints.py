from pathlib import Path

import pytest

from gpuq.checkpoints import (
    CheckpointCorrupt,
    CheckpointMissing,
    CheckpointStore,
    DiskFullError,
    InjectedCrash,
)


def test_crash_after_temp_write_keeps_previous_checkpoint(tmp_path: Path):
    store = CheckpointStore(tmp_path)
    store.save("job-a", 1, {"progress": 10})
    store.faults.crash_after_temp_write = {2}
    with pytest.raises(InjectedCrash):
        store.save("job-a", 2, {"progress": 20})
    loaded = store.load_latest("job-a")
    assert loaded.payload == {"progress": 10}
    assert loaded.record.sequence == 1


def test_crash_after_rename_leaves_no_manifest(tmp_path: Path):
    store = CheckpointStore(tmp_path)
    store.save("job-a", 1, {"progress": 10})
    store.faults.crash_after_rename = {2}
    with pytest.raises(InjectedCrash):
        store.save("job-a", 2, {"progress": 20})
    loaded = store.load_latest("job-a")
    assert loaded.payload == {"progress": 10}


def test_corrupt_latest_falls_back_to_previous(tmp_path: Path):
    store = CheckpointStore(tmp_path)
    store.save("job-a", 1, {"progress": 10})
    store.save("job-a", 2, {"progress": 20})
    payload = store.job_dir("job-a") / "checkpoint-000002.json"
    payload.write_bytes(payload.read_bytes() + b"garbage")
    loaded = store.load_latest("job-a")
    assert loaded.payload == {"progress": 10}
    assert loaded.skipped


def test_missing_payload_is_detected(tmp_path: Path):
    store = CheckpointStore(tmp_path)
    store.save("job-a", 1, {"progress": 10})
    (store.job_dir("job-a") / "checkpoint-000001.json").unlink()
    with pytest.raises(CheckpointCorrupt):
        store.load_latest("job-a")


def test_disk_full_keeps_previous_checkpoint(tmp_path: Path):
    store = CheckpointStore(tmp_path)
    store.save("job-a", 1, {"progress": 10})
    store.capacity_bytes = store.used_bytes() + 1
    with pytest.raises(DiskFullError):
        store.save("job-a", 2, {"progress": 20, "padding": "x" * 100})
    assert store.load_latest("job-a").payload == {"progress": 10}


def test_save_verifies_checksum(tmp_path: Path):
    store = CheckpointStore(tmp_path)
    store.faults.corrupt_after_write = {1}
    with pytest.raises(CheckpointCorrupt):
        store.save("job-a", 1, {"progress": 10})


def test_manifest_is_not_written_before_payload(tmp_path: Path):
    store = CheckpointStore(tmp_path)
    store.faults.crash_after_temp_write = {1}
    with pytest.raises(InjectedCrash):
        store.save("job-a", 1, {"progress": 10})
    assert not (store.job_dir("job-a") / "manifest-000001.json").exists()
    with pytest.raises(CheckpointMissing):
        store.load_latest("job-a")
