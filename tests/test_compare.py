from pathlib import Path

from iaserve.bench.compare import _outputs, run_counts, run_records
from iaserve.overlap.schema import GenRecord, JsonlWriter
from iaserve.sim.run_branches import _clear_run_outputs


def _rec(branch, agent, step, output, completion, t0=0.0, dt=1.0):
    return GenRecord(
        branch=branch, agent=agent, step=step, request_id=f"r{branch}{agent}{step}{completion}",
        prompt="p", output=output, prompt_tokens=10, completion_tokens=completion,
        cached_tokens=0, finish_reason="stop", t_start=t0, t_end=t0 + dt,
    )


def _write(run_dir: Path, branch: int, records):
    with JsonlWriter(run_dir / f"branch_{branch}.jsonl") as w:
        for r in records:
            w.write(r)


def test_run_counts_keeps_the_last_record_per_key_and_reports_duplicates(tmp_path):
    # An interrupted attempt logged two records, then the restarted run appended its own three.
    _write(tmp_path, 0, [_rec("0", "a", 0, "old", 50), _rec("0", "b", 0, "old", 50)])
    _write(tmp_path, 0, [_rec("0", "a", 0, "new", 20), _rec("0", "b", 0, "new", 30), _rec("0", "c", 0, "new", 40, dt=3.0)])
    _write(tmp_path, 1, [_rec("1", "a", 0, "x", 5)])

    records, lines = run_records(tmp_path, 2)
    assert lines == 6
    assert len(records) == 4
    assert records[("0", "a", 0)].output == "new"

    counts = run_counts(tmp_path, 2)
    assert counts["requests"] == 4
    assert counts["duplicate_records"] == 2
    assert counts["completion_tokens"] == 20 + 30 + 40 + 5
    assert counts["prompt_tokens"] == 40
    assert counts["finish_reasons"] == {"stop": 4}
    assert counts["mean_latency_s"] == (1.0 + 1.0 + 3.0 + 1.0) / 4

    assert _outputs(tmp_path, 2) == {("0", "a", 0): "new", ("0", "b", 0): "new", ("0", "c", 0): "new", ("1", "a", 0): "x"}


def test_run_counts_tolerates_missing_branch_files(tmp_path):
    counts = run_counts(tmp_path, 3)
    assert counts["requests"] == 0
    assert counts["duplicate_records"] == 0
    assert counts["mean_latency_s"] is None


def test_clear_run_outputs_removes_a_previous_attempt(tmp_path):
    _write(tmp_path, 0, [_rec("0", "a", 0, "old", 1)])
    _write(tmp_path, 1, [_rec("1", "a", 0, "old", 1)])
    (tmp_path / "summary.json").write_text("{}")
    (tmp_path / "keep.txt").write_text("not a run output")

    assert _clear_run_outputs(tmp_path) == 3
    assert not list(tmp_path.glob("branch_*.jsonl"))
    assert not (tmp_path / "summary.json").exists()
    assert (tmp_path / "keep.txt").exists()
    assert _clear_run_outputs(tmp_path) == 0
