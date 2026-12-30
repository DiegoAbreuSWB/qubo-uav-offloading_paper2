"""A repeated or interrupted job must never leave stale rows in the analysis."""

import json

from uavsched.runner import load_rows, run_jobs

VALUE = {"now": 1}


def worker(job):
    return [{"value": VALUE["now"], "k": k} for k in range(2)]


def rerun(folder, key):
    """Mark a finished job as superseded, as a manual re-execution does."""
    with open(folder / "jobs.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"job": key, "status": "superseded", "elapsed_s": 0, "rows": 0}) + "\n")


def test_last_execution_wins(tmp_path):
    jobs = [{"job": "a"}, {"job": "b"}]
    VALUE["now"] = 1
    run_jobs("t", jobs, worker, workers=1, folder=tmp_path)
    for key in ("a", "b", "b"):  # a job in the middle, the last one, and the last one again
        rerun(tmp_path, key)
        VALUE["now"] += 1
        run_jobs("t", jobs, worker, workers=1, folder=tmp_path)
    r = load_rows("t", tmp_path)
    assert r.groupby("job").value.apply(list).to_dict() == {"a": [2, 2], "b": [4, 4]}


def test_interrupted_job(tmp_path):
    jobs = [{"job": "a"}, {"job": "b"}]
    VALUE["now"] = 1
    run_jobs("t", jobs[:1], worker, workers=1, folder=tmp_path)
    with open(tmp_path / "rows.jsonl", "a", encoding="utf-8") as fh:  # rows of b without its record, last line cut
        fh.write(json.dumps({"job": "b", "value": -1, "k": 0}) + "\n" + '{"job": "b", "val')
    VALUE["now"] = 7
    run_jobs("t", jobs, worker, workers=1, folder=tmp_path)
    r = load_rows("t", tmp_path)
    assert r.groupby("job").value.apply(list).to_dict() == {"a": [1, 1], "b": [7, 7]}


def test_missing_rows_are_an_error(tmp_path):
    run_jobs("t", [{"job": "a"}], worker, workers=1, folder=tmp_path)
    lines = (tmp_path / "rows.jsonl").read_text(encoding="utf-8").splitlines()
    (tmp_path / "rows.jsonl").write_text(lines[0] + "\n", encoding="utf-8")
    try:
        load_rows("t", tmp_path)
    except ValueError:
        return
    raise AssertionError("lost rows went unnoticed")


def test_cut_job_record_is_run_again(tmp_path):
    jobs = [{"job": "a"}, {"job": "b"}]
    VALUE["now"] = 1
    run_jobs("t", jobs, worker, workers=1, folder=tmp_path)
    path = tmp_path / "jobs.jsonl"
    path.write_text(path.read_text(encoding="utf-8")[:-15], encoding="utf-8")  # the record of b is cut
    VALUE["now"] = 9
    run_jobs("t", jobs, worker, workers=1, folder=tmp_path)
    r = load_rows("t", tmp_path)
    assert r.groupby("job").value.apply(list).to_dict() == {"a": [1, 1], "b": [9, 9]}
