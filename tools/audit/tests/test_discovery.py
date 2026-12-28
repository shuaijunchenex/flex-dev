"""Exercise recursive P8 discovery against synthetic P9 output only."""
import json

from tools.audit.discovery import discover


def _repeat(job, name, *, quality="ok", exit_code=0):
    rep = job / name
    result = rep / "worker/training/seed1/seed1.jsonl"
    result.parent.mkdir(parents=True)
    result.write_text("{}\n", encoding="utf-8")
    (result.parent / "seed1.resolved.json").write_text("{}", encoding="utf-8")
    summary = dict(kind="flex", repetition=name, warmup=name.startswith("warmup"),
                   exit_code=exit_code, quality=quality)
    report = dict(summary=summary, workload=dict(training_result="training/seed1/seed1.jsonl"), devices={})
    (rep / "record.json").write_text(json.dumps(report), encoding="utf-8")
    return result.parent


def test_one_successful_training_per_job_even_with_energy_warnings(tmp_path):
    job = tmp_path / "job001"
    _repeat(job, "warmup01")
    _repeat(job, "rep01", exit_code=1)
    first = _repeat(job, "rep02", quality="missing_energy")
    _repeat(job, "rep03")
    other = _repeat(tmp_path / "job002", "rep01")
    command = tmp_path / "job003/rep01"
    command.mkdir(parents=True)
    (command / "record.json").write_text('{"summary": {"kind": "command"}}', encoding="utf-8")
    ordinary = tmp_path / "seed1"
    ordinary.mkdir()
    (ordinary / "seed1.jsonl").write_text("{}\n", encoding="utf-8")
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "record.json").write_text("{}", encoding="utf-8")

    jobs, issues = discover(["job001/rep03", "."], tmp_path)
    assert not issues
    assert jobs == dict.fromkeys([first, other, ordinary, legacy])


def test_failed_or_interrupted_repetitions_do_not_make_an_audit_run(tmp_path):
    job = tmp_path / "job001"
    _repeat(job, "rep01")
    (job / "rep01/record.json").rename(job / "rep01/failure.json")
    _repeat(job, "rep02")
    (job / "rep02/record.json").write_text("{", encoding="utf-8")
    snapshot = _repeat(job, "rep03")
    (snapshot / "seed1.jsonl").unlink()
    jobs, issues = discover(["."], tmp_path)
    assert not jobs
    assert [issue[1] for issue in issues] == ["no_records"]


def test_explicit_experiment_and_queue_bypass_repeat_selection(tmp_path):
    job = tmp_path / "job001"
    warmup = _repeat(job, "warmup01")
    first = _repeat(job, "rep99")
    later = _repeat(job, "rep100")
    queue = tmp_path / "queue.csv"
    queue.write_text("result,yaml\nrep100/worker/training/seed1/seed1.jsonl,seed1.yaml\n", encoding="utf-8")
    jobs, issues = discover([".", {"path": str(warmup), "experiment": "seed1.yaml"},
                             {"path": "job001", "queue": "queue.csv"}], tmp_path)
    assert not issues
    assert jobs == {first: None, warmup: tmp_path / "seed1.yaml", later: tmp_path / "seed1.yaml"}
