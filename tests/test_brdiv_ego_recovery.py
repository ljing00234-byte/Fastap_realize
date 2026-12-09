"""Crash-recovery behavior without importing JAX or opening a GPU context."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


def recovery_namespace():
    """Load the actual filesystem helpers while excluding accelerator imports."""
    namespace = {
        "Path": Path,
        "json": json,
        "utc_now": lambda: "2026-12-09T01:02:03+00:00",
    }
    for relative, names in (
        ("nest_motivation/experiment1.py", {"atomic_bytes", "atomic_json"}),
        ("nest_motivation/brdiv_ego_experiment.py", {"reconcile_resume_history"}),
    ):
        path = ROOT / relative
        parsed = ast.parse(path.read_text(), filename=str(path))
        functions = [node for node in parsed.body
                     if isinstance(node, ast.FunctionDef) and node.name in names]
        assert {node.name for node in functions} == names
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def log_row(step, marker="committed"):
    return (json.dumps({"environment_steps": step, "marker": marker}) + "\n").encode()


def read_steps(path):
    return [json.loads(line)["environment_steps"] for line in path.read_bytes().splitlines()]


def test_resume_archives_partial_line_and_future_validation(tmp_path):
    namespace = recovery_namespace()
    reconcile = namespace["reconcile_resume_history"]
    log = tmp_path / "training.jsonl"
    valid = log_row(10) + log_row(20)
    original = valid + b'{"environment_steps": 3'
    log.write_bytes(original)
    history = tmp_path / "validation.json"
    history_bytes = json.dumps([
        {"environment_steps": 10, "results": [1]},
        {"environment_steps": 20, "results": [2]},
        {"environment_steps": 30, "results": [999]},
    ], indent=2).encode()
    history.write_bytes(history_bytes)

    backup = Path(reconcile(tmp_path, 20))

    assert log.read_bytes() == valid
    assert (backup / "training.jsonl").read_bytes() == original
    assert (backup / "validation.json").read_bytes() == history_bytes
    assert [row["environment_steps"] for row in json.loads(history.read_text())] == [10, 20]
    receipt = json.loads((backup / "recovery.json").read_text())
    assert receipt["checkpoint_steps"] == 20
    assert set(receipt["archived_files"]) == {"training.jsonl", "validation.json"}
    assert reconcile(tmp_path, 20) is None
    assert (backup / "training.jsonl").read_bytes() == original


@pytest.mark.parametrize("abandoned_step", [30, 20, 10])
def test_resume_drops_uncommitted_or_nonmonotonic_suffix(tmp_path, abandoned_step):
    reconcile = recovery_namespace()["reconcile_resume_history"]
    log = tmp_path / "training.jsonl"
    valid = log_row(10) + log_row(20)
    original = valid + log_row(abandoned_step, "abandoned") + log_row(40, "abandoned")
    log.write_bytes(original)

    backup = Path(reconcile(tmp_path, 20))

    assert log.read_bytes() == valid
    assert (backup / "training.jsonl").read_bytes() == original
    # Newly resumed observations follow the committed trajectory, without a
    # spurious 30 -> 20 reversal or a duplicate 20-step observation.
    with log.open("ab") as stream:
        stream.write(log_row(30, "resumed"))
    assert read_steps(log) == [10, 20, 30]


@pytest.mark.parametrize("old_policy", [None, b"previous-checkpoint-policy"])
def test_resume_at_terminal_checkpoint_rebuilds_derived_policy(tmp_path, old_policy):
    namespace = recovery_namespace()
    source = ROOT / "nest_motivation/brdiv_ego_experiment.py"
    parsed = ast.parse(source.read_text(), filename=str(source))
    main = next(node for node in parsed.body
                if isinstance(node, ast.FunctionDef) and node.name == "main")
    resume_blocks = [node for node in main.body if isinstance(node, ast.If)
                     and isinstance(node.test, ast.Attribute) and node.test.attr == "resume"
                     and isinstance(node.test.value, ast.Name) and node.test.value.id == "args"]
    assert len(resume_blocks) == 1
    params = {"weights": [1.25, -3.0]}
    serialize = lambda value: json.dumps(value, sort_keys=True).encode()
    runner_bytes = b"authoritative-final-runner"
    (tmp_path / "runner.msgpack").write_bytes(runner_bytes)
    policy = tmp_path / "ego.msgpack"
    if old_policy is not None:
        policy.write_bytes(old_policy)
    namespace.update(
        args=SimpleNamespace(resume=True),
        runner=SimpleNamespace(update=10, train_state=SimpleNamespace(params=params)),
        config=SimpleNamespace(steps_per_update=2, num_updates=10),
        run_dir=tmp_path,
        jax=SimpleNamespace(device_get=lambda value: value),
        serialization=SimpleNamespace(to_bytes=serialize),
        print=lambda *args, **kwargs: None,
    )

    # Execute the production recovery branch only: a completed runner has no
    # further training updates that could incidentally rewrite ego.msgpack.
    exec(compile(ast.Module(body=resume_blocks, type_ignores=[]), str(source), "exec"), namespace)

    assert policy.read_bytes() == serialize(params)
    assert (tmp_path / "runner.msgpack").read_bytes() == runner_bytes
    backups = list((tmp_path / "resume_recovery").glob("*/ego.msgpack"))
    assert len(backups) == int(old_policy is not None)
    if old_policy is not None:
        assert backups[0].read_bytes() == old_policy
