from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from unittest.mock import patch

import pytest

from baselines.__main__ import build_parser, override_config_from_cli
from baselines.config import load_config, local_results_dir

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [13, 75, 142, 271, 404]
TASK_AXES = [
    ("tr", "1"),
    ("tr", "3"),
    ("fd", "FD-30s"),
    ("fd", "FD-1m"),
    ("fd", "FD-5m"),
    ("fd", "FD-10m"),
    ("ep", None),
    ("lb", None),
]
RECIPES = {
    task: sorted(
        path.relative_to(ROOT) for path in (ROOT / "configs" / task).rglob("*.yaml")
    )
    for task in ("tr", "fd", "ep", "lb")
}


def launcher_args(task, axis=None):
    args = [str(ROOT / "scripts" / f"run_{task}.sh")]
    if task == "tr":
        args += ["--B", axis or "1"]
    elif task == "fd":
        args += ["--subtask", axis or "FD-30s"]
    return args


def run_script(args, cwd=ROOT, **kwargs):
    return subprocess.run(
        args, cwd=cwd, capture_output=True, text=True, timeout=120, **kwargs
    )


@pytest.mark.parametrize("shell", ["bash", "/bin/bash"])
@pytest.mark.parametrize("task,axis", TASK_AXES)
@pytest.mark.parametrize("local", [False, True])
def test_whole_task_dry_run_preserves_every_recipe_and_five_seeds(
    task, axis, local, tmp_path, shell
):
    # A nonexistent interpreter proves dry-run does not even invoke Python.
    env = dict(os.environ, PYTHON="/no interpreter here")
    data_root = str(tmp_path / "manual data 'quoted' $HOME; [x]")
    extra = ["--data-root", data_root, "--offline"] if local else []
    result = run_script(
        [shell, *launcher_args(task, axis), *extra, "--dry-run"], env=env
    )
    assert result.returncode == 0, result.stderr
    commands = [shlex.split(line) for line in result.stdout.splitlines()]
    expected_pairs = [(str(path), seed) for path in RECIPES[task] for seed in SEEDS]
    assert len(commands) == len(expected_pairs)
    parser = build_parser()
    outputs = []
    # All runs in the same minute must still have different output directories.
    with patch("baselines.config.datetime") as clock:
        clock.now.return_value = datetime(2026, 1, 1)
        for (path, seed), command in zip(expected_pairs, commands, strict=True):
            assert command[:4] == [env["PYTHON"], "-m", "baselines", "train"]
            args = parser.parse_args(command[3:])
            assert args.config == path and args.seed == seed
            actual = load_config(args.config)
            expected = load_config(path)
            override_config_from_cli(actual, args)
            expected.seed = seed
            if task == "tr":
                expected.B = int(axis)
                assert "--subtask" not in command
            elif task == "fd":
                expected.subtask = axis
                assert "--B" not in command
            else:
                assert "--B" not in command and "--subtask" not in command
            if local:
                expected.data.data_root = data_root
                expected.data.download = False
            recipe = Path(path).relative_to(Path("configs") / task).with_suffix("")
            suffix = f"{str(recipe).replace('/', '__')}_seed{seed}"
            base = expected.run_name_suffix
            expected.run_name_suffix = f"{base}_{suffix}" if base else suffix
            left, right = asdict(actual), asdict(expected)
            left.pop("run_name")
            right.pop("run_name")
            assert (
                left == right
            )  # Devices, losses, pools, caps and optimizers included.
            output = local_results_dir(actual)
            assert all(len(part.encode()) <= 255 for part in output.parts)
            outputs.append(output)
    assert len(set(outputs)) == len(expected_pairs)
    assert not list(tmp_path.iterdir())


@pytest.fixture
def recording_python(tmp_path):
    """Record argv, not train, to exercise the actual non-dry shell branch."""
    executable = tmp_path / "recording python 'quoted'"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['ARGV_LOG'], 'a') as stream:\n"
        "    stream.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "sys.exit(int(os.environ.get('RECORD_EXIT', '0')))\n"
    )
    executable.chmod(0o755)
    log = tmp_path / "argv.jsonl"
    return dict(os.environ, PYTHON=str(executable), ARGV_LOG=str(log)), log


@pytest.mark.parametrize("shell", ["bash", "/bin/bash"])
@pytest.mark.parametrize("task,axis", TASK_AXES)
@pytest.mark.parametrize("exit_code", [0, 7])
def test_execution_matches_exhaustive_dry_run_and_stops_on_failure(
    task, axis, exit_code, recording_python, shell
):
    env, log = recording_python
    args = [
        shell,
        *launcher_args(task, axis),
        "--offline",
        "--data-root",
        "/tmp/manual data 'quoted' $HOME; [x]",
    ]
    dry = run_script(args + ["--dry-run"], env=env)
    assert dry.returncode == 0, dry.stderr
    assert not log.exists()
    expected = [shlex.split(line)[1:] for line in dry.stdout.splitlines()]
    assert len(expected) == len(RECIPES[task]) * len(SEEDS)
    env["RECORD_EXIT"] = str(exit_code)
    actual = run_script(args, env=env)
    assert actual.returncode == exit_code, actual.stderr
    recorded = [json.loads(line) for line in log.read_text().splitlines()]
    assert recorded == (expected if exit_code == 0 else expected[:1])
    assert actual.stdout == (
        dry.stdout if exit_code == 0 else dry.stdout.splitlines()[0] + "\n"
    )


@pytest.mark.parametrize(
    "task,arguments",
    [
        ("tr", []),
        ("fd", []),
        ("tr", ["--B"]),
        ("fd", ["--subtask"]),
        ("tr", ["--B", ""]),
        ("fd", ["--subtask", ""]),
        ("tr", ["--B", "2"]),
        ("fd", ["--subtask", "invalid-window"]),
        ("tr", ["--B", "1", "--B", "3"]),
        ("fd", ["--subtask", "FD-1m", "--subtask", "FD-5m"]),
        ("tr", ["--B", "--dry-run"]),
        ("fd", ["--subtask", "--offline"]),
        ("tr", ["zeroshot", "configs/tr/zeroshot/bm25.yaml", "1"]),
        ("fd", ["time_series_only", "configs/fd/time_series_only/lightgbm.yaml", "FD-30s"]),
        ("ep", ["configs/ep/handcrafted.yaml"]),
        ("lb", ["configs/lb/handcrafted.yaml"]),
        ("tr", ["--subtask", "FD-1m"]),
        ("fd", ["--B", "1"]),
        ("ep", ["--B", "1"]),
        ("lb", ["--subtask", "FD-1m"]),
    ],
)
def test_invalid_selection_never_invokes_python(task, arguments, recording_python):
    env, log = recording_python
    result = run_script([str(ROOT / "scripts" / f"run_{task}.sh"), *arguments], env=env)
    assert result.returncode == 2
    assert result.stderr and not result.stdout
    assert not log.exists()


@pytest.mark.parametrize("task", RECIPES)
@pytest.mark.parametrize(
    "extra",
    [
        ["--devices", "1"],
        ["--unknown"],
        ["--data-root"],
        ["--data-root", ""],
        ["--data-root", "--offline"],
        ["--help", "--unknown"],
    ],
)
def test_invalid_options_are_preflighted(task, extra, recording_python):
    env, log = recording_python
    result = run_script([*launcher_args(task), *extra], env=env)
    assert result.returncode == 2
    assert result.stderr and not result.stdout
    assert not log.exists()


@pytest.mark.parametrize("task", RECIPES)
@pytest.mark.parametrize("empty_tree", [False, True])
def test_missing_or_empty_recipe_tree_never_executes(
    task, empty_tree, tmp_path, recording_python
):
    env, log = recording_python
    if empty_tree:
        (tmp_path / "configs" / task).mkdir(parents=True)
    result = run_script(launcher_args(task), cwd=tmp_path, env=env)
    assert result.returncode == 2
    assert result.stderr and not result.stdout
    assert not log.exists()


@pytest.mark.parametrize("task", RECIPES)
def test_help_shell_syntax_and_default_interpreter(task):
    script = ROOT / "scripts" / f"run_{task}.sh"
    env = {key: value for key, value in os.environ.items() if key != "PYTHON"}
    for shell in ("bash", "/bin/bash"):
        assert run_script([shell, "-n", str(script)]).returncode == 0
        help_result = run_script([shell, str(script), "--help"])
        assert help_result.returncode == 0
        assert "--dry-run" in help_result.stdout
        result = run_script([shell, *launcher_args(task), "--dry-run"], env=env)
        assert result.returncode == 0, result.stderr
        assert all(
            shlex.split(line)[0] == "python" for line in result.stdout.splitlines()
        )
