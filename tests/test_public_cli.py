import os
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from baselines import __main__ as cli
from baselines.config import Config
from iditarod import __main__ as eval_cli
from iditarod import io
from iditarod.config import ERROR_TASK_LABELS, FD_SUBTASKS, LATENCY_BOTTLENECK_LABELS
from iditarod.eval import DEFAULT_FD_THRESHOLD, evaluate_predictions
from iditarod.intrinsic.data import probability_columns

REMOVED_OPTIONS = [
    "--resume",
    "--debug",
    "--max-epochs",
    "--experiment-name",
    "--run-name",
    "--lr",
    "--projection-only-after-epochs",
    "--batch-size",
    "--precision",
    "--devices",
    "--accumulate-grad-batches",
    "--gradient-clip-val",
    "--optimizer",
    "--weight-decay",
    "--beta1",
    "--beta2",
    "--scheduler",
    "--warmup-steps",
    "--min-lr",
    "--factor",
    "--plateau-patience",
    "--data-version",
    "--data-fraction",
    "--dataloader-num-workers",
    "--val-ratio",
    "--train-source",
    "--test-sources",
    "--patience",
    "--min-delta",
    "--architecture",
    "--similarity",
    "--loss",
    "--encoder-type",
    "--encoder-model-name",
    "--token-pool",
    "--max-length",
]


@pytest.mark.parametrize("option", REMOVED_OPTIONS)
def test_removed_cli_options_fail_before_loading_or_training(option, monkeypatch):
    def fail(*args):
        pytest.fail("Unsupported flags must fail before config loading or training")

    monkeypatch.setattr(cli, "load_config", fail)
    monkeypatch.setattr(cli, "run", fail)
    monkeypatch.setattr(
        sys, "argv", ["baselines", "train", "--config", "recipe.yaml", option]
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["--config"],
        ["--config", "one.yaml", "two.yaml"],
        ["--config", "one.yaml", "--config", "two.yaml"],
        ["--config", "one.yaml", "--B", "2"],
        ["--config", "one.yaml", "--B", "1.0"],
        ["--config", "one.yaml", "--seed", "1.5"],
        ["--config", "one.yaml", "--subtask", "invalid-window"],
        ["--config", "one.yaml", "--run-name", "removed"],
    ],
)
def test_cli_requires_exactly_one_yaml_and_valid_scalar_axes(arguments):
    with pytest.raises(SystemExit) as error:
        cli.build_parser().parse_args(["train", *arguments])
    assert error.value.code == 2


def test_cli_retains_only_named_selections_and_scalar_types():
    parser = cli.build_parser()
    train = parser._subparsers._group_actions[0].choices["train"]
    assert set(train._option_string_actions) == {
        "-h",
        "--help",
        "--config",
        "--seed",
        "--B",
        "--subtask",
        "--output-dir",
        "--data-root",
        "--offline",
        "--print-config",
        "--run-name-suffix",
    }
    args = parser.parse_args(
        [
            "train",
            "--config",
            "recipe.yaml",
            "--seed",
            "75",
            "--B",
            "3",
            "--offline",
            "--output-dir",
            "my runs",
            "--data-root",
            "my data",
        ]
    )
    assert args.config == "recipe.yaml"
    assert type(args.seed) is int and args.seed == 75
    assert type(args.B) is int and args.B == 3
    assert args.download is False
    assert args.output_dir == "my runs" and args.data_root == "my data"
    assert train._option_string_actions["--subtask"].choices == tuple(FD_SUBTASKS)


@pytest.mark.parametrize(
    "task,axis", [("tr", ["--B", "3"]), ("fd", ["--subtask", "FD-1m"])]
)
@pytest.mark.parametrize("explicit_name", [None, "fixed-name"])
def test_cli_selections_preserve_yaml_science_and_explicit_names(
    task, axis, explicit_name, monkeypatch
):
    monkeypatch.delenv("IDITAROD_RUN_NAME", raising=False)
    config = Config.from_dict(
        {
            "task": task,
            "run_name": explicit_name,
            "run_name_suffix": "yaml",
            "trainer": {"devices": [0, 1], "max_epochs": 23, "lr": 0.0007},
            "data": {"data_fraction": 0.8},
        }
    )
    before = asdict(config)
    args = cli.build_parser().parse_args(
        [
            "train",
            "--config",
            "recipe.yaml",
            *axis,
            "--seed",
            "75",
            "--data-root",
            "manual",
            "--offline",
            "--output-dir",
            "run",
            "--run-name-suffix",
            "recipe_seed75",
        ]
    )
    cli.override_config_from_cli(config, args)
    expected = before | {
        "seed": 75,
        "output_dir": "run",
        "run_name_suffix": "yaml_recipe_seed75",
        "run_name": config.run_name,
        "data": before["data"] | {"data_root": "manual", "download": False},
        ("B" if task == "tr" else "subtask"): 3 if task == "tr" else "FD-1m",
    }
    assert asdict(config) == expected
    if explicit_name:
        assert config.run_name == explicit_name
    else:
        assert "yaml_recipe_seed75" in config.run_name
        assert config.run_name.startswith("B3_" if task == "tr" else "FD-1m_")


@pytest.mark.parametrize(
    "task,axis",
    [
        ("fd", ["--B", "1"]),
        ("ep", ["--B", "3"]),
        ("tr", ["--subtask", "FD-1m"]),
        ("lb", ["--subtask", "FD-30s"]),
    ],
)
def test_cli_rejects_axes_for_other_tasks(task, axis):
    args = cli.build_parser().parse_args(["train", "--config", "recipe.yaml", *axis])
    with pytest.raises(ValueError, match="requires"):
        cli.override_config_from_cli(Config(task=task), args)


@pytest.mark.parametrize("fails", [False, True])
def test_cli_one_run_propagates_failure_and_cleans_parent_environment(
    tmp_path, monkeypatch, fails
):
    path = tmp_path / "recipe.yaml"
    path.write_text("task: tr\nseed: 13\n")
    for key in ("IDITAROD_RUN_NAME", "IDITAROD_RUN_PID"):
        monkeypatch.delenv(key, raising=False)
    calls = []

    def run(config):
        calls.append(config)
        assert os.environ["IDITAROD_RUN_NAME"] == config.run_name
        os.environ["IDITAROD_RUN_PID"] = str(os.getpid())
        if fails:
            raise RuntimeError("training failed")

    monkeypatch.setattr(cli, "run", run)
    monkeypatch.setattr(sys, "argv", ["baselines", "train", "--config", str(path)])
    if fails:
        with pytest.raises(RuntimeError, match="training failed"):
            cli.main()
    else:
        cli.main()
    assert len(calls) == 1
    assert (
        "IDITAROD_RUN_NAME" not in os.environ and "IDITAROD_RUN_PID" not in os.environ
    )


def test_print_config_does_not_train_write_or_mutate_run_environment(
    tmp_path, monkeypatch, capsys
):
    path = tmp_path / "recipe.yaml"
    path.write_text("task: fd\nseed: 13\ntrainer:\n  max_epochs: 23\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        cli, "run", lambda config: pytest.fail("Training on print-config")
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "baselines",
            "train",
            "--config",
            str(path),
            "--seed",
            "75",
            "--subtask",
            "FD-30s",
            "--offline",
            "--print-config",
        ],
    )
    before = dict(os.environ)
    cli.main()
    config = yaml.safe_load(capsys.readouterr().out)
    assert config["seed"] == 75 and config["subtask"] == "FD-30s"
    assert (
        config["trainer"]["max_epochs"] == 23 and config["trainer"]["batch_size"] == 32
    )
    assert config["data"]["download"] is False
    assert dict(os.environ) == before
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "task,runner",
    [
        ("tr", "run_tr"),
        ("fd", "run_fd"),
        ("ep", "run_intrinsic"),
        ("lb", "run_intrinsic"),
    ],
)
def test_cli_dispatch_seeds_workers_before_task_run(task, runner, monkeypatch):
    calls = []
    config = Config(task=task, seed=75)

    def run(config):
        calls.append(("run", config))
        return {"score": 1.0}

    monkeypatch.setattr(
        cli,
        "L",
        SimpleNamespace(
            seed_everything=lambda seed, **kwargs: calls.append((seed, kwargs)),
        ),
    )
    monkeypatch.setattr(cli, runner, run)
    assert cli.run(config) == {"score": 1.0}
    assert calls == [(75, {"workers": True}), ("run", config)]


@pytest.mark.parametrize("workspace", [None, ":16:8"])
def test_cli_eager_imports_preserve_cublas_setup_and_lazy_lightgbm(tmp_path, workspace):
    import subprocess

    script = """
import importlib.abc
import os
import socket
import sys

seen = []
class CheckImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch':
            assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == sys.argv[1]
            seen.append(fullname)
        if fullname == 'lightgbm' or fullname.startswith('lightgbm.'):
            raise AssertionError('LightGBM must remain lazy')
sys.meta_path.insert(0, CheckImports())
def no_network(*args, **kwargs):
    raise AssertionError('Unexpected network access')
socket.socket.connect = no_network

from baselines import __main__ as cli
from baselines import run_utils
assert seen == ['torch']
assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == sys.argv[1]
assert cli.L is sys.modules['lightning']
assert cli.asdict is sys.modules['dataclasses'].asdict
assert cli.run_tr is sys.modules['baselines.tr.train'].run
assert cli.run_fd is sys.modules['baselines.fd.train'].run
assert cli.run_intrinsic is sys.modules['baselines.intrinsic.train'].run
assert not hasattr(run_utils, 'AutoConfig')  # Resolution no longer probes HF configs.
assert 'lightgbm' not in sys.modules
print('eager imports and cuBLAS setup passed')
"""
    env = dict(
        os.environ,
        PYTHONPATH=str(Path(__file__).resolve().parents[1]),
        PYTHONDONTWRITEBYTECODE="1",
    )
    if workspace is None:
        env.pop("CUBLAS_WORKSPACE_CONFIG", None)
    else:
        env["CUBLAS_WORKSPACE_CONFIG"] = workspace
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, workspace or ":4096:8"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "eager imports and cuBLAS setup passed" in result.stdout


def test_cli_training_failure_exits_nonzero(tmp_path):
    import subprocess

    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("task: tr\nseed: 13\n")
    driver = tmp_path / "failure.py"
    driver.write_text(
        "import sys\nfrom types import SimpleNamespace\n"
        "def fail(config):\n    raise RuntimeError('fixture training failure')\n"
        "sys.modules['baselines.tr.train'] = SimpleNamespace(run=fail)\n"
        "from baselines.__main__ import main\nmain()\n"
    )
    result = subprocess.run(
        [sys.executable, str(driver), "train", "--config", str(recipe)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1])),
    )
    assert result.returncode != 0
    assert "fixture training failure" in result.stderr


@pytest.mark.parametrize(
    "bad_args,match",
    [
        (["--task", "tr", "--predictions", "p.csv"], "--B is required"),
        (["--task", "fd", "--predictions", "p.csv"], "--subtask is required"),
        (["--task", "ep", "--B", "1", "--predictions", "p.csv"], "--B requires"),
        (
            ["--task", "lb", "--subtask", "FD-30s", "--predictions", "p.csv"],
            "--subtask requires",
        ),
        (
            [
                "--task",
                "tr",
                "--B",
                "1",
                "--sources",
                "datadog",
                "--predictions",
                "p.csv",
            ],
            "--sources requires",
        ),
        (
            [
                "--task",
                "ep",
                "--sources",
                "datadog",
                "datadog",
                "--predictions",
                "p.csv",
            ],
            "duplicates",
        ),
        (
            ["--task", "ep", "--threshold", "0.5", "--predictions", "p.csv"],
            "--threshold requires",
        ),
        (
            [
                "--task",
                "fd",
                "--subtask",
                "FD-30s",
                "--threshold",
                "nan",
                "--predictions",
                "p.csv",
            ],
            "finite",
        ),
    ],
)
def test_iditarod_eval_cli_rejects_invalid_task_options_before_io(
    monkeypatch, bad_args, match
):
    monkeypatch.setattr(
        io, "_read_remote_parquet", lambda *a, **k: pytest.fail("Reached remote I/O")
    )
    with pytest.raises(ValueError, match=match):
        eval_cli.main(["eval", *bad_args])


@pytest.mark.parametrize("ext", [".csv", ".parquet"])
def test_iditarod_eval_cli_evaluates_all_four_tasks_without_loading_traces(
    tmp_path, monkeypatch, capsys, ext
):
    monkeypatch.setattr(
        io, "_read_remote_parquet", lambda *a, **k: pytest.fail("Reached remote I/O")
    )
    root = tmp_path / "data"

    def write_gt(task, parts, frame):
        path = io.dataset_path(task, *parts, data_root=root)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)

    # Numeric-looking IDs verify CSV reading preserves exact string IDs (leading zeros included).
    for task, classes in (
        ("ep", ERROR_TASK_LABELS["ep"]),
        ("lb", LATENCY_BOTTLENECK_LABELS),
    ):
        all_rows = []
        for idx, source in enumerate(("datadog", "uber")):
            ids = [f"00{idx}{j}" for j in range(len(classes))]
            write_gt(
                task,
                (source, "labels", "test.parquet"),
                pd.DataFrame({"trace_id": ids, "label": list(classes)}),
            )
            probs = pd.DataFrame(
                np.eye(len(classes)), columns=probability_columns(classes)
            )
            probs.insert(0, "trace_id", ids)
            all_rows.append(probs)
        preds = pd.concat(all_rows, ignore_index=True)
        pred_file = tmp_path / f"{task}_preds{ext}"
        out_file = tmp_path / f"{task}_out{ext}"
        if ext == ".csv":
            preds.to_csv(pred_file, index=False)
        else:
            preds.to_parquet(pred_file, index=False)
        eval_cli.main(
            [
                "eval",
                "--task",
                task,
                "--predictions",
                str(pred_file),
                "--data-root",
                str(root),
                "--offline",
                "--output",
                str(out_file),
            ]
        )
        saved = pd.read_csv(out_file) if ext == ".csv" else pd.read_parquet(out_file)
        assert saved["source"].tolist() == ["datadog", "uber", "all"]
        assert saved["auprc_macro" if task == "ep" else "auprc"].tolist() == [1.0] * 3

        # Single-source evaluation with --sources datadog.
        dd_preds = all_rows[0]
        dd_file = tmp_path / f"{task}_dd{ext}"
        if ext == ".csv":
            dd_preds.to_csv(dd_file, index=False)
        else:
            dd_preds.to_parquet(dd_file, index=False)
        single = evaluate_predictions(
            task, dd_file, sources=["datadog"], data_root=root, download=False
        )
        assert single["source"].tolist() == ["datadog", "all"]

    # TR evaluation loads only queries and test qrels (no corpus/traces.parquet).
    write_gt(
        "tr",
        ("queries", "queries.parquet"),
        pd.DataFrame({"query_id": ["001"], "nlq": ["q"], "taxonomy": ["rum"]}),
    )
    write_gt(
        "tr",
        ("qrels", "B1", "test.parquet"),
        pd.DataFrame(
            {
                "query_id": ["001", "001"],
                "trace_id": ["010", "020"],
                "relevance": [3, 0],
            }
        ),
    )
    tr_preds = pd.DataFrame(
        {"query_id": ["001", "001"], "trace_id": ["010", "020"], "score": [0.9, 0.1]}
    )
    tr_file = tmp_path / f"tr_preds{ext}"
    if ext == ".csv":
        tr_preds.to_csv(tr_file, index=False)
    else:
        tr_preds.to_parquet(tr_file, index=False)
    eval_cli.main(
        [
            "eval",
            "--task",
            "tr",
            "--B",
            "1",
            "--predictions",
            str(tr_file),
            "--data-root",
            str(root),
            "--offline",
        ]
    )
    assert (
        evaluate_predictions("tr", tr_file, B=1, data_root=root, download=False).iloc[
            0
        ]["ndcg@5"]
        == 1.0
    )

    # FD evaluation defaults threshold to 0.5 (never tuning on test labels) and accepts --threshold.
    write_gt(
        "fd",
        ("FD-30s", "labels", "test.parquet"),
        pd.DataFrame({"instance_id": ["001", "002"], "label": [0, 1]}),
    )
    fd_preds = pd.DataFrame({"instance_id": ["001", "002"], "score": [0.25, 0.30]})
    fd_file = tmp_path / f"fd_preds{ext}"
    if ext == ".csv":
        fd_preds.to_csv(fd_file, index=False)
    else:
        fd_preds.to_parquet(fd_file, index=False)
    default_fd = evaluate_predictions(
        "fd", fd_file, subtask="FD-30s", data_root=root, download=False
    )
    assert default_fd.iloc[0]["threshold"] == DEFAULT_FD_THRESHOLD == 0.5
    assert default_fd.iloc[0]["f1"] == 0.0
    assert default_fd.iloc[0]["auprc"] == 1.0
    tuned_fd = evaluate_predictions(
        "fd",
        fd_file,
        subtask="FD-30s",
        threshold=0.28,
        data_root=root,
        download=False,
    )
    assert tuned_fd.iloc[0]["threshold"] == 0.28
    assert tuned_fd.iloc[0]["f1"] == 1.0
    assert "Results:" in capsys.readouterr().out


def test_iditarod_eval_lb_single_score_and_extra_columns(tmp_path, monkeypatch):
    monkeypatch.setattr(
        io, "_read_remote_parquet", lambda *a, **k: pytest.fail("Reached remote I/O")
    )
    root = tmp_path / "data"
    for source, ids in (("datadog", ["d0", "d1"]), ("uber", ["u0", "u1"])):
        path = io.dataset_path("lb", source, "labels", "test.parquet", data_root=root)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {"trace_id": ids, "label": ["no_bottleneck", "has_bottleneck"]}
        ).to_parquet(path, index=False)

    score_csv = tmp_path / "lb_score.csv"
    pd.DataFrame(
        {
            "trace_id": ["d0", "d1", "u0", "u1"],
            "source": ["datadog", "datadog", "uber", "uber"],
            "score": [0.1, 0.9, 0.2, 0.8],
        }
    ).to_csv(score_csv, index=False)
    two_col_csv = tmp_path / "lb_probs.csv"
    pd.DataFrame(
        {
            "trace_id": ["d0", "d1", "u0", "u1"],
            "prob_no_bottleneck": [0.9, 0.1, 0.8, 0.2],
            "prob_has_bottleneck": [0.1, 0.9, 0.2, 0.8],
        }
    ).to_csv(two_col_csv, index=False)

    from_score = evaluate_predictions("lb", score_csv, data_root=root, download=False)
    from_probs = evaluate_predictions("lb", two_col_csv, data_root=root, download=False)
    pd.testing.assert_frame_equal(from_score, from_probs)

    bad_score = pd.DataFrame(
        {"trace_id": ["d0", "d1", "u0", "u1"], "score": [-0.1, 0.9, 0.2, 0.8]}
    )
    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        evaluate_predictions("lb", bad_score, data_root=root, download=False)


def test_iditarod_eval_partial_coverage_warns_by_default_and_fails_with_strict_and_exports_json(
    tmp_path, monkeypatch, capsys
):
    import json

    monkeypatch.setattr(
        io, "_read_remote_parquet", lambda *a, **k: pytest.fail("Reached remote I/O")
    )
    root = tmp_path / "data"

    def write_gt(task, parts, frame):
        path = io.dataset_path(task, *parts, data_root=root)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)

    # LB: predict only datadog traces while leaving uber missing (without --sources datadog).
    write_gt(
        "lb",
        ("datadog", "labels", "test.parquet"),
        pd.DataFrame(
            {"trace_id": ["d0", "d1"], "label": ["no_bottleneck", "has_bottleneck"]}
        ),
    )
    write_gt(
        "lb",
        ("uber", "labels", "test.parquet"),
        pd.DataFrame(
            {"trace_id": ["u0", "u1"], "label": ["no_bottleneck", "has_bottleneck"]}
        ),
    )
    lb_partial = tmp_path / "lb_partial.csv"
    pd.DataFrame({"trace_id": ["d0", "d1", "extra"], "score": [0.1, 0.9, 0.5]}).to_csv(
        lb_partial, index=False
    )
    lb_json = tmp_path / "lb_report.json"
    eval_cli.main(
        [
            "eval",
            "--task",
            "lb",
            "--predictions",
            str(lb_partial),
            "--data-root",
            str(root),
            "--offline",
            "--json",
            "--output",
            str(lb_json),
        ]
    )
    captured = capsys.readouterr()
    assert "[WARNING] Incomplete test coverage for lb" in captured.err
    assert "missing 2/4 test traces" in captured.err
    assert "ignoring 1 extra row(s)" in captured.err
    payload = json.loads(captured.out)
    assert payload == json.loads(lb_json.read_text())
    assert payload["complete"] is False
    assert payload["expected_rows"] == 4
    assert payload["evaluated_rows"] == 2
    assert payload["missing_rows"] == 2
    assert payload["extra_rows"] == 1

    with pytest.raises(ValueError, match="Incomplete test coverage for lb"):
        eval_cli.main(
            [
                "eval",
                "--task",
                "lb",
                "--predictions",
                str(lb_partial),
                "--data-root",
                str(root),
                "--offline",
                "--strict",
            ]
        )

    # TR: every query_id is present, but one candidate (query_id, trace_id) pair is omitted.
    write_gt(
        "tr",
        ("queries", "queries.parquet"),
        pd.DataFrame({"query_id": ["q1"], "nlq": ["q"], "taxonomy": ["rum"]}),
    )
    write_gt(
        "tr",
        ("qrels", "B1", "test.parquet"),
        pd.DataFrame(
            {
                "query_id": ["q1", "q1", "q1"],
                "trace_id": ["t1", "t2", "t3"],
                "relevance": [3, 0, 0],
            }
        ),
    )
    tr_partial = tmp_path / "tr_partial.csv"
    pd.DataFrame(
        {"query_id": ["q1", "q1"], "trace_id": ["t1", "t2"], "score": [0.9, 0.1]}
    ).to_csv(tr_partial, index=False)
    capsys.readouterr()
    eval_cli.main(
        [
            "eval",
            "--task",
            "tr",
            "--B",
            "1",
            "--predictions",
            str(tr_partial),
            "--data-root",
            str(root),
            "--offline",
        ]
    )
    tr_err = capsys.readouterr().err
    assert "missing 1/3 test qrel (query_id, trace_id) pairs" in tr_err
    with pytest.raises(ValueError, match="missing 1/3 test qrel"):
        eval_cli.main(
            [
                "eval",
                "--task",
                "tr",
                "--B",
                "1",
                "--predictions",
                str(tr_partial),
                "--data-root",
                str(root),
                "--offline",
                "--strict",
            ]
        )

    # FD: partial test instances warn by default and fail under --strict.
    write_gt(
        "fd",
        ("FD-30s", "labels", "test.parquet"),
        pd.DataFrame({"instance_id": ["i1", "i2", "i3"], "label": [0, 1, 0]}),
    )
    fd_partial = tmp_path / "fd_partial.csv"
    pd.DataFrame({"instance_id": ["i1", "i2"], "score": [0.1, 0.9]}).to_csv(
        fd_partial, index=False
    )
    capsys.readouterr()
    eval_cli.main(
        [
            "eval",
            "--task",
            "fd",
            "--subtask",
            "FD-30s",
            "--predictions",
            str(fd_partial),
            "--data-root",
            str(root),
            "--offline",
        ]
    )
    assert "missing 1/3 test instances" in capsys.readouterr().err
    with pytest.raises(ValueError, match="missing 1/3 test instances"):
        eval_cli.main(
            [
                "eval",
                "--task",
                "fd",
                "--subtask",
                "FD-30s",
                "--predictions",
                str(fd_partial),
                "--data-root",
                str(root),
                "--offline",
                "--strict",
            ]
        )


def test_iditarod_eval_partial_intrinsic_handles_absent_classes_and_color_env(
    tmp_path, monkeypatch, capsys
):
    import json

    monkeypatch.setattr(
        io, "_read_remote_parquet", lambda *a, **k: pytest.fail("Reached remote I/O")
    )
    root = tmp_path / "data"

    def write_gt(task, parts, frame):
        path = io.dataset_path(task, *parts, data_root=root)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)

    # Single-trace LB partial prediction: only one class is present in covered labels.
    write_gt(
        "lb",
        ("datadog", "labels", "test.parquet"),
        pd.DataFrame(
            {"trace_id": ["d0", "d1"], "label": ["no_bottleneck", "has_bottleneck"]}
        ),
    )
    write_gt(
        "lb",
        ("uber", "labels", "test.parquet"),
        pd.DataFrame(
            {"trace_id": ["u0", "u1"], "label": ["no_bottleneck", "has_bottleneck"]}
        ),
    )
    one_lb = tmp_path / "one_lb.csv"
    pd.DataFrame({"trace_id": ["d0"], "score": [0.1]}).to_csv(one_lb, index=False)
    lb_json = tmp_path / "one_lb.json"

    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.delenv("NO_COLOR", raising=False)
    eval_cli.main(
        [
            "eval",
            "--task",
            "lb",
            "--predictions",
            str(one_lb),
            "--data-root",
            str(root),
            "--offline",
            "--output",
            str(lb_json),
        ]
    )
    captured = capsys.readouterr()
    assert "\033[1;31m" in captured.err
    assert "====" in captured.out
    payload = json.loads(lb_json.read_text())
    assert payload["complete"] is False
    assert payload["evaluated_rows"] == 1
    assert payload["metrics"][0]["auroc"] is None
    assert payload["metrics"][0]["auprc"] is None
    assert payload["metrics"][0]["balanced_accuracy"] is None
    assert payload["metrics"][0]["accuracy"] == 1.0

    # NO_COLOR suppresses ANSI escape sequences even when FORCE_COLOR is set.
    monkeypatch.setenv("NO_COLOR", "1")
    eval_cli.main(
        [
            "eval",
            "--task",
            "lb",
            "--predictions",
            str(one_lb),
            "--data-root",
            str(root),
            "--offline",
        ]
    )
    assert "\033[1;31m" not in capsys.readouterr().err

    # Multi-source EP partial prediction: datadog has all 3 classes, uber has 1 trace (1 class).
    write_gt(
        "ep",
        ("datadog", "labels", "test.parquet"),
        pd.DataFrame(
            {
                "trace_id": ["d0", "d1", "d2"],
                "label": ["isolated", "propagated", "no_error"],
            }
        ),
    )
    write_gt(
        "ep",
        ("uber", "labels", "test.parquet"),
        pd.DataFrame(
            {
                "trace_id": ["u0", "u1", "u2"],
                "label": ["isolated", "propagated", "no_error"],
            }
        ),
    )
    ep_partial = tmp_path / "ep_partial.csv"
    pd.DataFrame(
        {
            "trace_id": ["d0", "d1", "d2", "u0"],
            "prob_isolated": [0.9, 0.05, 0.05, 0.8],
            "prob_propagated": [0.05, 0.9, 0.05, 0.1],
            "prob_no_error": [0.05, 0.05, 0.9, 0.1],
        }
    ).to_csv(ep_partial, index=False)
    ep_metrics = evaluate_predictions("ep", ep_partial, data_root=root, download=False)
    dd_row = ep_metrics.loc[ep_metrics["source"].eq("datadog")].iloc[0]
    uber_row = ep_metrics.loc[ep_metrics["source"].eq("uber")].iloc[0]
    all_row = ep_metrics.loc[ep_metrics["source"].eq("all")].iloc[0]
    assert dd_row["auprc_macro"] == 1.0
    assert np.isnan(uber_row["auprc_macro"])
    assert np.isnan(uber_row["auroc_macro"])
    assert uber_row["accuracy_micro"] == 1.0
    assert all_row["auprc_macro"] == 1.0
