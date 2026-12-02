import ast
import inspect
import os
import re
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path

import pandas as pd
import pytest
import yaml

from baselines.config import load_config
from iditarod import __main__ as eval_cli
from iditarod import io
from iditarod.config import (
    HF_COLLECTION_URL,
    HF_DATASET_REPOS,
    HF_LEADERBOARD_URL,
    ROOT_PARENT,
)

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
DATASETS = README.split("## Benchmark Tasks and Datasets", 1)[1].split("\n## ", 1)[0]
INSTALLATION = README.split("## Installation", 1)[1].split("\n## ", 1)[0]
QUICKSTART = README.split("## Quickstart", 1)[1].split("\n## ", 1)[0]
BASELINES = README.split("## Reproducing Paper Baselines", 1)[1]


def code_blocks(text):
    return re.findall(r"```(bash|python)\n(.*?)```", text, re.DOTALL)


@pytest.fixture
def readme_data(tmp_path, monkeypatch):
    remote = tmp_path / "remote"
    working = tmp_path / "working"
    working.mkdir()
    spans = pd.DataFrame(
        {
            "trace_id": ["t1", "t2"],
            "span_id": ["s1", "s2"],
            "parent_id": [ROOT_PARENT, ROOT_PARENT],
        }
    )

    def write(task, parts, frame):
        path = io.dataset_path(task, *parts, data_root=remote)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)

    write(
        "tr",
        ("queries", "queries.parquet"),
        pd.DataFrame({"query_id": ["q1"], "nlq": ["query"]}),
    )
    write("tr", ("corpus", "traces.parquet"), spans)
    for split in ("train", "test"):
        write(
            "tr",
            ("qrels", "B1", f"{split}.parquet"),
            pd.DataFrame({"query_id": ["q1"], "trace_id": ["t1"], "relevance": [3]}),
        )
        write(
            "fd",
            ("FD-30s", "labels", f"{split}.parquet"),
            pd.DataFrame({"instance_id": ["i1"], "label": [1]}),
        )
        for task, label in (("ep", "isolated"), ("lb", "has_bottleneck")):
            for source in ("datadog", "uber"):
                write(
                    task,
                    (source, "labels", f"{split}.parquet"),
                    pd.DataFrame(
                        {
                            "trace_id": [
                                f"{source}-{split}-0",
                                f"{source}-{split}-1",
                                f"{source}-{split}-2",
                            ],
                            "label": (
                                ["isolated", "propagated", "no_error"]
                                if task == "ep"
                                else [
                                    "no_bottleneck",
                                    "has_bottleneck",
                                    "no_bottleneck",
                                ]
                            ),
                        }
                    ),
                )
    intrinsic_spans = {}
    for source in ("datadog", "uber"):
        source_spans = pd.DataFrame(
            {
                "trace_id": [
                    f"{source}-train-0",
                    f"{source}-train-1",
                    f"{source}-train-2",
                    f"{source}-test-0",
                    f"{source}-test-1",
                    f"{source}-test-2",
                ],
                "span_id": [f"{source}-s{i}" for i in range(6)],
                "parent_id": [ROOT_PARENT] * 6,
            }
        )
        intrinsic_spans[source] = source_spans
        for task in ("ep", "lb"):
            write(task, (source, "traces", "traces.parquet"), source_spans)
    write(
        "fd",
        ("FD-30s", "time_series", "time_series.parquet"),
        pd.DataFrame({"instance_id": ["i1"], "version": ["new"]}),
    )
    write("fd", ("FD-30s", "traces", "i1.parquet"), spans)

    requests = []
    original_read = pd.read_parquet
    roots_by_prefix = {io.hf_dataset_uri(task) + "/": task for task in HF_DATASET_REPOS}

    def read_remote(uri, *, columns=None):
        requests.append((uri, columns))
        for prefix, task in roots_by_prefix.items():
            if uri.startswith(prefix):
                rel = uri[len(prefix) :].split("/")
                local_file = io.dataset_path(task, *rel, data_root=remote)
                return original_read(local_file, engine="pyarrow", columns=columns)
        raise AssertionError(f"Unexpected remote URI: {uri}")

    monkeypatch.setattr(io, "_read_remote_parquet", read_remote)
    monkeypatch.chdir(working)
    return working, spans, intrinsic_spans, requests


def test_readme_quickstart_load_and_evaluate_examples_execute(readme_data):
    working, spans, _, requests = readme_data
    load_section = QUICKSTART.split("### Load data", 1)[1].split(
        "### Evaluate predictions", 1
    )[0]
    assert len(code_blocks(load_section)) == 1
    language, load_code = code_blocks(load_section)[0]
    assert language == "python"
    namespace = {}
    exec(compile(load_code, "README-load", "exec"), namespace)
    assert set(namespace["ep"]) == {"train_labels", "test_labels", "traces"}
    assert set(namespace["lb"]) == {"train_labels", "test_labels", "traces"}
    assert set(namespace["tr"]) == {"queries", "traces", "train_qrels", "test_qrels"}
    assert set(namespace["fd"]) == {"train_labels", "test_labels", "time_series"}
    pd.testing.assert_frame_equal(namespace["spans"], spans)
    assert not list(working.iterdir())
    assert all(uri.startswith("hf://datasets/Datadog/Iditarod-") for uri, _ in requests)

    eval_section = QUICKSTART.split("### Evaluate predictions", 1)[1]
    py_blocks = [c for lang, c in code_blocks(eval_section) if lang == "python"]
    assert len(py_blocks) == 1
    ep_test = namespace["ep"]["test_labels"]
    preds = pd.DataFrame(
        {
            "trace_id": ep_test["trace_id"],
            "prob_isolated": (ep_test["label"] == "isolated").astype(float),
            "prob_propagated": (ep_test["label"] == "propagated").astype(float),
            "prob_no_error": (ep_test["label"] == "no_error").astype(float),
        }
    )
    preds.to_csv(working / "predictions.csv", index=False)
    eval_ns = {}
    exec(compile(py_blocks[0], "README-eval", "exec"), eval_ns)
    assert eval_ns["metrics"]["source"].tolist() == ["datadog", "uber", "all"]
    assert eval_ns["metrics"]["auprc_macro"].tolist() == [1.0, 1.0, 1.0]

    bash_blocks = [c for lang, c in code_blocks(eval_section) if lang == "bash"]
    assert len(bash_blocks) == 1
    cli_lines = [
        shlex.split(line) for line in bash_blocks[0].splitlines() if line.strip()
    ]
    assert len(cli_lines) == 4
    parser = eval_cli.build_parser()
    for tokens in cli_lines:
        assert tokens[0] == "iditarod"
        parsed = parser.parse_args(tokens[1:])
        assert parsed.command == "eval"
        assert parsed.predictions == "predictions.csv"


def test_readme_baseline_commands_and_batch_launchers_are_inspectable(tmp_path):
    commands = [
        shlex.split(line)
        for language, code in code_blocks(BASELINES)
        if language == "bash"
        for line in code.splitlines()
        if line.strip()
    ]
    assert len(commands) == 8
    trains = commands[:4]
    batches = commands[4:]
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")

    expected_recipes = {
        "ep": "configs/ep/gin.yaml",
        "lb": "configs/lb/gin.yaml",
        "tr": "configs/tr/finetune/gin.yaml",
        "fd": "configs/fd/trace_only/gin.yaml",
    }
    for task, train, batch in zip(("ep", "lb", "tr", "fd"), trains, batches):
        assert train[:6] == ["uv", "run", "python", "-m", "baselines", "train"]
        assert batch[:4] == ["uv", "run", "bash", f"scripts/run_{task}.sh"]
        assert "--dry-run" in batch
        recipe = train[train.index("--config") + 1]
        assert recipe == expected_recipes[task]

        native_train = [sys.executable, *train[3:], "--print-config"]
        native_train[native_train.index("--config") + 1] = str(ROOT / recipe)
        result = subprocess.run(
            native_train,
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stderr
        resolved = yaml.safe_load(result.stdout)
        assert resolved["task"] == task and resolved["seed"] == 13
        assert (
            resolved["trace_encoder"]["model_name"]
            == load_config(recipe).trace_encoder.model_name
        )
        if task == "tr":
            assert resolved["B"] == 1
        if task == "fd":
            assert resolved["subtask"] == "FD-30s"
        assert not list(tmp_path.iterdir())

        result = subprocess.run(
            batch[2:],
            cwd=ROOT,
            env=dict(env, PYTHON="/no interpreter for dry-run"),
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0, result.stderr
        assert len(result.stdout.splitlines()) == 5 * len(
            list((ROOT / "configs" / task).rglob("*.yaml"))
        )


def test_readme_documents_actual_default_metrics_artifact(tmp_path):
    from baselines.run_utils import save_metrics

    results = pd.DataFrame({"f1": [0.75], "threshold": [0.5]})
    save_metrics(results, tmp_path)
    artifacts = list(tmp_path.iterdir())
    assert len(artifacts) == 1
    assert f"`{artifacts[0].name}`" in BASELINES
    pd.testing.assert_frame_equal(pd.read_csv(artifacts[0]), results)


def test_readme_assets_links_typography_and_no_internal_leaks():
    assert "\u2014" not in README
    prose = re.sub(r"<[^>]+>", "", re.sub(r"```.*?```", "", README, flags=re.DOTALL))
    assert ";" not in prose.replace("&nbsp;", "")
    assert "\n\n\n" not in README
    forbidden_tokens = (
        "-".join(("iditarod", "iclr", "27")),
        ".".join(("ddbuild", "io")),
        ".".join(("atlassian", "net")),
        "s3://",
    )
    for forbidden in forbidden_tokens:
        assert forbidden not in README
        assert forbidden not in (ROOT / "uv.lock").read_text()
        assert forbidden not in (ROOT / "requirements.txt").read_text()

    for asset_path in re.findall(r'(?:src|srcset)="(assets/[^"]+)"', README):
        assert (ROOT / asset_path).is_file(), asset_path

    allowed_urls = {
        HF_COLLECTION_URL,
        HF_LEADERBOARD_URL,
        *(
            f"https://huggingface.co/datasets/{repo}"
            for repo in HF_DATASET_REPOS.values()
        ),
        "https://www.python.org/downloads/",
        "https://docs.astral.sh/uv/getting-started/installation/",
        "https://lightgbm.readthedocs.io/en/latest/FAQ.html",
        "LICENSE",
    }
    for destination in re.findall(r"\[[^\]]+\]\(([^)]+)\)", README):
        assert destination in allowed_urls, destination
    for destination in re.findall(r'href="([^"]+)"', README):
        assert destination in allowed_urls, destination
    for path in re.findall(r"configs/[a-zA-Z0-9_./-]+\.yaml", README):
        assert (ROOT / path).is_file(), path
    for language, code in code_blocks(README):
        if language == "python":
            compile(code, "README", "exec")
        else:
            result = subprocess.run(
                ["bash", "-n"], input=code, text=True, capture_output=True, timeout=10
            )
            assert result.returncode == 0, result.stderr


def test_readme_package_calls_use_named_valid_arguments():
    calls = []
    for language, code in code_blocks(README):
        if language != "python":
            continue
        tree = ast.parse(code)
        namespace = {}
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                exec(
                    compile(ast.Module(body=[node], type_ignores=[]), "README", "exec"),
                    namespace,
                )
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                continue
            target = namespace.get(node.func.id)
            if not getattr(target, "__module__", "").startswith(
                ("iditarod.", "baselines.")
            ):
                continue
            assert not node.args, f"{node.func.id} requires named README arguments"
            kwargs = {keyword.arg: None for keyword in node.keywords}
            inspect.signature(target).bind(**kwargs)
            calls.append(node.func.id)
    assert set(calls) == {
        "load_tr_data",
        "load_fd_data",
        "load_instance_traces",
        "load_error_task_data",
        "load_latency_bottleneck_data",
        "evaluate_predictions",
    }


def test_readme_install_separates_lightweight_sdk_and_locked_baselines():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert (
        'pip install "git+https://github.com/DataDog/iditarod-bench.git"'
        in INSTALLATION
    )
    assert "uv sync --locked" in INSTALLATION
    assert "`uv sync --locked --group gpu`" in INSTALLATION
    assert project["project"]["requires-python"] == ">=3.12,<3.13"
    assert project["project"]["scripts"] == {"iditarod": "iditarod.__main__:main"}
    core_deps = {
        dep.split(">=")[0].split("==")[0] for dep in project["project"]["dependencies"]
    }
    assert core_deps == {
        "huggingface-hub",
        "numpy",
        "pandas",
        "pyarrow",
        "ranx",
        "scikit-learn",
    }
    assert "torch" not in core_deps
    assert (
        tomllib.loads((ROOT / "uv.lock").read_text())["requires-python"] == "==3.12.*"
    )
    assert project["tool"]["uv"]["package"] is True
    assert project["tool"]["uv"]["default-groups"] == ["baselines", "dev"]
    assert set(project["dependency-groups"]) == {"baselines", "dev", "gpu"}


def test_readme_repository_tree_and_warnings():
    assert re.findall(r"```text\n(.*?)```", BASELINES, re.DOTALL) == [
        ".\n"
        "├── iditarod/   # Dataset loaders, evaluators and CLI\n"
        "├── baselines/  # Reference models, training and prediction\n"
        "├── configs/    # YAML recipes\n"
        "└── scripts/    # Task batch launchers\n"
    ]
    assert "13, 75, 142, 271, 404" in BASELINES
    assert README.count("> [!WARNING]\n> EmbeddingGemma is gated") == 1
    assert README.count("> [!WARNING]\n> On macOS, LightGBM") == 1
