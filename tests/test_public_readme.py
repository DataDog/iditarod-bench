import ast
import inspect
import io as stdlib_io
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from urllib.parse import urlsplit

import pandas as pd
import pytest
import yaml

from baselines.config import load_config
from iditarod import io
from iditarod.config import (
    FD_SUBTASKS,
    INTRINSIC_SOURCES,
    PUBLIC_DATA_BUCKET,
    PUBLIC_DATA_URL,
    ROOT_PARENT,
    TASK_PREFIXES,
)

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
OVERVIEW = README.split("## Overview", 1)[1].split("\n## ", 1)[0]
DATASETS = OVERVIEW.split("### Datasets", 1)[1].split("\n### ", 1)[0]
CODE_AND_RUNS = OVERVIEW.split("### Code and runs", 1)[1].split("\n### ", 1)[0]


def task_section(task):
    return README.split(f"## {task.upper()}: ", 1)[1].split("\n## ", 1)[0]


def code_blocks(text):
    return re.findall(r"```(bash|python)\n(.*?)```", text, re.DOTALL)


@pytest.fixture
def readme_data(tmp_path, monkeypatch):
    remote_parent = tmp_path / "remote"
    remote = remote_parent / PUBLIC_DATA_BUCKET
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
            pd.DataFrame(
                {
                    "query_id": ["q1"],
                    "trace_id": ["t1"],
                    "relevance": [3],
                }
            ),
        )
        write(
            "fd",
            ("FD-30s", "labels", f"{split}.parquet"),
            pd.DataFrame(
                {
                    "instance_id": ["i1"],
                    "label": [1],
                }
            ),
        )
        for task, label in (("ep", "isolated"), ("lb", "has_bottleneck")):
            for source in ("datadog", "uber"):
                write(
                    task,
                    (source, "labels", f"{split}.parquet"),
                    pd.DataFrame({"trace_id": [f"{source}-{split}"], "label": [label]}),
                )
    write(
        "fd",
        ("FD-30s", "time_series", "time_series.parquet"),
        pd.DataFrame(
            {
                "instance_id": ["i1"],
                "version": ["new"],
            }
        ),
    )
    write("fd", ("FD-30s", "traces", "i1.parquet"), spans)

    https_requests, s3_options = [], []

    def anonymous_s3(**kwargs):
        assert kwargs == {"anonymous": True, "region": "us-east-1"}
        s3_options.append(kwargs)
        return io.fs.SubTreeFileSystem(str(remote_parent), io.fs.LocalFileSystem())

    class Response(stdlib_io.BytesIO):
        headers = {}

    def https(request):
        url = request.full_url
        assert url.startswith(PUBLIC_DATA_URL)
        assert request.get_method() == "GET"
        assert not request.headers
        https_requests.append(url)
        return Response((remote / urlsplit(url).path.lstrip("/")).read_bytes())

    # Substitute only HTTP/Arrow transports, preserving pandas' real Parquet decode.
    monkeypatch.setattr(io.fs, "S3FileSystem", anonymous_s3)
    monkeypatch.setattr(pd.io.common, "urlopen", https)
    monkeypatch.chdir(working)
    return working, spans, https_requests, s3_options


@pytest.mark.parametrize("task", ["tr", "fd", "ep", "lb"])
def test_readme_direct_pandas_and_loader_examples(task, readme_data):
    working, spans, https_requests, s3_options = readme_data
    section = (
        task_section(task)
        .split("### Load dataset", 1)[1]
        .split("### Run baselines", 1)[0]
    )
    for _ in range(2):
        namespace = {}
        for language, code in code_blocks(section):
            assert language == "python"  # No shell/download prerequisites.
            exec(compile(code, f"README-{task}", "exec"), namespace)
        data = namespace["data"]
        if task == "tr":
            pd.testing.assert_frame_equal(data["queries"], namespace["queries"])
            pd.testing.assert_frame_equal(data["traces"], spans)
            assert set(data) == {"queries", "traces", "train_qrels", "test_qrels"}
        elif task == "fd":
            pd.testing.assert_frame_equal(data["train_labels"], namespace["labels"])
            pd.testing.assert_frame_equal(
                namespace["spans"], spans[["trace_id", "span_id"]]
            )
            assert set(data) == {"train_labels", "test_labels", "time_series"}
        else:
            pd.testing.assert_frame_equal(
                data["train_labels"].drop(columns="source"), namespace["labels"]
            )
            assert data["test_labels"]["source"].tolist() == ["datadog", "uber"]
            assert set(data) == {"train_labels", "test_labels"}
        assert not list(working.iterdir())  # Repeated reads never persist raw files.
    assert len(https_requests) == 2 and https_requests[0] == https_requests[1]
    assert len(s3_options) == (8 if task in ("tr", "fd") else 6)


def test_readme_describes_repository_independent_file_access():
    message = (
        "Each Parquet file in this tree has a public HTTPS URL and can be read "
        "without cloning this repository or using the `iditarod` package. The "
        "pandas snippet below is only an example:"
    )
    assert README.startswith("# Iditarod\n")
    assert README.count(message) == 4
    assert "# IDITAROD" not in README
    assert "available directly through pandas" not in README


@pytest.mark.parametrize("task", ["tr", "fd", "ep", "lb"])
def test_readme_gin_train_and_whole_task_examples_are_inspectable(task, tmp_path):
    section = task_section(task).split("### Run baselines", 1)[1]
    commands = [
        shlex.split(line)
        for language, code in code_blocks(section)
        if language == "bash"
        for line in code.splitlines()
        if line.strip()
    ]
    assert len(commands) == 2
    train, batch = commands
    assert train[:6] == ["uv", "run", "python", "-m", "baselines", "train"]
    assert batch[:4] == ["uv", "run", "bash", f"scripts/run_{task}.sh"]
    assert "--dry-run" in batch
    recipe = train[train.index("--config") + 1]
    assert (
        recipe
        == {
            "tr": "configs/tr/finetune/gin.yaml",
            "fd": "configs/fd/trace_only/gin.yaml",
            "ep": "configs/ep/gin.yaml",
            "lb": "configs/lb/gin.yaml",
        }[task]
    )
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
    # Parse the real CLI in a temporary cwd. Never sync a user's uv environment.
    native_train = [sys.executable, *train[3:], "--print-config"]
    native_train[native_train.index("--config") + 1] = str(ROOT / recipe)
    result = subprocess.run(
        native_train, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30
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
    for line in result.stdout.splitlines():
        command = shlex.split(line)
        if task == "tr":
            assert command[command.index("--B") + 1] == "1"
        if task == "fd":
            assert command[command.index("--subtask") + 1] == "FD-30s"


def test_readme_documents_actual_default_metrics_artifact(tmp_path):
    from baselines.run_utils import save_metrics

    results = pd.DataFrame({"f1": [0.75], "threshold": [0.5]})
    save_metrics(results, tmp_path)
    artifacts = list(tmp_path.iterdir())
    assert len(artifacts) == 1
    assert f"`{artifacts[0].name}`" in CODE_AND_RUNS
    pd.testing.assert_frame_equal(pd.read_csv(artifacts[0]), results)


def test_readme_links_paths_and_style():
    assert "for review purposes" in DATASETS
    assert PUBLIC_DATA_URL in re.sub(r"\[[^\]]+\]\([^)]+\)", "", DATASETS)
    assert "previews the resolved settings without training" in CODE_AND_RUNS
    assert "prints commands without running them" in CODE_AND_RUNS
    assert re.findall(r"^- \*\*([^*]+):\*\*", CODE_AND_RUNS, re.MULTILINE) == [
        "Recipes", "Batches", "Outputs",
    ]
    assert "13, 75, 142, 271, 404" in CODE_AND_RUNS
    assert "--data-root" not in OVERVIEW and "--offline" not in OVERVIEW
    assert "—" not in README and ";" not in README
    for destination in re.findall(r"\[[^\]]+\]\(([^)]+)\)", README):
        assert destination in {
            PUBLIC_DATA_URL,
            "https://docs.astral.sh/uv/getting-started/installation/",
            "https://lightgbm.readthedocs.io/en/latest/FAQ.html",
        }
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
    }


def test_readme_bucket_overview_contains_only_task_roots_in_reading_order():
    trees = re.findall(r"```text\n(.*?)```", DATASETS, re.DOTALL)
    assert trees == [
        f"{PUBLIC_DATA_BUCKET}/\n"
        f"├── {TASK_PREFIXES['ep'].split('/')[0]}/\n"
        f"├── {TASK_PREFIXES['lb'].split('/')[0]}/\n"
        f"├── {TASK_PREFIXES['tr'].split('/')[0]}/\n"
        f"└── {TASK_PREFIXES['fd'].split('/')[0]}/\n"
    ]
    assert re.findall(r"^## (EP|LB|TR|FD):", README, re.MULTILINE) == [
        "EP", "LB", "TR", "FD",
    ]


def test_readme_repository_tree_explains_packages_before_run_options():
    assert re.findall(r"^### (.+)$", OVERVIEW, re.MULTILINE) == [
        "Datasets", "Code and runs",
    ]
    introduction = README.split("## Installation", 1)[0]
    assert "A benchmark for learning from distributed traces, with four tasks." in introduction
    assert "`iditarod`" not in introduction and "`baselines`" not in introduction
    assert re.findall(r"```text\n(.*?)```", CODE_AND_RUNS, re.DOTALL) == [
        ".\n"
        "├── iditarod/   # Dataset loaders and evaluators\n"
        "├── baselines/  # Reference models, training and prediction\n"
        "├── configs/    # YAML recipes\n"
        "└── scripts/    # Task batch launchers\n"
    ]
    assert CODE_AND_RUNS.index("```text") < CODE_AND_RUNS.index("- **Recipes:**")
    for folder in ("iditarod", "baselines", "configs", "scripts"):
        assert (ROOT / folder).is_dir()


@pytest.mark.parametrize("task", ["ep", "lb", "tr", "fd"])
def test_readme_task_tree_matches_loader_layout(task):
    section = task_section(task)
    data_section = section.split("### Load dataset", 1)[1].split("### Run baselines", 1)[0]
    trees = re.findall(r"```text\n(.*?)```", data_section, re.DOTALL)
    if task in ("ep", "lb"):
        expected = (
            f"{TASK_PREFIXES[task]}/<source>/\n"
            "├── labels/\n"
            "│   ├── train.parquet\n"
            "│   └── test.parquet\n"
            "└── traces/\n"
            "    └── traces.parquet\n"
        )
        for source in INTRINSIC_SOURCES:
            assert f"`{source}`" in data_section
    elif task == "tr":
        expected = (
            f"{TASK_PREFIXES[task]}/\n"
            "├── corpus/\n"
            "│   └── traces.parquet\n"
            "├── queries/\n"
            "│   └── queries.parquet\n"
            "└── qrels/\n"
            "    ├── B1/\n"
            "    │   ├── train.parquet\n"
            "    │   └── test.parquet\n"
            "    └── B3/\n"
            "        ├── train.parquet\n"
            "        └── test.parquet\n"
        )
    else:
        expected = (
            f"{TASK_PREFIXES[task]}/<subtask>/\n"
            "├── labels/\n"
            "│   ├── train.parquet\n"
            "│   └── test.parquet\n"
            "├── time_series/\n"
            "│   └── time_series.parquet\n"
            "└── traces/\n"
            "    └── <instance_id>.parquet\n"
        )
        for subtask in FD_SUBTASKS:
            assert f"`{subtask}`" in data_section
    assert trees == [expected]
    if task in ("tr", "fd"):
        runs = section.split("### Run baselines", 1)[1]
        groups = ("zeroshot", "probing", "finetune") if task == "tr" else (
            "time_series_only", "trace_only", "trace_time_series", "ablations",
        )
        assert f"`configs/{task}/`" in runs
        for group in groups:
            assert f"`{group}`" in runs
            assert (ROOT / "configs" / task / group).is_dir()


def test_readme_install_uses_existing_uv_groups():
    import tomllib

    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    installation = README.split("## Installation", 1)[1].split("\n## ", 1)[0]
    assert code_blocks(installation) == [
        ("bash", "curl -LsSf https://astral.sh/uv/install.sh | sh\n"),
        ("bash", "uv sync --locked\n"),
    ]
    assert "strongly recommend [uv]" in installation
    assert "creates `.venv`" in installation
    assert "installs the project and its locked dependencies" in installation
    assert "`uv run` uses this environment without manual activation" in installation
    assert "`uv sync --locked --group gpu`" in installation
    introduction = README.split("## Installation", 1)[0]
    assert '<p align="center">' in introduction
    assert 'href="https://www.python.org/downloads/"' in introduction
    assert 'src="https://img.shields.io/badge/python-3.12-blue.svg" alt="Python 3.12"' in introduction
    assert project["project"]["requires-python"] == ">=3.12,<3.13"
    assert tomllib.loads((ROOT / "uv.lock").read_text())["requires-python"] == "==3.12.*"
    assert project["tool"]["uv"]["package"] is True
    assert project["tool"]["uv"]["default-groups"] == ["dev"]
    assert (
        "dev" in project["dependency-groups"] and "gpu" in project["dependency-groups"]
    )
    assert (ROOT / "uv.lock").is_file()


def test_readme_openmp_warning_is_scoped_to_fd_baselines():
    installation = README.split("## Installation", 1)[1].split("\n## ", 1)[0]
    assert "LightGBM" not in installation and "OpenMP" not in installation
    assert README.count("> [!WARNING]") == 1
    fd_runs = task_section("fd").split("### Run baselines", 1)[1]
    assert "> [!WARNING]\n> On macOS, LightGBM requires OpenMP (`brew install libomp`)." in fd_runs
    assert "Conflicting OpenMP runtimes can cause crashes" in fd_runs
    assert "https://lightgbm.readthedocs.io/en/latest/FAQ.html" in fd_runs
