import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from iditarod import io


@pytest.mark.parametrize("task", ["tr", "fd", "ep", "lb"])
@pytest.mark.parametrize("download", [False, True])
def test_read_parquet_local_projection_and_offline_missing_file(
    tmp_path, monkeypatch, task, download
):
    def no_network(*args, **kwargs):
        pytest.fail("A local/offline read must not set up remote transport")

    monkeypatch.setattr(io, "_read_remote_parquet", no_network)
    root = tmp_path / "local"
    path = io.dataset_path(task, "fixture.parquet", data_root=root, version="fixture")
    path.parent.mkdir(parents=True)
    frame = pd.DataFrame({"trace_id": ["t1"], "duration": [10]})
    frame.to_parquet(path, index=False)
    before = path.read_bytes()
    loaded = io.read_parquet(
        task,
        "fixture.parquet",
        data_root=root,
        version="fixture",
        download=download,
        columns=["duration"],
    )
    pd.testing.assert_frame_equal(loaded, frame[["duration"]])
    with pytest.raises(FileNotFoundError, match="missing.parquet"):
        io.read_parquet(task, "missing.parquet", data_root=root, download=False)
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == {path: before}


def test_atomic_json_preserves_previous_file_on_serialization_error(tmp_path):
    target = tmp_path / "nested" / "manifest.json"
    io.atomic_json_write(target, {"complete": True})
    previous = target.read_bytes()
    with pytest.raises(TypeError):
        io.atomic_json_write(target, {"invalid": object()})
    assert target.read_bytes() == previous
    assert not list(tmp_path.rglob("*.tmp"))


@pytest.mark.parametrize("parts", [("..",), ("/absolute",), ("a/b",), ("a\\b",), ("",)])
def test_dataset_paths_cannot_escape_data_root(tmp_path, parts):
    with pytest.raises(ValueError, match="components"):
        io.dataset_path("tr", *parts, data_root=tmp_path)


def test_default_data_root_follows_cwd_not_package_location(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = io.dataset_path("tr", "queries", "queries.parquet")
    assert (
        path.resolve()
        == tmp_path / "data/TraceRetrieval/v0.2.3/queries/queries.parquet"
    )
    explicit = io.dataset_path(
        "tr", "queries", "queries.parquet", data_root=tmp_path / "manual"
    )
    assert explicit == tmp_path / "manual/TraceRetrieval/v0.2.3/queries/queries.parquet"


def test_home_alias_uses_same_local_file_and_cache_identity(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))

    def no_remote(*args, **kwargs):
        pytest.fail("A home-directory alias must use the local file, even when online")

    monkeypatch.setattr(io, "_read_remote_parquet", no_remote)
    root = tmp_path / "manual"
    parts = ("FD-30s", "traces", "i1.parquet")
    path = io.dataset_path("fd", *parts, data_root=root)
    path.parent.mkdir(parents=True)
    io.pd.DataFrame({"trace_id": ["t1"], "service": ["local"]}).to_parquet(
        path, index=False
    )
    for alias in ("~/manual", root):
        assert io.dataset_path("fd", *parts, data_root=alias) == path
        assert io.data_root_key(alias) == io.data_root_key(root)
        for download in (False, True):
            frame = io.read_parquet(
                "fd", *parts, data_root=alias, download=download, columns=["trace_id"]
            )
            assert frame.to_dict("list") == {"trace_id": ["t1"]}


def test_versions_and_public_task_prefixes(tmp_path):
    expected = {
        "tr": "TraceRetrieval/v0.2.3",
        "fd": "FaultyDeployment/v0.7.0",
        "ep": "ErrorPattern/v0.4.0",
        "lb": "LatencyBottleneck/v0.2.2",
    }
    for task, prefix in expected.items():
        assert io.dataset_path(task, data_root=tmp_path) == tmp_path / prefix
    assert (
        io.dataset_path("lb", data_root=tmp_path, version="fixture")
        == tmp_path / "LatencyBottleneck/vfixture"
    )
    with pytest.raises(ValueError, match="Unknown public task"):
        io.dataset_path("eo", data_root=tmp_path)
    with pytest.raises(ValueError, match="components"):
        io.dataset_path("tr", data_root=tmp_path, version="../../escape")


def test_symlink_cannot_escape_data_root(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    (root / "TraceRetrieval").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="inside data_root"):
        io.dataset_path("tr", "queries", "queries.parquet", data_root=root)


def test_dataset_api_operates_without_private_collection_or_training_packages(tmp_path):
    script = """
import importlib.abc
import socket
import sys
from pathlib import Path
class BlockedImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        blocked = (
            "boto3", "botocore", "s3fs", "dd_internal_authentication", "datadog_api_client",
            "ray", "mlflow", "torch", "networkx", "baselines", "lightning",
            "pytorch_lightning", "transformers", "peft", "torch_geometric", "iditarod.utils",
            "iditarod.intrinsic.cleaning", "iditarod.intrinsic.latency_bottleneck.labeling",
        )
        if any(fullname == name or fullname.startswith(name + ".") for name in blocked):
            raise AssertionError("Unexpected dependency: " + fullname)
sys.meta_path.insert(0, BlockedImports())
def no_network(*args, **kwargs):
    raise AssertionError("Dataset/evaluation fixture must stay offline")
socket.socket.connect = no_network
import numpy as np
import pandas as pd
from iditarod import io
from iditarod.config import ERROR_TASK_LABELS, LATENCY_BOTTLENECK_LABELS
from iditarod.intrinsic.data import probability_columns
io._read_remote_parquet = no_network
from iditarod.__main__ import main as eval_cli_main
from iditarod.eval import evaluate_predictions
from iditarod.tr.data import load_tr_data
from iditarod.fd.data import load_fd_data, load_instance_traces
from iditarod.intrinsic.error_pattern.data import load_error_task_data
from iditarod.intrinsic.latency_bottleneck.data import load_latency_bottleneck_data
from iditarod.intrinsic.error_pattern.eval import evaluate_by_source as evaluate_ep
from iditarod.intrinsic.latency_bottleneck.eval import evaluate_by_source as evaluate_lb
from iditarod.fd.eval import evaluate as evaluate_fd
from iditarod.tr.eval import evaluate as evaluate_tr

root = Path(sys.argv[1])
def write(task, parts, frame):
    path = io.dataset_path(task, *parts, data_root=root)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)

def inventory():
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}

traces = pd.DataFrame({"trace_id": ["t2", "t1"], "duration": [2, 1]})
queries = pd.DataFrame({"query_id": ["q1"], "nlq": ["query"], "taxonomy": ["rum"]})
qrels = pd.DataFrame({"query_id": ["q1", "q1"], "trace_id": ["t2", "t1"], "relevance": [0, 3]})
for parts, frame in [(("corpus", "traces.parquet"), traces),
                     (("queries", "queries.parquet"), queries),
                     (("qrels", "B1", "train.parquet"), qrels),
                     (("qrels", "B1", "test.parquet"), qrels)]:
    write("tr", parts, frame)
before = inventory()
tr = load_tr_data(B=1, data_root=root, download=False, trace_columns=["trace_id"])
pd.testing.assert_frame_equal(tr["traces"], traces[["trace_id"]])
pd.testing.assert_frame_equal(tr["test_qrels"], qrels)
ranked = qrels[["query_id", "trace_id"]].assign(score=[0.1, 0.9])
assert evaluate_tr(ranked, tr["test_qrels"], tr["queries"]).iloc[0]["ndcg@5"] == 1.0
assert inventory() == before

labels = pd.DataFrame({"instance_id": ["i2", "i1"], "label": [0, 1]})
time_series = pd.DataFrame({"instance_id": ["i2"], "version": ["old"]})
for parts, frame in [(("FD-30s", "labels", "train.parquet"), labels),
                     (("FD-30s", "labels", "test.parquet"), labels),
                     (("FD-30s", "time_series", "time_series.parquet"), time_series),
                     (("FD-30s", "traces", "i2.parquet"), traces)]:
    write("fd", parts, frame)
before = inventory()
fd = load_fd_data("FD-30s", data_root=root, download=False)
pd.testing.assert_frame_equal(fd["test_labels"], labels)
pd.testing.assert_frame_equal(fd["time_series"], time_series)
pd.testing.assert_frame_equal(
    load_instance_traces("FD-30s", "i2", data_root=root, download=False, columns=["trace_id"]),
    traces[["trace_id"]],
)
scores = labels[["instance_id"]].assign(score=[0.1, 0.9])
assert evaluate_fd(scores, fd["test_labels"]).iloc[0]["auroc"] == 1.0
assert inventory() == before

for task, classes, loader, evaluate in [
    ("ep", ERROR_TASK_LABELS["ep"], load_error_task_data, evaluate_ep),
    ("lb", LATENCY_BOTTLENECK_LABELS, load_latency_bottleneck_data, evaluate_lb),
]:
    for source in ("datadog", "uber"):
        frames = []
        for split in ("train", "test"):
            labels = pd.DataFrame({"trace_id": [f"{source}-{split}-{c}" for c in classes], "label": classes})
            write(task, (source, "labels", split + ".parquet"), labels)
            frames.append(labels[["trace_id"]])
        write(task, (source, "traces", "traces.parquet"), pd.concat(frames, ignore_index=True).assign(duration=1))
    before = inventory()
    data = loader(task, data_root=root, download=False, train_source="datadog",
                  test_sources=["datadog", "uber"], trace_columns=["trace_id"])
    assert data["train_labels"]["label"].tolist() == list(classes)
    labels = data["test_labels"]
    assert labels["label"].tolist() == list(classes) * 2
    assert set(labels["trace_id"]) <= set(data["traces"]["trace_id"])
    predictions = pd.DataFrame(np.tile(np.eye(len(classes)), (2, 1)), columns=probability_columns(classes))
    predictions.insert(0, "trace_id", labels["trace_id"])
    result = evaluate(predictions, labels, task)
    assert result["source"].tolist() == ["datadog", "uber", "all"]
    assert result["n"].tolist() == [len(classes), len(classes), 2 * len(classes)]
    assert result["auprc_macro" if task == "ep" else "auprc"].tolist() == [1.0] * 3
    pred_csv = root / f"{task}_preds.csv"
    out_csv = root / f"{task}_metrics.csv"
    predictions.to_csv(pred_csv, index=False)
    eval_cli_main(["eval", "--task", task, "--predictions", str(pred_csv), "--data-root", str(root), "--offline", "--output", str(out_csv)])
    pd.testing.assert_frame_equal(pd.read_csv(out_csv), evaluate_predictions(task, pred_csv, data_root=root, download=False))
    pred_csv.unlink()
    out_csv.unlink()
    assert inventory() == before
assert not any(name == "baselines" or name.startswith("baselines.") for name in sys.modules)
print("credential-free dataset API operations passed")
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, str(tmp_path)],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]),
                 PYTHONDONTWRITEBYTECODE="1"),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "credential-free dataset API operations passed" in result.stdout
