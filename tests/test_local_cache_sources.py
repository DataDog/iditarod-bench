import json
from pathlib import Path

import pandas as pd
import pytest

from baselines.config import TraceEncoderConfig
from baselines.trace_encoder.data.factory import build_trace_dataset
from baselines.tr.datamodule import TRDataModule
from baselines.intrinsic.datamodule import IntrinsicDataModule
from baselines.fd.data.trace_datamodule import FDTraceDataModule
from iditarod.io import data_root_key, dataset_path
from iditarod.intrinsic.error_pattern.data import load_error_task_data


class Tokenizer:
    pad_token, pad_token_id, model_max_length = "pad", 0, 64

    def __call__(self, texts, **kwargs):
        return {
            "input_ids": [[1, 2] for _ in texts],
            "attention_mask": [[1, 1] for _ in texts],
        }


def write(root, task, parts, frame):
    path = dataset_path(task, *parts, data_root=root)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def spans(service, n=15):
    return pd.DataFrame(
        [
            {
                "trace_id": f"t{i}",
                "span_id": f"s{i}",
                "parent_id": "0",
                "start_time": 100_000_000_000,
                "duration": 1_000_000,
                "service": service,
                "operation_name": "op",
                "resource": "res",
                "type": "Type1",
                "span_kind": "server",
                "status": "ok",
                "version": "old",
            }
            for i in range(n)
        ]
    )


def populate(root, task, service):
    traces = spans(service)
    if task == "tr":
        queries = pd.DataFrame(
            {
                "query_id": [f"q{i}" for i in range(9)],
                "nlq": ["find traces"] * 9,
                "taxonomy": ["rum"] * 9,
            }
        )
        qrels = pd.DataFrame(
            {
                "query_id": [f"q{i}" for i in range(9)],
                "trace_id": [f"t{i}" for i in range(9)],
                "relevance": [3] * 9,
            }
        )
        write(root, task, ("corpus", "traces.parquet"), traces)
        write(root, task, ("queries", "queries.parquet"), queries)
        write(root, task, ("qrels", "B1", "train.parquet"), qrels.iloc[:8])
        write(root, task, ("qrels", "B1", "test.parquet"), qrels.iloc[8:])
    elif task == "ep":
        labels = pd.DataFrame(
            {
                "trace_id": [f"t{i}" for i in range(15)],
                "label": ["isolated", "propagated", "no_error"] * 5,
            }
        )
        write(root, task, ("datadog", "traces", "traces.parquet"), traces)
        write(root, task, ("datadog", "labels", "train.parquet"), labels.iloc[:12])
        write(root, task, ("datadog", "labels", "test.parquet"), labels.iloc[12:])
    else:
        labels = pd.DataFrame(
            {
                "instance_id": [f"i{i}" for i in range(10)],
                "label": [0, 1] * 5,
                "service": [f"{service}{i // 2}" for i in range(10)],
                "target_version": ["new"] * 10,
                "t0": [100.0] * 10,
            }
        )
        write(root, task, ("FD-30s", "labels", "train.parquet"), labels.iloc[:8])
        write(root, task, ("FD-30s", "labels", "test.parquet"), labels.iloc[8:])
        write(
            root,
            task,
            ("FD-30s", "time_series", "time_series.parquet"),
            pd.DataFrame({"unused": []}),
        )
        for row in labels.itertuples():
            write(
                root,
                task,
                ("FD-30s", "traces", f"{row.instance_id}.parquet"),
                traces.iloc[:2].assign(service=row.service),
            )


def module(task, root):
    cfg = TraceEncoderConfig(encoder_type="vector", model_name="stv")
    if task == "tr":
        return TRDataModule(
            B=1,
            trace_dataset=build_trace_dataset(cfg),
            query_model_name="mock/model",
            version="0.2.3",
            data_root=root,
            download=False,
        )
    if task == "ep":
        return IntrinsicDataModule(
            task="ep",
            classes=("isolated", "propagated", "no_error"),
            data_loader=load_error_task_data,
            trace_encoder_cfg=cfg,
            version="0.4.0",
            train_source="datadog",
            test_sources=["datadog"],
            val_ratio=0.25,
            data_root=root,
            download=False,
        )
    return FDTraceDataModule(
        subtask="FD-30s",
        trace_encoder_cfg=cfg,
        version="0.7.0",
        val_split="service_disjoint",
        val_ratio=0.25,
        data_root=root,
        download=False,
    )


def paths(task, dm):
    if task == "tr":
        return dm._local_cache_dir(), dm._embedding_cache_root()
    if task == "ep":
        return dm.cache_dir, dm._embedding_cache_root("32-true")
    return dm._store_dir(), dm._embedding_cache_root()


@pytest.mark.parametrize("task", ["tr", "ep", "fd"])
def test_local_roots_isolate_fitted_preprocessing_and_embeddings(
    task, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("baselines.tr.datamodule.resolve_model", lambda name: str(tmp_path))
    monkeypatch.setattr(
        "baselines.tr.datamodule.AutoTokenizer.from_pretrained",
        lambda *a, **kw: Tokenizer(),
    )
    roots = [tmp_path / "source_a", tmp_path / "source_b"]
    modules = []
    states = []
    for root, service in zip(roots, ("service_a", "service_b")):
        populate(root, task, service)
        dm = module(task, root)
        dm.prepare_data()
        dm.setup()
        modules.append(dm)
        cache_dir, _ = paths(task, dm)
        assert (cache_dir / "_COMPLETE").is_file()
        states.append(json.loads((cache_dir / "vocab.json").read_text()))
    assert paths(task, modules[0])[0] != paths(task, modules[1])[0]
    assert paths(task, modules[0])[1] != paths(task, modules[1])[1]
    assert (
        states[0] != states[1]
    ), "The fitted vocabulary must reflect the selected source, not a stale cache"
    if task == "fd":
        assert modules[0]._split_dir() != modules[1]._split_dir()
    # A second worker on the same tree reuses the completed state without source reads.
    reused = module(task, roots[0])
    monkeypatch.setattr(
        pd,
        "read_parquet",
        lambda *a, **kw: pytest.fail("Cache hit read the source again"),
    )
    reused.prepare_data()
    assert paths(task, reused) == paths(task, modules[0])


def test_cache_source_identity_resolves_relative_paths_and_symlinks(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "alias").symlink_to(tmp_path / "data", target_is_directory=True)
    assert (
        data_root_key(None)
        == data_root_key("data")
        == data_root_key(tmp_path / "alias")
    )
    assert data_root_key(tmp_path / "other") != data_root_key(None)
