import pandas as pd
import pytest

from iditarod.io import dataset_path

from baselines.config import Config, DataConfig, ModelConfig, load_config
from baselines.intrinsic.tasks import resolve_intrinsic_task
from iditarod.config import EP_VERSION
from iditarod.intrinsic.error_pattern.data import load_error_task_data
from iditarod.intrinsic.error_pattern.eval import evaluate_by_source


def test_error_pattern_namespace_and_task_binding() -> None:
    from importlib.util import find_spec

    assert find_spec("iditarod.intrinsic.error_pattern") is not None
    assert find_spec("iditarod.intrinsic.error") is None
    assert load_error_task_data.__module__ == "iditarod.intrinsic.error_pattern.data"
    assert resolve_intrinsic_task("ep").data_loader is load_error_task_data


def test_load_error_task_data_defaults_to_datadog(monkeypatch, tmp_path) -> None:
    frames = _source_frames(tmp_path)
    for path, frame in frames.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
    original_read_parquet = pd.read_parquet
    reads = []

    def read_parquet(path: str, columns=None, **kwargs) -> pd.DataFrame:
        reads.append((str(path), columns))
        return original_read_parquet(path, columns=columns, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", read_parquet)

    data = load_error_task_data("ep", load_traces=False, data_root=tmp_path, download=False)

    assert data["train_labels"]["source"].tolist() == ["datadog"]
    assert data["test_labels"]["source"].tolist() == ["datadog"]
    assert len(reads) == 2
    assert all(f"/v{EP_VERSION}/datadog/labels/" in path for path, _ in reads)


def test_load_error_task_data_combines_requested_test_sources(monkeypatch, tmp_path) -> None:
    frames = _source_frames(tmp_path)
    for path, frame in frames.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
    original_read_parquet = pd.read_parquet
    reads = []

    def read_parquet(path: str, columns=None, **kwargs) -> pd.DataFrame:
        reads.append((str(path), columns))
        return original_read_parquet(path, columns=columns, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", read_parquet)

    data = load_error_task_data(
        "ep",
        data_root=tmp_path,
        download=False,        version=EP_VERSION,
        train_source="datadog",
        test_sources=["datadog", "uber"],
    )

    assert data["train_labels"].to_dict("records") == [
        {"trace_id": "dd-train", "label": "isolated", "source": "datadog"}
    ]
    assert data["test_labels"]["source"].tolist() == ["datadog", "uber"]
    assert set(data["traces"]["trace_id"]) == {
        "dd-train",
        "dd-test",
        "uber:test",
    }
    assert len(reads) == 5


def test_load_error_task_labels_skips_trace_files(monkeypatch, tmp_path) -> None:
    frames = _source_frames(tmp_path)
    for path, frame in frames.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
    original_read_parquet = pd.read_parquet
    reads = []

    def read_parquet(path: str, columns=None, **kwargs) -> pd.DataFrame:
        reads.append((str(path), columns))
        return original_read_parquet(path, columns=columns, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", read_parquet)

    data = load_error_task_data(
        "ep",
        data_root=tmp_path,
        download=False,        version=EP_VERSION,
        train_source="uber",
        test_sources=["datadog", "uber"],
        load_traces=False,
    )

    assert set(data) == {"train_labels", "test_labels"}
    assert len(reads) == 3
    assert all("/labels/" in path for path, _ in reads)


def test_evaluate_by_source_includes_pooled_metrics() -> None:
    labels = pd.DataFrame(
        {
            "trace_id": ["d1", "d2", "d3", "u1", "u2", "u3"],
            "label": ["isolated", "propagated", "no_error", "isolated", "propagated", "no_error"],
            "source": ["datadog", "datadog", "datadog", "uber", "uber", "uber"],
        }
    )
    predictions = pd.DataFrame(
        {
            "trace_id": labels["trace_id"],
            "prob_isolated": [0.8, 0.1, 0.1, 0.8, 0.1, 0.1],
            "prob_propagated": [0.1, 0.8, 0.1, 0.1, 0.8, 0.1],
            "prob_no_error": [0.1, 0.1, 0.8, 0.1, 0.1, 0.8],
        }
    )

    results = evaluate_by_source(predictions, labels, "ep")

    assert results["source"].tolist() == ["datadog", "uber", "all"]
    assert results["n"].tolist() == [3, 3, 6]
    assert results["auprc_macro"].tolist() == [1.0, 1.0, 1.0]


def test_intrinsic_run_name_identifies_training_source() -> None:
    config = Config(
        task="ep",
        model=ModelConfig(architecture="majority"),
        data=DataConfig(
            version="0.3.0",
            train_source="uber",
            test_sources=["datadog", "uber"],
        ),
    )

    assert "train-uber" in config.run_name


def test_error_propagation_configs_and_task_registry() -> None:
    paths = [
        "configs/ep/majority.yaml",
        "configs/ep/stratified_random.yaml",
        "configs/ep/num_errors.yaml",
        "configs/ep/handcrafted.yaml",
        "configs/ep/stv.yaml",
        "configs/ep/scpv.yaml",
        "configs/ep/gcn.yaml",
        "configs/ep/gin.yaml",
        "configs/ep/gatv2.yaml",
        "configs/ep/dagnn.yaml",
        "configs/ep/pace.yaml",
        "configs/ep/dagformer.yaml",
        "configs/ep/san.yaml",
        "configs/ep/graphormer.yaml",
        "configs/ep/gt.yaml",
        "configs/ep/minilm.yaml",
        "configs/ep/minilm_unfrozen.yaml",
        "configs/ep/qwen.yaml",
        "configs/ep/qwen_lora.yaml",
    ]

    configs = [load_config(path) for path in paths]
    spec = resolve_intrinsic_task("ep")

    assert spec.classes == ("isolated", "propagated", "no_error")
    assert all(config.task == "ep" for config in configs)
    assert all(config.data.version == EP_VERSION for config in configs)
    assert all(config.data.test_sources == ["datadog", "uber"] for config in configs)
    assert all("train-datadog" in config.run_name for config in configs)
    learned = [
        config for config in configs if config.model.architecture == "trace_classifier"
    ]
    assert all(config.trainer.monitor == "val/auprc_macro" for config in learned)
    assert all(config.trainer.max_epochs == 50 for config in learned)
    assert all(config.trainer.patience == 10 for config in learned)
    assert all(config.trainer.min_delta == 0.0 for config in learned)


def test_data_config_rejects_duplicate_test_sources() -> None:
    with pytest.raises(ValueError, match="must not contain duplicates"):
        DataConfig(train_source="datadog", test_sources=["uber", "uber"])


def _source_frames(data_root) -> dict:
    def uri(source: str, directory: str, filename: str) -> str:
        return dataset_path(
            "ep",
            source,
            directory,
            filename,
            version=EP_VERSION,
            data_root=data_root,
        )

    return {
        uri("datadog", "labels", "train.parquet"): pd.DataFrame(
            {"trace_id": ["dd-train"], "label": ["isolated"]}
        ),
        uri("datadog", "labels", "test.parquet"): pd.DataFrame(
            {"trace_id": ["dd-test"], "label": ["propagated"]}
        ),
        uri("uber", "labels", "train.parquet"): pd.DataFrame(
            {"trace_id": ["uber:train"], "label": ["isolated"]}
        ),
        uri("uber", "labels", "test.parquet"): pd.DataFrame(
            {"trace_id": ["uber:test"], "label": ["propagated"]}
        ),
        uri("datadog", "traces", "traces.parquet"): pd.DataFrame(
            {"trace_id": ["dd-train", "dd-test"], "span_id": ["1", "2"]}
        ),
        uri("uber", "traces", "traces.parquet"): pd.DataFrame(
            {"trace_id": ["uber:test"], "span_id": ["3"]}
        ),
    }
