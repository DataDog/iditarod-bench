import pandas as pd
import pytest

from iditarod.io import dataset_path

from baselines.config import load_config
from baselines.intrinsic.tasks import resolve_intrinsic_task
from iditarod.config import LATENCY_BOTTLENECK_LABELS, LB_VERSION
from baselines.intrinsic.naive import (
    majority_predict,
    max_duration_feature_predict,
    max_duration_predict,
    num_spans_feature_predict,
    num_spans_predict,
)
from iditarod.intrinsic.latency_bottleneck.data import load_latency_bottleneck_data
from iditarod.intrinsic.latency_bottleneck.eval import ALL_METRICS as LB_METRICS
from iditarod.intrinsic.latency_bottleneck.eval import evaluate_by_source


def test_load_latency_bottleneck_data_combines_requested_sources(monkeypatch, tmp_path) -> None:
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

    data = load_latency_bottleneck_data(
        "lb",
        version=LB_VERSION,
        data_root=tmp_path,
        download=False,
        train_source="datadog",
        test_sources=["datadog", "uber"],
    )

    assert data["train_labels"].to_dict("records") == [
        {"trace_id": "dd-train", "label": "no_bottleneck", "source": "datadog"}
    ]
    assert data["test_labels"]["source"].tolist() == ["datadog", "uber"]
    assert set(data["traces"]["trace_id"]) == {
        "dd-train",
        "dd-test",
        "uber:test",
    }
    assert len(reads) == 5


def test_latency_bottleneck_majority_and_metrics_use_canonical_classes() -> None:
    train_labels = pd.DataFrame(
        {
            "trace_id": ["t1", "t2", "t3"],
            "label": ["no_bottleneck", "no_bottleneck", "has_bottleneck"],
        }
    )
    test_labels = pd.DataFrame(
        {
            "trace_id": ["d1", "d2", "u1", "u2"],
            "label": [
                "no_bottleneck",
                "has_bottleneck",
                "no_bottleneck",
                "has_bottleneck",
            ],
            "source": ["datadog", "datadog", "uber", "uber"],
        }
    )

    predictions = majority_predict(
        train_labels, test_labels, classes=LATENCY_BOTTLENECK_LABELS
    )
    results = evaluate_by_source(predictions, test_labels, "lb")

    assert predictions.columns.tolist() == [
        "trace_id",
        "prob_no_bottleneck",
        "prob_has_bottleneck",
    ]
    assert predictions.iloc[0, 1:].tolist() == [2 / 3, 1 / 3]
    assert results["source"].tolist() == ["datadog", "uber", "all"]
    assert results["n"].tolist() == [2, 2, 4]
    assert results.columns.tolist() == ["source", "n", *LB_METRICS]
    assert results["auprc"].tolist() == [0.5, 0.5, 0.5]
    assert results["auroc"].tolist() == [0.5, 0.5, 0.5]
    assert results["precision"].tolist() == [0.0, 0.0, 0.0]
    assert results["recall"].tolist() == [0.0, 0.0, 0.0]
    assert results["f1"].tolist() == [0.0, 0.0, 0.0]
    assert results["accuracy"].tolist() == [0.5, 0.5, 0.5]
    assert results["balanced_accuracy"].tolist() == [0.5, 0.5, 0.5]


def test_latency_bottleneck_metrics_treat_bottleneck_as_positive() -> None:
    labels = pd.DataFrame(
        {
            "trace_id": ["d1", "d2", "b1", "b2"],
            "label": [
                "no_bottleneck",
                "no_bottleneck",
                "has_bottleneck",
                "has_bottleneck",
            ],
        }
    )
    predictions = pd.DataFrame(
        {
            "trace_id": labels["trace_id"],
            "prob_no_bottleneck": [0.9, 0.4, 0.6, 0.1],
            "prob_has_bottleneck": [0.1, 0.6, 0.4, 0.9],
        }
    )

    result = evaluate_by_source(predictions, labels, "lb").iloc[0]

    assert result["auprc"] == pytest.approx(5 / 6)
    assert result["auroc"] == pytest.approx(0.75)
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert result["f1"] == pytest.approx(0.5)
    assert result["accuracy"] == pytest.approx(0.5)
    assert result["balanced_accuracy"] == pytest.approx(0.5)


def test_max_duration_uses_only_each_traces_longest_span() -> None:
    train_labels = pd.DataFrame(
        {
            "trace_id": ["train-d1", "train-d2", "train-b1", "train-b2"],
            "label": [
                "no_bottleneck",
                "no_bottleneck",
                "has_bottleneck",
                "has_bottleneck",
            ],
        }
    )
    test_labels = pd.DataFrame(
        {
            "trace_id": ["test-short", "test-long"],
            "label": ["no_bottleneck", "has_bottleneck"],
        }
    )
    traces = pd.DataFrame(
        {
            "trace_id": [
                "train-d1",
                "train-d1",
                "train-d2",
                "train-b1",
                "train-b2",
                "test-short",
                "test-short",
                "test-long",
                "test-long",
            ],
            "duration": [10, 5, 20, 100, 200, 15, 14, 150, 1],
        }
    )

    predictions = max_duration_predict(
        train_labels,
        test_labels,
        traces,
        classes=("no_bottleneck", "has_bottleneck"),
    )

    assert predictions.columns.tolist() == [
        "trace_id",
        "prob_no_bottleneck",
        "prob_has_bottleneck",
    ]
    assert predictions.filter(like="prob_").sum(axis=1).tolist() == [1.0, 1.0]
    assert (
        predictions.loc[1, "prob_has_bottleneck"]
        > predictions.loc[0, "prob_has_bottleneck"]
    )


def test_num_spans_uses_only_each_traces_span_count() -> None:
    train_labels = pd.DataFrame(
        {
            "trace_id": ["train-d1", "train-d2", "train-b1", "train-b2"],
            "label": [
                "no_bottleneck",
                "no_bottleneck",
                "has_bottleneck",
                "has_bottleneck",
            ],
        }
    )
    test_labels = pd.DataFrame(
        {
            "trace_id": ["test-small", "test-large"],
            "label": ["no_bottleneck", "has_bottleneck"],
        }
    )
    counts = {
        "train-d1": 2,
        "train-d2": 3,
        "train-b1": 8,
        "train-b2": 10,
        "test-small": 2,
        "test-large": 9,
    }
    traces = pd.DataFrame(
        [
            {"trace_id": trace_id, "span_id": f"{trace_id}-{index}"}
            for trace_id, count in counts.items()
            for index in range(count)
        ]
    )

    predictions = num_spans_predict(
        train_labels,
        test_labels,
        traces,
        classes=("no_bottleneck", "has_bottleneck"),
    )

    assert predictions.filter(like="prob_").sum(axis=1).tolist() == [1.0, 1.0]
    assert (
        predictions.loc[1, "prob_has_bottleneck"]
        > predictions.loc[0, "prob_has_bottleneck"]
    )


def test_preaggregated_scalar_baselines_match_trace_aggregation() -> None:
    train_labels = pd.DataFrame(
        {
            "trace_id": ["d1", "d2", "b1", "b2"],
            "label": [
                "no_bottleneck",
                "no_bottleneck",
                "has_bottleneck",
                "has_bottleneck",
            ],
        }
    )
    eval_labels = pd.DataFrame(
        {
            "trace_id": ["e1", "e2"],
            "label": ["no_bottleneck", "has_bottleneck"],
        }
    )
    durations = pd.Series(
        {"d1": 10, "d2": 20, "b1": 100, "b2": 200, "e1": 15, "e2": 150}
    )
    span_counts = pd.Series({"d1": 2, "d2": 3, "b1": 8, "b2": 10, "e1": 2, "e2": 9})
    traces = pd.DataFrame(
        [
            {
                "trace_id": trace_id,
                "duration": duration if index == 0 else 1,
            }
            for trace_id, count in span_counts.items()
            for index in range(count)
            for duration in [durations[trace_id]]
        ]
    )
    classes = ("no_bottleneck", "has_bottleneck")

    aggregated_duration = max_duration_feature_predict(
        train_labels,
        eval_labels,
        durations,
        classes=classes,
    )
    trace_duration = max_duration_predict(
        train_labels,
        eval_labels,
        traces,
        classes=classes,
    )
    aggregated_count = num_spans_feature_predict(
        train_labels,
        eval_labels,
        span_counts,
        classes=classes,
    )
    trace_count = num_spans_predict(
        train_labels,
        eval_labels,
        traces,
        classes=classes,
    )

    pd.testing.assert_frame_equal(aggregated_duration, trace_duration)
    pd.testing.assert_frame_equal(aggregated_count, trace_count)


def test_latency_bottleneck_configs_and_task_registry() -> None:
    paths = [
        "configs/lb/majority.yaml",
        "configs/lb/stratified_random.yaml",
        "configs/lb/max_duration.yaml",
        "configs/lb/num_spans.yaml",
        "configs/lb/handcrafted.yaml",
        "configs/lb/stv.yaml",
        "configs/lb/scpv.yaml",
        "configs/lb/gcn.yaml",
        "configs/lb/gin.yaml",
        "configs/lb/gatv2.yaml",
        "configs/lb/dagnn.yaml",
        "configs/lb/pace.yaml",
        "configs/lb/dagformer.yaml",
        "configs/lb/san.yaml",
        "configs/lb/graphormer.yaml",
        "configs/lb/gt.yaml",
        "configs/lb/deepset.yaml",
        "configs/lb/set_transformer.yaml",
        "configs/lb/minilm.yaml",
        "configs/lb/minilm_unfrozen.yaml",
        "configs/lb/qwen.yaml",
    ]

    configs = [load_config(path) for path in paths]
    spec = resolve_intrinsic_task("lb")

    assert spec.classes == ("no_bottleneck", "has_bottleneck")
    assert spec.positive_label == "has_bottleneck"
    assert spec.metrics == LB_METRICS
    assert all(config.task == "lb" for config in configs)
    assert all(config.data.version == LB_VERSION for config in configs)
    assert all(config.data.test_sources == ["datadog", "uber"] for config in configs)
    assert all("train-datadog" in config.run_name for config in configs)
    learned = [
        config for config in configs if config.model.architecture == "trace_classifier"
    ]
    assert all(config.trainer.monitor == "val/auprc" for config in learned)
    assert all(config.trainer.max_epochs == 50 for config in learned)
    assert all(config.trainer.patience == 10 for config in learned)
    assert all(config.trainer.min_delta == 0.0 for config in learned)


def _source_frames(data_root) -> dict:
    def uri(source: str, directory: str, filename: str) -> str:
        return dataset_path(
            "lb",
            source,
            directory,
            filename,
            version=LB_VERSION,
            data_root=data_root,
        )

    return {
        uri("datadog", "labels", "train.parquet"): pd.DataFrame(
            {"trace_id": ["dd-train"], "label": ["no_bottleneck"]}
        ),
        uri("datadog", "labels", "test.parquet"): pd.DataFrame(
            {"trace_id": ["dd-test"], "label": ["has_bottleneck"]}
        ),
        uri("uber", "labels", "test.parquet"): pd.DataFrame(
            {"trace_id": ["uber:test"], "label": ["no_bottleneck"]}
        ),
        uri("datadog", "traces", "traces.parquet"): pd.DataFrame(
            {"trace_id": ["dd-train", "dd-test"], "span_id": ["1", "2"]}
        ),
        uri("uber", "traces", "traces.parquet"): pd.DataFrame(
            {"trace_id": ["uber:test"], "span_id": ["3"]}
        ),
    }
