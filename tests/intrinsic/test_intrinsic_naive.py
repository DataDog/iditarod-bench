import numpy as np
import pandas as pd
import pytest

from baselines.intrinsic.naive import (
    majority_predict,
    max_duration_feature_predict,
    max_duration_predict,
    num_errors_feature_predict,
    num_errors_predict,
    num_spans_feature_predict,
    num_spans_predict,
    stratified_random_predict,
)
from iditarod.config import ERROR_TASK_LABELS, LATENCY_BOTTLENECK_LABELS
from iditarod.intrinsic.data import probability_columns

TASK_CLASSES = [ERROR_TASK_LABELS["ep"], LATENCY_BOTTLENECK_LABELS]


@pytest.mark.parametrize("classes", TASK_CLASSES, ids=["ep", "lb"])
def test_intrinsic_naive_priors_random_and_canonical_probability_order(classes):
    labels = [label for i, label in reversed(list(enumerate(classes))) for _ in range(i + 1)]
    train = pd.DataFrame({"trace_id": [f"t{i}" for i in range(len(labels))], "label": labels})
    evaluation = pd.DataFrame({
        "trace_id": ["z", "a", "f", "b", "d", "c"],
        "label": [classes[i % len(classes)] for i in range(6)],
    }, index=[8, 2, 7, 3, 1, 0])
    before = evaluation.copy(deep=True)
    priors = np.arange(1, len(classes) + 1, dtype=float)
    priors /= priors.sum()
    majority = majority_predict(train, evaluation, classes=classes)
    assert majority.columns.tolist() == ["trace_id", *probability_columns(classes)]
    assert majority["trace_id"].tolist() == evaluation["trace_id"].tolist()
    np.testing.assert_array_equal(majority.iloc[:, 1:], np.tile(priors, (6, 1)))
    sampled = stratified_random_predict(train, evaluation, classes=classes)
    indices = [2, 1, 2, 2, 0, 2] if len(classes) == 3 else [1, 1, 1, 1, 0, 1]
    assert sampled.columns.tolist() == majority.columns.tolist()
    assert sampled["trace_id"].tolist() == evaluation["trace_id"].tolist()
    np.testing.assert_array_equal(sampled.iloc[:, 1:], np.eye(len(classes))[indices])
    pd.testing.assert_frame_equal(
        stratified_random_predict(train, evaluation, classes=classes, seed=42), sampled
    )
    assert not stratified_random_predict(train, evaluation, classes=classes, seed=7).equals(sampled)
    pd.testing.assert_frame_equal(evaluation, before)


@pytest.mark.parametrize("classes", TASK_CLASSES, ids=["ep", "lb"])
@pytest.mark.parametrize("predict,feature_predict,feature", [
    (max_duration_predict, max_duration_feature_predict, "duration"),
    (num_spans_predict, num_spans_feature_predict, "spans"),
    (num_errors_predict, num_errors_feature_predict, "errors"),
], ids=["max_duration", "num_spans", "num_errors"])
def test_intrinsic_scalar_naive_raw_and_aggregated_fit_parity(classes, predict, feature_predict, feature):
    train = pd.DataFrame([
        {"trace_id": f"train-{i}-{repeat}", "label": label}
        for i, label in reversed(list(enumerate(classes))) for repeat in range(4)
    ])
    evaluation = pd.DataFrame({"trace_id": [f"eval-{i}" for i in reversed(range(len(classes)))], "label": classes[::-1]})
    all_labels = pd.concat([train, evaluation], ignore_index=True)
    counts = {row.trace_id: 1 + classes.index(row.label) * 6 for row in all_labels.itertuples()}
    traces = pd.DataFrame([
        {"trace_id": tid, "duration": count * 10 if i == 0 else 1,
         "status": "error" if i < count - 1 else "ok"}
        for tid, count in counts.items() for i in range(count)
    ])
    scalars = pd.Series({tid: count * 10 if feature == "duration" else count - (feature == "errors") for tid, count in counts.items()})
    predictions = predict(train, evaluation, traces, classes=classes)
    pd.testing.assert_frame_equal(
        feature_predict(train, evaluation, scalars, classes=classes), predictions
    )
    pd.testing.assert_frame_equal(predict(train, evaluation, traces, classes=classes), predictions)
    assert predictions.columns.tolist() == ["trace_id", *probability_columns(classes)]
    assert predictions["trace_id"].tolist() == evaluation["trace_id"].tolist()
    probabilities = predictions.iloc[:, 1:].to_numpy()
    assert np.isfinite(probabilities).all() and (probabilities >= 0).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    assert probabilities[0].argmax() == len(classes) - 1
    assert probabilities[-1].argmax() == 0


@pytest.mark.parametrize("classes", TASK_CLASSES, ids=["ep", "lb"])
@pytest.mark.parametrize("predict", [majority_predict, stratified_random_predict])
def test_intrinsic_naive_retains_input_validation(classes, predict):
    train = pd.DataFrame({"trace_id": [f"t{i}" for i in range(len(classes))], "label": classes})
    evaluation = train.assign(trace_id=[f"e{i}" for i in range(len(classes))])
    for bad_train, bad_eval, bad_classes, message in [
        (train, evaluation, (classes[0],), "at least two unique"),
        (train, evaluation, (classes[0], classes[0]), "at least two unique"),
        (train.iloc[1:], evaluation, classes, "every task class"),
        (train, evaluation.drop(columns="label"), classes, "missing columns"),
        (train, evaluation.assign(trace_id="duplicate"), classes, "duplicate trace_id"),
        (train, evaluation.assign(label="unknown"), classes, "unknown classes"),
    ]:
        with pytest.raises(ValueError, match=message):
            predict(bad_train, bad_eval, classes=bad_classes)


@pytest.mark.parametrize("predict,traces,message", [
    (max_duration_predict, {"trace_id": ["t0"], "duration": [-1]}, "nonnegative"),
    (max_duration_predict, {"trace_id": ["t0"], "duration": [float("inf")]}, "finite"),
    (num_spans_predict, {"trace_id": [None]}, "missing trace_id"),
    (num_errors_predict, {"trace_id": ["t0"], "status": [None]}, "missing trace_id or status"),
    (num_errors_predict, {"trace_id": ["t0"]}, "missing columns"),
    (num_spans_predict, {"trace_id": ["other"]}, "do not cover train"),
])
def test_intrinsic_scalar_naive_retains_trace_validation(predict, traces, message):
    labels = pd.DataFrame({"trace_id": ["t0", "t1"], "label": LATENCY_BOTTLENECK_LABELS})
    with pytest.raises(ValueError, match=message):
        predict(labels, labels, pd.DataFrame(traces), classes=LATENCY_BOTTLENECK_LABELS)
