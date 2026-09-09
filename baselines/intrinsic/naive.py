import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from iditarod.intrinsic.data import probability_columns

logger = logging.getLogger(__name__)


def majority_predict(
    train_labels: pd.DataFrame,
    eval_labels: pd.DataFrame,
    *,
    classes: tuple[str, ...],
) -> pd.DataFrame:
    """Predict the train class-prior distribution for every evaluation trace."""
    _validate_inputs(train_labels, eval_labels, classes)
    priors = (
        train_labels["label"]
        .value_counts(normalize=True)
        .reindex(classes, fill_value=0.0)
        .to_numpy(dtype=float)
    )
    probabilities = np.broadcast_to(priors, (len(eval_labels), len(classes)))
    return _prediction_frame(eval_labels, probabilities, classes)


def stratified_random_predict(
    train_labels: pd.DataFrame,
    eval_labels: pd.DataFrame,
    *,
    classes: tuple[str, ...],
    seed: int = 42,
) -> pd.DataFrame:
    """Sample one-hot predictions from the empirical train class distribution."""
    _validate_inputs(train_labels, eval_labels, classes)
    priors = (
        train_labels["label"]
        .value_counts(normalize=True)
        .reindex(classes, fill_value=0.0)
        .to_numpy(dtype=float)
    )
    sampled = np.random.default_rng(seed).choice(
        len(classes), size=len(eval_labels), p=priors
    )
    probabilities = np.eye(len(classes), dtype=float)[sampled]
    return _prediction_frame(eval_labels, probabilities, classes)


def max_duration_predict(
    train_labels: pd.DataFrame,
    eval_labels: pd.DataFrame,
    traces: pd.DataFrame,
    *,
    classes: tuple[str, ...],
) -> pd.DataFrame:
    """Fit a one-feature classifier on each trace's maximum span duration.

    Canonical span ``duration`` is ``span.end - span.start``. The log transform
    only rescales this heavy-tailed feature; no other trace information is used.
    """
    max_durations = _max_duration_by_trace(traces)
    predictions = max_duration_feature_predict(
        train_labels,
        eval_labels,
        max_durations,
        classes=classes,
    )
    train_features = _duration_features(train_labels, max_durations, "train")
    logger.info(
        "Max-duration baseline fitted on %d traces (duration min/median/max: %.0f/%.0f/%.0f)",
        len(train_features),
        float(np.expm1(train_features.min())),
        float(np.expm1(np.median(train_features))),
        float(np.expm1(train_features.max())),
    )
    return predictions


def max_duration_feature_predict(
    train_labels: pd.DataFrame,
    eval_labels: pd.DataFrame,
    max_durations: pd.Series,
    *,
    classes: tuple[str, ...],
) -> pd.DataFrame:
    """Fit the max-duration baseline from pre-aggregated trace scalars."""
    train_features = _duration_features(train_labels, max_durations, "train")
    eval_features = _duration_features(eval_labels, max_durations, "eval")
    return _one_feature_predict(
        train_labels,
        eval_labels,
        train_features,
        eval_features,
        classes,
        name="max_duration",
    )


def num_spans_predict(
    train_labels: pd.DataFrame,
    eval_labels: pd.DataFrame,
    traces: pd.DataFrame,
    *,
    classes: tuple[str, ...],
) -> pd.DataFrame:
    """Fit a one-feature classifier on each trace's number of spans."""
    span_counts = _span_count_by_trace(traces)
    predictions = num_spans_feature_predict(
        train_labels,
        eval_labels,
        span_counts,
        classes=classes,
    )
    train_features = _span_count_features(train_labels, span_counts, "train")
    logger.info(
        "Num-spans baseline fitted on %d traces (spans min/median/max: %d/%.0f/%d)",
        len(train_features),
        int(train_features.min()),
        float(np.median(train_features)),
        int(train_features.max()),
    )
    return predictions


def num_spans_feature_predict(
    train_labels: pd.DataFrame,
    eval_labels: pd.DataFrame,
    span_counts: pd.Series,
    *,
    classes: tuple[str, ...],
) -> pd.DataFrame:
    """Fit the span-count baseline from pre-aggregated trace scalars."""
    train_features = _span_count_features(train_labels, span_counts, "train")
    eval_features = _span_count_features(eval_labels, span_counts, "eval")
    return _one_feature_predict(
        train_labels,
        eval_labels,
        train_features,
        eval_features,
        classes,
        name="num_spans",
    )


def num_errors_predict(
    train_labels: pd.DataFrame,
    eval_labels: pd.DataFrame,
    traces: pd.DataFrame,
    *,
    classes: tuple[str, ...],
) -> pd.DataFrame:
    """Fit a one-feature classifier on each trace's number of error spans."""
    error_counts = _error_count_by_trace(traces)
    predictions = num_errors_feature_predict(
        train_labels,
        eval_labels,
        error_counts,
        classes=classes,
    )
    train_features = _error_count_features(train_labels, error_counts, "train")
    logger.info(
        "Num-errors baseline fitted on %d traces "
        "(errors min/median/max: %d/%.0f/%d)",
        len(train_features),
        int(train_features.min()),
        float(np.median(train_features)),
        int(train_features.max()),
    )
    return predictions


def num_errors_feature_predict(
    train_labels: pd.DataFrame,
    eval_labels: pd.DataFrame,
    error_counts: pd.Series,
    *,
    classes: tuple[str, ...],
) -> pd.DataFrame:
    """Fit the error-count baseline from pre-aggregated trace scalars."""
    train_features = _error_count_features(train_labels, error_counts, "train")
    eval_features = _error_count_features(eval_labels, error_counts, "eval")
    return _one_feature_predict(
        train_labels,
        eval_labels,
        train_features,
        eval_features,
        classes,
        name="num_errors",
    )


def _one_feature_predict(
    train_labels: pd.DataFrame,
    eval_labels: pd.DataFrame,
    train_features: np.ndarray,
    eval_features: np.ndarray,
    classes: tuple[str, ...],
    *,
    name: str,
) -> pd.DataFrame:
    _validate_inputs(train_labels, eval_labels, classes)
    class_to_index = {label: index for index, label in enumerate(classes)}
    train_targets = train_labels["label"].map(class_to_index).to_numpy(dtype=int)
    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1_000),
    )
    classifier.fit(train_features, train_targets)
    probabilities = classifier.predict_proba(eval_features)
    return _prediction_frame(eval_labels, probabilities, classes)


def _validate_inputs(
    train_labels: pd.DataFrame,
    eval_labels: pd.DataFrame,
    classes: tuple[str, ...],
) -> None:
    if len(classes) < 2 or len(set(classes)) != len(classes):
        raise ValueError("classes must contain at least two unique labels")
    for name, labels in (("train", train_labels), ("eval", eval_labels)):
        missing = {"trace_id", "label"} - set(labels.columns)
        if missing:
            raise ValueError(f"{name} labels missing columns: {sorted(missing)}")
        if labels["trace_id"].duplicated().any():
            raise ValueError(f"{name} labels contain duplicate trace_id values")
        unexpected = set(labels["label"]) - set(classes)
        if unexpected:
            raise ValueError(
                f"{name} labels contain unknown classes: {sorted(unexpected)}"
            )
    missing_train_classes = set(classes) - set(train_labels["label"])
    if missing_train_classes:
        raise ValueError(
            f"train labels do not contain every task class: {sorted(missing_train_classes)}"
        )


def _max_duration_by_trace(traces: pd.DataFrame) -> pd.Series:
    missing = {"trace_id", "duration"} - set(traces.columns)
    if missing:
        raise ValueError(f"traces missing columns: {sorted(missing)}")
    if traces["trace_id"].isna().any():
        raise ValueError("traces contain missing trace_id values")

    durations = pd.to_numeric(traces["duration"], errors="coerce")
    if durations.isna().any() or not np.isfinite(durations.to_numpy(dtype=float)).all():
        raise ValueError("trace durations must all be finite numbers")
    if durations.lt(0).any():
        raise ValueError("trace durations must all be nonnegative")

    normalized = traces[["trace_id"]].copy()
    normalized["duration"] = durations
    return normalized.groupby("trace_id", sort=False)["duration"].max()


def _duration_features(
    labels: pd.DataFrame,
    max_durations: pd.Series,
    split: str,
) -> np.ndarray:
    trace_ids = labels["trace_id"]
    missing = set(trace_ids) - set(max_durations.index)
    if missing:
        raise ValueError(
            f"traces do not cover {split} labels: missing {len(missing)} trace ids"
        )
    durations = max_durations.reindex(trace_ids).to_numpy(dtype=float)
    return np.log1p(durations).reshape(-1, 1)


def _span_count_by_trace(traces: pd.DataFrame) -> pd.Series:
    if "trace_id" not in traces.columns:
        raise ValueError("traces missing columns: ['trace_id']")
    if traces["trace_id"].isna().any():
        raise ValueError("traces contain missing trace_id values")
    return traces.groupby("trace_id", sort=False).size()


def _span_count_features(
    labels: pd.DataFrame,
    span_counts: pd.Series,
    split: str,
) -> np.ndarray:
    trace_ids = labels["trace_id"]
    missing = set(trace_ids) - set(span_counts.index)
    if missing:
        raise ValueError(
            f"traces do not cover {split} labels: missing {len(missing)} trace ids"
        )
    return span_counts.reindex(trace_ids).to_numpy(dtype=float).reshape(-1, 1)


def _error_count_by_trace(traces: pd.DataFrame) -> pd.Series:
    missing = {"trace_id", "status"} - set(traces.columns)
    if missing:
        raise ValueError(f"traces missing columns: {sorted(missing)}")
    if traces[["trace_id", "status"]].isna().any().any():
        raise ValueError("traces contain missing trace_id or status values")
    is_error = traces["status"].eq("error").astype(int)
    return is_error.groupby(traces["trace_id"], sort=False).sum()


def _error_count_features(
    labels: pd.DataFrame,
    error_counts: pd.Series,
    split: str,
) -> np.ndarray:
    trace_ids = labels["trace_id"]
    missing = set(trace_ids) - set(error_counts.index)
    if missing:
        raise ValueError(
            f"traces do not cover {split} labels: missing {len(missing)} trace ids"
        )
    return error_counts.reindex(trace_ids).to_numpy(dtype=float).reshape(-1, 1)


def _prediction_frame(
    eval_labels: pd.DataFrame,
    probabilities: np.ndarray,
    classes: tuple[str, ...],
) -> pd.DataFrame:
    predictions = pd.DataFrame(probabilities, columns=probability_columns(classes))
    predictions.insert(0, "trace_id", eval_labels["trace_id"].to_numpy())
    return predictions
