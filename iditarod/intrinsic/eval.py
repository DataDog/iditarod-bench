from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from iditarod.intrinsic.data import probability_columns

BASE_METRICS = ("accuracy", "f1", "recall", "precision", "auroc", "auprc")
AVERAGES = ("macro", "micro")
ALL_METRICS = [f"{metric}_{average}" for metric in BASE_METRICS for average in AVERAGES]
BINARY_METRICS = (
    "auprc",
    "auroc",
    "precision",
    "recall",
    "f1",
    "accuracy",
    "balanced_accuracy",
)


def evaluate(
    predictions_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    classes: tuple[str, ...],
    *,
    allow_missing_classes: bool = False,
) -> pd.DataFrame:
    """Compute macro/micro metrics for one exhaustive single-label task."""
    _validate(
        predictions_df,
        labels_df,
        classes,
        allow_missing_classes=allow_missing_classes,
    )
    class_to_index = {label: index for index, label in enumerate(classes)}

    merged = labels_df[["trace_id", "label"]].merge(
        predictions_df,
        on="trace_id",
        how="inner",
        validate="one_to_one",
    )
    y_true = merged["label"].map(class_to_index).to_numpy(dtype=int)
    probabilities = merged[probability_columns(classes)].to_numpy(dtype=float)
    y_pred = probabilities.argmax(axis=1)
    one_hot = np.eye(len(classes), dtype=int)[y_true]

    metrics = _compute_metrics(y_true, y_pred, one_hot, probabilities, len(classes))
    return pd.DataFrame([{"n": len(merged), **metrics}], columns=["n", *ALL_METRICS])


def evaluate_binary(
    predictions_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    classes: tuple[str, ...],
    *,
    positive_label: str,
    allow_missing_classes: bool = False,
) -> pd.DataFrame:
    """Compute positive-class metrics for one exhaustive binary task."""
    if len(classes) != 2:
        raise ValueError("Binary evaluation requires exactly two classes")
    if positive_label not in classes:
        raise ValueError(f"Unknown positive label: {positive_label!r}")
    _validate(
        predictions_df,
        labels_df,
        classes,
        allow_missing_classes=allow_missing_classes,
    )
    class_to_index = {label: index for index, label in enumerate(classes)}
    positive_index = class_to_index[positive_label]

    merged = labels_df[["trace_id", "label"]].merge(
        predictions_df,
        on="trace_id",
        how="inner",
        validate="one_to_one",
    )
    y_true_indices = merged["label"].map(class_to_index).to_numpy(dtype=int)
    probabilities = merged[probability_columns(classes)].to_numpy(dtype=float)
    y_pred_indices = probabilities.argmax(axis=1)
    y_true = y_true_indices == positive_index
    y_pred = y_pred_indices == positive_index
    metrics = _compute_binary_metrics(
        y_true,
        y_pred,
        probabilities[:, positive_index],
    )
    return pd.DataFrame(
        [{"n": len(merged), **metrics}],
        columns=["n", *BINARY_METRICS],
    )


def evaluate_by_source(
    predictions_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    classes: tuple[str, ...],
    *,
    allow_missing_classes: bool = False,
) -> pd.DataFrame:
    """Evaluate every requested source plus their pooled ``all`` population."""
    return _evaluate_by_source(
        predictions_df,
        labels_df,
        lambda predictions, labels: evaluate(
            predictions,
            labels,
            classes,
            allow_missing_classes=allow_missing_classes,
        ),
    )


def evaluate_binary_by_source(
    predictions_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    classes: tuple[str, ...],
    *,
    positive_label: str,
    allow_missing_classes: bool = False,
) -> pd.DataFrame:
    """Evaluate a binary task by source and over the pooled population."""
    return _evaluate_by_source(
        predictions_df,
        labels_df,
        lambda predictions, labels: evaluate_binary(
            predictions,
            labels,
            classes,
            positive_label=positive_label,
            allow_missing_classes=allow_missing_classes,
        ),
    )


def print_results(results_df: pd.DataFrame, baseline_name: str = "") -> None:
    """Pretty-print one or more evaluation rows with bordered section headers."""
    title = f"Results: {baseline_name}" if baseline_name else "Results"
    has_source = "source" in results_df.columns
    skip_cols = {"source", "n"} if has_source else {"n"}
    metric_cols = [c for c in results_df.columns if c not in skip_cols]
    col_widths = {c: max(len(c), 10) for c in metric_cols}

    prefix_header = f"  {'source':<10s} {'n':>6s}" if has_source else f"  {'n':>6s}"
    header = prefix_header + "".join(f" {c:>{col_widths[c]}s}" for c in metric_cols)
    width = max(len(header), len(title) + 4)
    sep = "=" * width
    thin_sep = "  " + "-" * (width - 2)

    print(f"\n{sep}")
    print(f"  {title}")
    print(sep)
    print(header)
    print(thin_sep)
    for idx, (_, row) in enumerate(results_df.iterrows()):
        if has_source and idx > 0 and str(row["source"]) == "all":
            print(thin_sep)
        prefix = (
            f"  {str(row['source']):<10s} {int(row['n']):>6d}"
            if has_source
            else f"  {int(row['n']):>6d}"
        )
        line = prefix + "".join(
            f" {float(row[c]):>{col_widths[c]}.4f}" for c in metric_cols
        )
        print(line)
    print(sep)


def _evaluate_by_source(
    predictions_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    evaluator: Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame],
) -> pd.DataFrame:
    pooled = evaluator(predictions_df, labels_df)
    if "source" not in labels_df.columns:
        pooled.insert(0, "source", "all")
        return pooled
    if labels_df["source"].isna().any():
        raise ValueError("Labels contain missing source values")

    rows = []
    for source in labels_df["source"].drop_duplicates():
        source_labels = labels_df.loc[labels_df["source"].eq(source)]
        source_ids = set(source_labels["trace_id"])
        source_predictions = predictions_df.loc[
            predictions_df["trace_id"].isin(source_ids)
        ]
        result = evaluator(source_predictions, source_labels)
        result.insert(0, "source", str(source))
        rows.append(result)
    pooled.insert(0, "source", "all")
    rows.append(pooled)
    return pd.concat(rows, ignore_index=True)


def _validate(
    predictions_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    classes: tuple[str, ...],
    *,
    allow_missing_classes: bool = False,
) -> None:
    if len(classes) < 2 or len(set(classes)) != len(classes):
        raise ValueError("classes must contain at least two unique labels")

    expected_prediction_columns = {"trace_id", *probability_columns(classes)}
    missing_predictions = expected_prediction_columns - set(predictions_df.columns)
    if missing_predictions:
        raise ValueError(f"Predictions missing columns: {sorted(missing_predictions)}")
    extra_predictions = set(predictions_df.columns) - expected_prediction_columns
    if extra_predictions:
        raise ValueError(
            f"Predictions contain unexpected columns: {sorted(extra_predictions)}"
        )

    missing_labels = {"trace_id", "label"} - set(labels_df.columns)
    if missing_labels:
        raise ValueError(f"Labels missing columns: {sorted(missing_labels)}")
    if predictions_df["trace_id"].duplicated().any():
        raise ValueError("Predictions contain duplicate trace_id values")
    if labels_df["trace_id"].duplicated().any():
        raise ValueError("Labels contain duplicate trace_id values")

    prediction_ids = set(predictions_df["trace_id"])
    label_ids = set(labels_df["trace_id"])
    if prediction_ids != label_ids:
        raise ValueError(
            "Predictions must cover the labelled set exactly: "
            f"missing={len(label_ids - prediction_ids)}, extra={len(prediction_ids - label_ids)}"
        )

    class_set = set(classes)
    unexpected_labels = set(labels_df["label"]) - class_set
    if unexpected_labels:
        raise ValueError(f"Labels contain unknown classes: {sorted(unexpected_labels)}")
    missing_classes = class_set - set(labels_df["label"])
    if missing_classes and not allow_missing_classes:
        raise ValueError(
            f"Labels do not contain every task class: {sorted(missing_classes)}"
        )

    probabilities = predictions_df[probability_columns(classes)].to_numpy(dtype=float)
    if not np.isfinite(probabilities).all():
        raise ValueError("Prediction probabilities must all be finite")
    if ((probabilities < 0.0) | (probabilities > 1.0)).any():
        raise ValueError("Prediction probabilities must lie in [0, 1]")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("Prediction probabilities must sum to 1 for every trace")


def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    one_hot: np.ndarray,
    probabilities: np.ndarray,
    n_classes: int,
) -> dict[str, float]:
    labels = list(range(n_classes))
    class_counts = one_hot.sum(axis=0)
    all_classes_present = bool((class_counts > 0).all())
    all_classes_contrasted = bool(
        all_classes_present and (class_counts < len(y_true)).all()
    )
    accuracy_micro = float(accuracy_score(y_true, y_pred))
    accuracy_macro = (
        float(
            recall_score(
                y_true, y_pred, labels=labels, average="macro", zero_division=0
            )
        )
        if all_classes_present
        else float("nan")
    )
    return {
        "accuracy_macro": accuracy_macro,
        "accuracy_micro": accuracy_micro,
        "f1_macro": (
            float(
                f1_score(
                    y_true, y_pred, labels=labels, average="macro", zero_division=0
                )
            )
            if all_classes_present
            else float("nan")
        ),
        "f1_micro": float(
            f1_score(y_true, y_pred, labels=labels, average="micro", zero_division=0)
        ),
        "recall_macro": accuracy_macro,
        "recall_micro": float(
            recall_score(
                y_true, y_pred, labels=labels, average="micro", zero_division=0
            )
        ),
        "precision_macro": (
            float(
                precision_score(
                    y_true, y_pred, labels=labels, average="macro", zero_division=0
                )
            )
            if all_classes_present
            else float("nan")
        ),
        "precision_micro": float(
            precision_score(
                y_true, y_pred, labels=labels, average="micro", zero_division=0
            )
        ),
        "auroc_macro": (
            float(roc_auc_score(one_hot, probabilities, average="macro"))
            if all_classes_contrasted
            else float("nan")
        ),
        "auroc_micro": float(roc_auc_score(one_hot, probabilities, average="micro")),
        "auprc_macro": (
            float(average_precision_score(one_hot, probabilities, average="macro"))
            if all_classes_present
            else float("nan")
        ),
        "auprc_micro": float(
            average_precision_score(one_hot, probabilities, average="micro")
        ),
    }


def _compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    positive_probabilities: np.ndarray,
) -> dict[str, float]:
    both_classes = 0 < int(y_true.sum()) < len(y_true)
    return {
        "auprc": (
            float(average_precision_score(y_true, positive_probabilities))
            if both_classes
            else float("nan")
        ),
        "auroc": (
            float(roc_auc_score(y_true, positive_probabilities))
            if both_classes
            else float("nan")
        ),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": (
            float(balanced_accuracy_score(y_true, y_pred))
            if both_classes
            else float("nan")
        ),
    }
