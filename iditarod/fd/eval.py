import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

THRESHOLD_FREE_METRICS = ["auprc", "auroc"]
THRESHOLD_METRICS = ["accuracy", "precision", "recall", "f1"]
ALL_METRICS = THRESHOLD_FREE_METRICS + THRESHOLD_METRICS

REQUIRED_PRED_COLUMNS = {"instance_id", "score"}
REQUIRED_LABEL_COLUMNS = {"instance_id", "label"}


def best_f1_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """Threshold that maximises F1 over the given (validation) scores/labels."""
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    if labels.sum() == 0 or labels.sum() == len(labels):
        return 0.5
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    # precision_recall_curve returns one more P/R point than thresholds.
    p, r = precision[:-1], recall[:-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where((p + r) > 0, 2 * p * r / (p + r), 0.0)
    if len(thresholds) == 0:
        return 0.5
    return float(thresholds[int(np.argmax(f1))])


def evaluate(
    predictions_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    threshold: float | None = None,
) -> pd.DataFrame:
    """Compute binary classification metrics on predictions against labels.

    ``threshold`` is the operating point for the threshold-dependent metrics.
    When ``None`` it is tuned on these scores (use only for val); for test, pass
    the val-tuned threshold.

    Returns a one-row DataFrame: [n, n_pos, threshold, *ALL_METRICS].
    """
    _validate(predictions_df, labels_df)

    merged = labels_df.merge(predictions_df, on="instance_id", how="inner")
    y = merged["label"].astype(int).to_numpy()
    scores = merged["score"].astype(float).to_numpy()

    metrics = _compute_metrics(scores, y, threshold)
    row = {"n": len(y), "n_pos": int(y.sum()), **metrics}
    col_order = ["n", "n_pos", "threshold"] + ALL_METRICS
    return pd.DataFrame([row])[[c for c in col_order if c in row]]


def print_results(results_df: pd.DataFrame, baseline_name: str = "") -> None:
    """Pretty-print a results DataFrame (output of evaluate())."""
    skip = {"n", "n_pos", "threshold"}
    metric_cols = [c for c in results_df.columns if c not in skip]
    title = f"Results: {baseline_name}" if baseline_name else "Results"

    row = results_df.iloc[0]
    header = f"  {'n':>6s} {'n_pos':>6s} {'thr':>7s}" + "".join(f" {m:>10s}" for m in metric_cols)
    width = max(len(header), len(title) + 4)
    sep = "=" * width

    print(f"\n{sep}")
    print(f"  {title}")
    print(sep)
    print(header)
    print("  " + "-" * (width - 2))
    thr = row["threshold"] if "threshold" in row.index else float("nan")
    line = f"  {int(row['n']):>6d} {int(row['n_pos']):>6d} {thr:>7.4f}"
    line += "".join(f" {row[m]:>10.4f}" for m in metric_cols)
    print(line)
    print(sep)


# =============================================================================
# Internal
# =============================================================================


def _validate(predictions_df: pd.DataFrame, labels_df: pd.DataFrame) -> None:
    missing_pred = REQUIRED_PRED_COLUMNS - set(predictions_df.columns)
    if missing_pred:
        raise ValueError(f"Predictions missing columns: {missing_pred}")
    missing_lab = REQUIRED_LABEL_COLUMNS - set(labels_df.columns)
    if missing_lab:
        raise ValueError(f"Labels missing columns: {missing_lab}")
    if not pd.api.types.is_numeric_dtype(predictions_df["score"]):
        raise ValueError("'score' column must be numeric")

    pred_ids = set(predictions_df["instance_id"])
    label_ids = set(labels_df["instance_id"])
    missing = label_ids - pred_ids
    if missing:
        warnings.warn(
            f"{len(missing)}/{len(label_ids)} labelled instances have no prediction; "
            f"metrics computed on the {len(label_ids) - len(missing)} covered instances only."
        )


def _compute_metrics(scores: np.ndarray, y: np.ndarray, threshold: float | None) -> dict[str, float]:
    both_classes = 0 < y.sum() < len(y)
    auprc = float(average_precision_score(y, scores)) if both_classes else float("nan")
    auroc = float(roc_auc_score(y, scores)) if both_classes else float("nan")

    if threshold is None:
        threshold = best_f1_threshold(scores, y)
    preds = (scores >= threshold).astype(int)

    return {
        "threshold": float(threshold),
        "auprc": auprc,
        "auroc": auroc,
        "accuracy": float(accuracy_score(y, preds)),
        "precision": float(precision_score(y, preds, zero_division=0)),
        "recall": float(recall_score(y, preds, zero_division=0)),
        "f1": float(f1_score(y, preds, zero_division=0)),
    }
