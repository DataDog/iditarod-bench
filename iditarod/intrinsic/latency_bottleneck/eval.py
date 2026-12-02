import numpy as np
import pandas as pd

from iditarod.config import (
    HAS_BOTTLENECK_LABEL,
    LATENCY_BOTTLENECK_LABELS,
    NO_BOTTLENECK_LABEL,
)
from iditarod.intrinsic.eval import (
    BINARY_METRICS,
    evaluate_binary,
    evaluate_binary_by_source,
    print_results,
)
from iditarod.intrinsic.latency_bottleneck.data import TASK

POSITIVE_LABEL = HAS_BOTTLENECK_LABEL
ALL_METRICS = BINARY_METRICS

__all__ = [
    "ALL_METRICS",
    "POSITIVE_LABEL",
    "evaluate",
    "evaluate_by_source",
    "normalize_predictions",
    "print_results",
]


def evaluate(
    predictions_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    task: str,
    *,
    allow_missing_classes: bool = False,
) -> pd.DataFrame:
    """Compute bottleneck-positive binary classification metrics."""
    _validate_task(task)
    return evaluate_binary(
        normalize_predictions(predictions_df),
        labels_df,
        LATENCY_BOTTLENECK_LABELS,
        positive_label=POSITIVE_LABEL,
        allow_missing_classes=allow_missing_classes,
    )


def evaluate_by_source(
    predictions_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    task: str,
    *,
    allow_missing_classes: bool = False,
) -> pd.DataFrame:
    """Evaluate bottleneck-positive metrics by source and pooled population."""
    _validate_task(task)
    return evaluate_binary_by_source(
        normalize_predictions(predictions_df),
        labels_df,
        LATENCY_BOTTLENECK_LABELS,
        positive_label=POSITIVE_LABEL,
        allow_missing_classes=allow_missing_classes,
    )


def normalize_predictions(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Accept ``(trace_id, score)`` or two-column class probabilities for LB."""
    prob_no = f"prob_{NO_BOTTLENECK_LABEL}"
    prob_yes = f"prob_{HAS_BOTTLENECK_LABEL}"
    cols = set(predictions_df.columns)
    if "score" in cols and not ({prob_no, prob_yes} & cols):
        if "trace_id" not in cols:
            raise ValueError("Predictions missing columns: ['trace_id']")
        if not pd.api.types.is_numeric_dtype(predictions_df["score"]):
            raise ValueError("'score' column must be numeric")
        scores = predictions_df["score"].to_numpy(dtype=float)
        if not np.isfinite(scores).all():
            raise ValueError("Prediction score values must all be finite")
        if ((scores < 0.0) | (scores > 1.0)).any():
            raise ValueError("Prediction score for lb must lie in [0, 1]")
        return pd.DataFrame(
            {
                "trace_id": predictions_df["trace_id"],
                prob_no: 1.0 - scores,
                prob_yes: scores,
            }
        )
    return predictions_df


def _validate_task(task: str) -> None:
    if task != TASK:
        raise ValueError(
            f"Unknown Latency Bottleneck task {task!r}, expected {TASK!r}."
        )
