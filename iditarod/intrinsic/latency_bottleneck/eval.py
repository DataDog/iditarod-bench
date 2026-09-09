import pandas as pd

from iditarod.intrinsic.eval import (
    BINARY_METRICS,
    evaluate_binary,
    evaluate_binary_by_source,
    print_results,
)
from iditarod.intrinsic.latency_bottleneck.data import TASK
from iditarod.config import (
    HAS_BOTTLENECK_LABEL,
    LATENCY_BOTTLENECK_LABELS,
)

POSITIVE_LABEL = HAS_BOTTLENECK_LABEL
ALL_METRICS = BINARY_METRICS

__all__ = [
    "ALL_METRICS",
    "POSITIVE_LABEL",
    "evaluate",
    "evaluate_by_source",
    "print_results",
]


def evaluate(
    predictions_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    task: str,
) -> pd.DataFrame:
    """Compute bottleneck-positive binary classification metrics."""
    _validate_task(task)
    return evaluate_binary(
        predictions_df,
        labels_df,
        LATENCY_BOTTLENECK_LABELS,
        positive_label=POSITIVE_LABEL,
    )


def evaluate_by_source(
    predictions_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    task: str,
) -> pd.DataFrame:
    """Evaluate bottleneck-positive metrics by source and pooled population."""
    _validate_task(task)
    return evaluate_binary_by_source(
        predictions_df,
        labels_df,
        LATENCY_BOTTLENECK_LABELS,
        positive_label=POSITIVE_LABEL,
    )


def _validate_task(task: str) -> None:
    if task != TASK:
        raise ValueError(
            f"Unknown Latency Bottleneck task {task!r}; expected {TASK!r}."
        )
