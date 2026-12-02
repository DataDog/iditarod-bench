import pandas as pd

from iditarod.intrinsic.error_pattern.data import ERROR_TASK_LABELS
from iditarod.intrinsic.eval import (
    ALL_METRICS,
    AVERAGES,
    BASE_METRICS,
)
from iditarod.intrinsic.eval import evaluate as _evaluate
from iditarod.intrinsic.eval import evaluate_by_source as _evaluate_by_source
from iditarod.intrinsic.eval import (
    print_results,
)

__all__ = [
    "ALL_METRICS",
    "AVERAGES",
    "BASE_METRICS",
    "evaluate",
    "evaluate_by_source",
    "print_results",
]


def evaluate(
    predictions_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    task: str,
    *,
    allow_missing_classes: bool = False,
) -> pd.DataFrame:
    """Compute Error Pattern metrics."""
    return _evaluate(
        predictions_df,
        labels_df,
        _classes(task),
        allow_missing_classes=allow_missing_classes,
    )


def evaluate_by_source(
    predictions_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    task: str,
    *,
    allow_missing_classes: bool = False,
) -> pd.DataFrame:
    """Evaluate Error Pattern by source and over the pooled population."""
    return _evaluate_by_source(
        predictions_df,
        labels_df,
        _classes(task),
        allow_missing_classes=allow_missing_classes,
    )


def _classes(task: str) -> tuple[str, ...]:
    try:
        return ERROR_TASK_LABELS[task]
    except KeyError as error:
        raise ValueError(
            f"Unknown error task {task!r}, expected one of {sorted(ERROR_TASK_LABELS)}."
        ) from error
