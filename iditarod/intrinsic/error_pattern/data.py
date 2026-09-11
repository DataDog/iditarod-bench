from pathlib import Path

import pandas as pd

from iditarod.config import ERROR_TASK_LABELS

from iditarod.intrinsic.data import (
    INTRINSIC_SOURCES,
    load_source_task_data,
    probability_columns as _probability_columns,
)

ERROR_SOURCES = INTRINSIC_SOURCES


def load_error_task_data(
    task: str,
    version: str | None = None,
    *,
    data_root: str | Path | None = None,
    download: bool = True,
    train_source: str = "datadog",
    test_sources: list[str] | tuple[str, ...] | None = None,
    load_traces: bool = True,
    trace_columns: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Load Error Pattern data from its source-aware release layout."""
    _validate_task(task)
    return load_source_task_data(
        task,
        ERROR_TASK_LABELS[task],
        version,
        data_root=data_root,
        download=download,
        train_source=train_source,
        test_sources=test_sources,
        load_traces=load_traces,
        trace_columns=trace_columns,
    )


def probability_columns(task: str) -> list[str]:
    """Probability-column names in the canonical class order for ``task``."""
    _validate_task(task)
    return _probability_columns(ERROR_TASK_LABELS[task])


def _validate_task(task: str) -> None:
    if task not in ERROR_TASK_LABELS:
        raise ValueError(
            f"Unknown error task {task!r}; expected one of {sorted(ERROR_TASK_LABELS)}."
        )


def _validate_labels(task: str, labels: pd.DataFrame, split: str) -> None:
    required = {"trace_id", "label"}
    missing = required - set(labels.columns)
    if missing:
        raise ValueError(f"{task} {split} labels missing columns: {sorted(missing)}")
    if labels["trace_id"].duplicated().any():
        raise ValueError(f"{task} {split} labels contain duplicate trace_id values")
    unexpected = set(labels["label"]) - set(ERROR_TASK_LABELS[task])
    if unexpected:
        raise ValueError(
            f"{task} {split} labels contain unknown classes: {sorted(unexpected)}"
        )
