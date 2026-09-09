from pathlib import Path

import pandas as pd

from iditarod.intrinsic.data import (
    load_source_task_data,
    probability_columns as _probability_columns,
)
from iditarod.config import LATENCY_BOTTLENECK_LABELS

TASK = "lb"


def load_latency_bottleneck_data(
    task: str,
    version: str | None = None,
    *,
    data_root: str | Path | None = None,
    download: bool = True,
    train_source: str | None = None,
    test_sources: list[str] | tuple[str, ...] | None = None,
    load_traces: bool = True,
    trace_columns: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Load source-aware Latency Bottleneck train and test data."""
    _validate_task(task)
    if train_source is None:
        raise ValueError("Latency Bottleneck requires train_source")
    return load_source_task_data(
        task,
        LATENCY_BOTTLENECK_LABELS,
        version,
        data_root=data_root,
        download=download,
        train_source=train_source,
        test_sources=test_sources,
        load_traces=load_traces,
        trace_columns=trace_columns,
    )


def probability_columns(task: str) -> list[str]:
    """Probability-column names in canonical Latency Bottleneck class order."""
    _validate_task(task)
    return _probability_columns(LATENCY_BOTTLENECK_LABELS)


def _validate_task(task: str) -> None:
    if task != TASK:
        raise ValueError(
            f"Unknown Latency Bottleneck task {task!r}; expected {TASK!r}."
        )
