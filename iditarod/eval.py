"""Unified prediction evaluation across all four Iditarod tasks."""

import math
from pathlib import Path
from typing import Sequence

import pandas as pd

from iditarod.config import (
    FD_LABELS_DIR,
    FD_SUBTASKS,
    INTRINSIC_SOURCES,
    LABELS_DIR,
    QRELS,
    QUERIES,
    QUERIES_FILE,
    TASK_VERSIONS,
    TEST_FILE,
)
from iditarod.fd.eval import evaluate as evaluate_fd
from iditarod.intrinsic.error_pattern.eval import (
    evaluate_by_source as evaluate_ep_by_source,
)
from iditarod.intrinsic.latency_bottleneck.eval import (
    evaluate_by_source as evaluate_lb_by_source,
)
from iditarod.io import read_parquet
from iditarod.tr.eval import evaluate as evaluate_tr

DEFAULT_FD_THRESHOLD = 0.5
SUPPORTED_TABLE_SUFFIXES = (".csv", ".parquet", ".pq")
_ID_COLUMNS = ("trace_id", "query_id", "instance_id")


def evaluate_predictions(
    task: str,
    predictions: str | Path | pd.DataFrame,
    *,
    sources: Sequence[str] | None = None,
    B: int | None = None,
    subtask: str | None = None,
    threshold: float | None = None,
    data_root: str | Path | None = None,
    download: bool = True,
) -> pd.DataFrame:
    """Load only the required test ground truth and compute official task metrics."""
    validate_eval_options(
        task=task,
        sources=sources,
        B=B,
        subtask=subtask,
        threshold=threshold,
    )
    predictions_df = (
        predictions.copy()
        if isinstance(predictions, pd.DataFrame)
        else read_table(Path(predictions))
    )
    for column in _ID_COLUMNS:
        if column in predictions_df.columns:
            if predictions_df[column].isna().any():
                raise ValueError(f"Predictions contain missing {column} values")
            predictions_df[column] = predictions_df[column].astype(str)

    if task in ("ep", "lb"):
        return _evaluate_intrinsic(
            task,
            predictions_df,
            sources=tuple(sources or INTRINSIC_SOURCES),
            data_root=data_root,
            download=download,
        )
    if task == "tr":
        assert B is not None
        return _evaluate_tr(
            predictions_df,
            B=B,
            data_root=data_root,
            download=download,
        )
    assert subtask is not None
    return _evaluate_fd(
        predictions_df,
        subtask=subtask,
        threshold=DEFAULT_FD_THRESHOLD if threshold is None else threshold,
        data_root=data_root,
        download=download,
    )


def validate_eval_options(
    *,
    task: str,
    sources: Sequence[str] | None,
    B: int | None,
    subtask: str | None,
    threshold: float | None,
) -> None:
    """Validate task-specific evaluation options before reading files."""
    if task not in TASK_VERSIONS:
        raise ValueError(
            f"Unknown public task {task!r}, expected one of {sorted(TASK_VERSIONS)}"
        )
    if sources is not None:
        if task not in ("ep", "lb"):
            raise ValueError("--sources requires task 'ep' or 'lb'")
        if not sources:
            raise ValueError("--sources must include at least one source")
        if len(set(sources)) != len(sources):
            raise ValueError("--sources must not contain duplicates")
        for source in sources:
            if source not in INTRINSIC_SOURCES:
                raise ValueError(
                    f"Unknown intrinsic source {source!r}, expected one of {INTRINSIC_SOURCES}"
                )
    if task == "tr" and B is None:
        raise ValueError("--B is required for task 'tr' (choose 1 or 3)")
    if task != "tr" and B is not None:
        raise ValueError("--B requires task 'tr'")
    if task == "fd" and subtask is None:
        raise ValueError(
            f"--subtask is required for task 'fd' (choose from {tuple(FD_SUBTASKS)})"
        )
    if task != "fd" and subtask is not None:
        raise ValueError("--subtask requires task 'fd'")
    if threshold is not None:
        if task != "fd":
            raise ValueError("--threshold requires task 'fd'")
        if not math.isfinite(threshold):
            raise ValueError("--threshold must be a finite number")


def read_table(path: Path) -> pd.DataFrame:
    """Read a prediction table from CSV or Parquet while preserving string IDs."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, dtype={col: str for col in _ID_COLUMNS})
    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(path, engine="pyarrow")
    raise ValueError(
        f"Unsupported table format {path.suffix!r} for {path}, "
        f"expected one of {SUPPORTED_TABLE_SUFFIXES}"
    )


def write_table(df: pd.DataFrame, path: Path) -> None:
    """Write a metrics table to CSV or Parquet."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_TABLE_SUFFIXES:
        raise ValueError(
            f"Unsupported output format {path.suffix!r} for {path}, "
            f"expected one of {SUPPORTED_TABLE_SUFFIXES}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".csv":
        df.to_csv(path, index=False)
    else:
        df.to_parquet(path, index=False)


def _evaluate_intrinsic(
    task: str,
    predictions_df: pd.DataFrame,
    *,
    sources: tuple[str, ...],
    data_root: str | Path | None,
    download: bool,
) -> pd.DataFrame:
    frames = []
    for source in sources:
        labels = read_parquet(
            task,
            source,
            LABELS_DIR,
            TEST_FILE,
            data_root=data_root,
            download=download,
        ).copy()
        labels["source"] = source
        frames.append(labels)
    labels_df = pd.concat(frames, ignore_index=True)
    if task == "ep":
        return evaluate_ep_by_source(predictions_df, labels_df, task)
    return evaluate_lb_by_source(predictions_df, labels_df, task)


def _evaluate_tr(
    predictions_df: pd.DataFrame,
    *,
    B: int,
    data_root: str | Path | None,
    download: bool,
) -> pd.DataFrame:
    queries_df = read_parquet(
        "tr",
        QUERIES,
        QUERIES_FILE,
        data_root=data_root,
        download=download,
    )
    test_qrels_df = read_parquet(
        "tr",
        *QRELS.format(B=B).split("/"),
        TEST_FILE,
        data_root=data_root,
        download=download,
    )
    return evaluate_tr(predictions_df, test_qrels_df, queries_df)


def _evaluate_fd(
    predictions_df: pd.DataFrame,
    *,
    subtask: str,
    threshold: float,
    data_root: str | Path | None,
    download: bool,
) -> pd.DataFrame:
    if subtask not in FD_SUBTASKS:
        raise ValueError(
            f"Unknown subtask {subtask!r}, expected one of {sorted(FD_SUBTASKS)}"
        )
    test_labels_df = read_parquet(
        "fd",
        subtask,
        FD_LABELS_DIR,
        TEST_FILE,
        data_root=data_root,
        download=download,
    )
    return evaluate_fd(predictions_df, test_labels_df, threshold=threshold)
