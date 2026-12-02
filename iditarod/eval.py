"""Unified prediction evaluation across all four Iditarod tasks."""

import json
import math
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from iditarod.config import (
    ERROR_TASK_LABELS,
    FD_LABELS_DIR,
    FD_SUBTASKS,
    HF_DATASET_REPOS,
    INTRINSIC_SOURCES,
    LABELS_DIR,
    LATENCY_BOTTLENECK_LABELS,
    QRELS,
    QUERIES,
    QUERIES_FILE,
    TEST_FILE,
)
from iditarod.fd.eval import evaluate as evaluate_fd
from iditarod.intrinsic.data import probability_columns
from iditarod.intrinsic.error_pattern.eval import (
    evaluate_by_source as evaluate_ep_by_source,
)
from iditarod.intrinsic.latency_bottleneck.eval import (
    evaluate_by_source as evaluate_lb_by_source,
)
from iditarod.intrinsic.latency_bottleneck.eval import (
    normalize_predictions as normalize_lb_predictions,
)
from iditarod.io import read_parquet
from iditarod.tr.eval import evaluate as evaluate_tr

DEFAULT_FD_THRESHOLD = 0.5
SUPPORTED_INPUT_SUFFIXES = (".csv", ".parquet", ".pq")
SUPPORTED_OUTPUT_SUFFIXES = (".csv", ".parquet", ".pq", ".json")
_ID_COLUMNS = ("trace_id", "query_id", "instance_id")
_RED_BOLD = "\033[1;31m"
_RESET = "\033[0m"


@dataclass(frozen=True)
class EvaluationReport:
    """Structured evaluation outcome including test-set coverage diagnostics."""

    task: str
    metrics: pd.DataFrame
    expected_rows: int
    evaluated_rows: int
    missing_rows: int
    extra_rows: int
    B: int | None = None
    subtask: str | None = None
    threshold: float | None = None

    @property
    def complete(self) -> bool:
        return self.missing_rows == 0 and self.extra_rows == 0

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "task": self.task,
            "complete": self.complete,
            "expected_rows": self.expected_rows,
            "evaluated_rows": self.evaluated_rows,
            "missing_rows": self.missing_rows,
            "extra_rows": self.extra_rows,
        }
        if self.B is not None:
            payload["B"] = self.B
        if self.subtask is not None:
            payload["subtask"] = self.subtask
        if self.threshold is not None:
            payload["threshold"] = self.threshold
        records = json.loads(self.metrics.to_json(orient="records"))
        payload["metrics"] = records
        return payload


def evaluate_predictions(
    task: str,
    predictions: str | Path | pd.DataFrame,
    *,
    sources: Sequence[str] | None = None,
    B: int | None = None,
    subtask: str | None = None,
    threshold: float | None = None,
    strict: bool = False,
    data_root: str | Path | None = None,
    download: bool = True,
) -> pd.DataFrame:
    """Load test ground truth, warn on partial coverage, and return task metrics."""
    report = evaluate_predictions_report(
        task,
        predictions,
        sources=sources,
        B=B,
        subtask=subtask,
        threshold=threshold,
        strict=strict,
        data_root=data_root,
        download=download,
    )
    return report.metrics


def evaluate_predictions_report(
    task: str,
    predictions: str | Path | pd.DataFrame,
    *,
    sources: Sequence[str] | None = None,
    B: int | None = None,
    subtask: str | None = None,
    threshold: float | None = None,
    strict: bool = False,
    data_root: str | Path | None = None,
    download: bool = True,
) -> EvaluationReport:
    """Compute official task metrics together with coverage metadata."""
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
            strict=strict,
            data_root=data_root,
            download=download,
        )
    if task == "tr":
        assert B is not None
        return _evaluate_tr(
            predictions_df,
            B=B,
            strict=strict,
            data_root=data_root,
            download=download,
        )
    assert subtask is not None
    return _evaluate_fd(
        predictions_df,
        subtask=subtask,
        threshold=DEFAULT_FD_THRESHOLD if threshold is None else threshold,
        strict=strict,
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
    if task not in HF_DATASET_REPOS:
        raise ValueError(
            f"Unknown public task {task!r}, expected one of {sorted(HF_DATASET_REPOS)}"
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
        f"expected one of {SUPPORTED_INPUT_SUFFIXES}"
    )


def write_report(report: EvaluationReport, path: Path) -> None:
    """Write evaluation results to CSV, Parquet, or JSON."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_OUTPUT_SUFFIXES:
        raise ValueError(
            f"Unsupported output format {path.suffix!r} for {path}, "
            f"expected one of {SUPPORTED_OUTPUT_SUFFIXES}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".json":
        path.write_text(json.dumps(report.to_dict(), indent=2) + "\n")
    elif suffix == ".csv":
        report.metrics.to_csv(path, index=False)
    else:
        report.metrics.to_parquet(path, index=False)


def _evaluate_intrinsic(
    task: str,
    predictions_df: pd.DataFrame,
    *,
    sources: tuple[str, ...],
    strict: bool,
    data_root: str | Path | None,
    download: bool,
) -> EvaluationReport:
    classes: tuple[str, ...]
    if task == "lb":
        predictions_df = normalize_lb_predictions(predictions_df)
        classes = LATENCY_BOTTLENECK_LABELS
    else:
        classes = ERROR_TASK_LABELS[task]

    prob_cols = probability_columns(classes)
    required_cols = {"trace_id", *prob_cols}
    missing_cols = required_cols - set(predictions_df.columns)
    if missing_cols:
        if task == "lb" and "score" not in predictions_df.columns:
            raise ValueError(
                "Predictions for lb must provide ('trace_id', 'score') or "
                f"('trace_id', {', '.join(repr(c) for c in prob_cols)})"
            )
        raise ValueError(f"Predictions missing columns: {sorted(missing_cols)}")
    predictions_df = predictions_df[["trace_id", *prob_cols]].copy()
    if predictions_df["trace_id"].duplicated().any():
        raise ValueError("Predictions contain duplicate trace_id values")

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
        labels["trace_id"] = labels["trace_id"].astype(str)
        labels["source"] = source
        frames.append(labels)
    labels_df = pd.concat(frames, ignore_index=True)

    expected_ids = set(labels_df["trace_id"])
    pred_ids = set(predictions_df["trace_id"])
    covered_ids = expected_ids & pred_ids
    missing = len(expected_ids - pred_ids)
    extra = len(pred_ids - expected_ids)
    if not covered_ids:
        raise ValueError(
            f"Predictions contain 0 matching test trace_id values out of {len(expected_ids)}"
        )
    if missing or extra:
        _handle_coverage_gap(
            scope=task,
            unit="test traces",
            expected=len(expected_ids),
            evaluated=len(covered_ids),
            missing=missing,
            extra=extra,
            strict=strict,
        )
        labels_df = labels_df.loc[labels_df["trace_id"].isin(covered_ids)].reset_index(
            drop=True
        )
        predictions_df = predictions_df.loc[
            predictions_df["trace_id"].isin(covered_ids)
        ].reset_index(drop=True)

    allow_missing = not strict
    if task == "ep":
        metrics_df = evaluate_ep_by_source(
            predictions_df, labels_df, task, allow_missing_classes=allow_missing
        )
    else:
        metrics_df = evaluate_lb_by_source(
            predictions_df, labels_df, task, allow_missing_classes=allow_missing
        )
    return EvaluationReport(
        task=task,
        metrics=metrics_df,
        expected_rows=len(expected_ids),
        evaluated_rows=len(covered_ids),
        missing_rows=missing,
        extra_rows=extra,
    )


def _evaluate_tr(
    predictions_df: pd.DataFrame,
    *,
    B: int,
    strict: bool,
    data_root: str | Path | None,
    download: bool,
) -> EvaluationReport:
    required_cols = {"query_id", "trace_id", "score"}
    missing_cols = required_cols - set(predictions_df.columns)
    if missing_cols:
        raise ValueError(f"Predictions missing columns: {sorted(missing_cols)}")
    predictions_df = predictions_df[["query_id", "trace_id", "score"]].copy()
    if predictions_df.duplicated(["query_id", "trace_id"]).any():
        raise ValueError("Predictions contain duplicate (query_id, trace_id) pairs")
    if not pd.api.types.is_numeric_dtype(predictions_df["score"]):
        raise ValueError("'score' column must be numeric")
    if not np.isfinite(predictions_df["score"].to_numpy(dtype=float)).all():
        raise ValueError("Prediction score values must all be finite")

    queries_df = read_parquet(
        "tr",
        QUERIES,
        QUERIES_FILE,
        data_root=data_root,
        download=download,
    ).copy()
    test_qrels_df = read_parquet(
        "tr",
        *QRELS.format(B=B).split("/"),
        TEST_FILE,
        data_root=data_root,
        download=download,
    ).copy()
    queries_df["query_id"] = queries_df["query_id"].astype(str)
    test_qrels_df["query_id"] = test_qrels_df["query_id"].astype(str)
    test_qrels_df["trace_id"] = test_qrels_df["trace_id"].astype(str)

    expected_pairs = set(zip(test_qrels_df["query_id"], test_qrels_df["trace_id"]))
    pred_pairs = set(zip(predictions_df["query_id"], predictions_df["trace_id"]))
    covered_pairs = expected_pairs & pred_pairs
    missing = len(expected_pairs - pred_pairs)
    extra = len(pred_pairs - expected_pairs)
    if not covered_pairs:
        raise ValueError(
            f"Predictions contain 0 matching test (query_id, trace_id) pairs out of {len(expected_pairs)}"
        )
    if missing or extra:
        _handle_coverage_gap(
            scope=f"tr (B={B})",
            unit="test qrel (query_id, trace_id) pairs",
            expected=len(expected_pairs),
            evaluated=len(covered_pairs),
            missing=missing,
            extra=extra,
            strict=strict,
        )
        pair_index = pd.MultiIndex.from_tuples(
            list(covered_pairs), names=["query_id", "trace_id"]
        )
        predictions_df = (
            predictions_df.set_index(["query_id", "trace_id"])
            .loc[lambda df: df.index.isin(pair_index)]
            .reset_index()
        )
        covered_qids = set(predictions_df["query_id"].unique())
        test_qrels_df = test_qrels_df.loc[
            test_qrels_df["query_id"].isin(covered_qids)
        ].reset_index(drop=True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        metrics_df = evaluate_tr(predictions_df, test_qrels_df, queries_df)
    return EvaluationReport(
        task="tr",
        B=B,
        metrics=metrics_df,
        expected_rows=len(expected_pairs),
        evaluated_rows=len(covered_pairs),
        missing_rows=missing,
        extra_rows=extra,
    )


def _evaluate_fd(
    predictions_df: pd.DataFrame,
    *,
    subtask: str,
    threshold: float,
    strict: bool,
    data_root: str | Path | None,
    download: bool,
) -> EvaluationReport:
    if subtask not in FD_SUBTASKS:
        raise ValueError(
            f"Unknown subtask {subtask!r}, expected one of {sorted(FD_SUBTASKS)}"
        )
    required_cols = {"instance_id", "score"}
    missing_cols = required_cols - set(predictions_df.columns)
    if missing_cols:
        raise ValueError(f"Predictions missing columns: {sorted(missing_cols)}")
    predictions_df = predictions_df[["instance_id", "score"]].copy()
    if predictions_df["instance_id"].duplicated().any():
        raise ValueError("Predictions contain duplicate instance_id values")
    if not pd.api.types.is_numeric_dtype(predictions_df["score"]):
        raise ValueError("'score' column must be numeric")
    if not np.isfinite(predictions_df["score"].to_numpy(dtype=float)).all():
        raise ValueError("Prediction score values must all be finite")

    test_labels_df = read_parquet(
        "fd",
        subtask,
        FD_LABELS_DIR,
        TEST_FILE,
        data_root=data_root,
        download=download,
    ).copy()
    test_labels_df["instance_id"] = test_labels_df["instance_id"].astype(str)

    expected_ids = set(test_labels_df["instance_id"])
    pred_ids = set(predictions_df["instance_id"])
    covered_ids = expected_ids & pred_ids
    missing = len(expected_ids - pred_ids)
    extra = len(pred_ids - expected_ids)
    if not covered_ids:
        raise ValueError(
            f"Predictions contain 0 matching test instance_id values out of {len(expected_ids)}"
        )
    if missing or extra:
        _handle_coverage_gap(
            scope=f"fd ({subtask})",
            unit="test instances",
            expected=len(expected_ids),
            evaluated=len(covered_ids),
            missing=missing,
            extra=extra,
            strict=strict,
        )
        test_labels_df = test_labels_df.loc[
            test_labels_df["instance_id"].isin(covered_ids)
        ].reset_index(drop=True)
        predictions_df = predictions_df.loc[
            predictions_df["instance_id"].isin(covered_ids)
        ].reset_index(drop=True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        metrics_df = evaluate_fd(predictions_df, test_labels_df, threshold=threshold)
    return EvaluationReport(
        task="fd",
        subtask=subtask,
        threshold=threshold,
        metrics=metrics_df,
        expected_rows=len(expected_ids),
        evaluated_rows=len(covered_ids),
        missing_rows=missing,
        extra_rows=extra,
    )


def _handle_coverage_gap(
    *,
    scope: str,
    unit: str,
    expected: int,
    evaluated: int,
    missing: int,
    extra: int,
    strict: bool,
) -> None:
    message = (
        f"Incomplete test coverage for {scope}: "
        f"missing {missing}/{expected} {unit}, ignoring {extra} extra row(s). "
        f"Metrics are computed on {evaluated}/{expected} {unit} and are NOT valid for leaderboard submission."
    )
    if strict:
        raise ValueError(message)
    banner = f"\n[WARNING] {message}\n"
    use_color = not os.environ.get("NO_COLOR") and (
        bool(os.environ.get("FORCE_COLOR"))
        or (hasattr(sys.stderr, "isatty") and sys.stderr.isatty())
    )
    if use_color:
        print(f"{_RED_BOLD}{banner}{_RESET}", file=sys.stderr)
    else:
        print(banner, file=sys.stderr)
