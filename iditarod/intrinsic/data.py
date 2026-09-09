from pathlib import Path

import pandas as pd

from iditarod.config import (
    INTRINSIC_SOURCES,
    LABELS_DIR,
    TEST_FILE,
    TRACES_DIR,
    TRACES_FILE,
    TRAIN_FILE,
)

from iditarod.io import read_parquet


def load_source_task_data(
    task: str,
    classes: tuple[str, ...],
    version: str | None,
    *,
    data_root: str | Path | None = None,
    download: bool = True,
    train_source: str,
    test_sources: list[str] | tuple[str, ...] | None = None,
    load_traces: bool = True,
    trace_columns: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Load source-specific labels/traces from the local/public bucket tree.

    ``download=False`` requires local files. ``load_traces=False`` reads only
    labels. Local and anonymous remote reads project columns without a raw cache.
    """
    _validate_trace_options(load_traces, trace_columns)
    resolved_test_sources = _resolve_sources(train_source, test_sources)
    train_labels = _read_source_labels(
        task,
        train_source,
        TRAIN_FILE,
        version=version,
        data_root=data_root,
        download=download,
    )
    test_labels = pd.concat(
        [
            _read_source_labels(
                task,
                source,
                TEST_FILE,
                version=version,
                data_root=data_root,
                download=download,
            )
            for source in resolved_test_sources
        ],
        ignore_index=True,
    )
    _validate_labels(task, classes, train_labels, "train")
    _validate_labels(task, classes, test_labels, "test")

    print(f"  labels train ({train_source}): {len(train_labels):>7,} traces")
    for source in resolved_test_sources:
        count = int(test_labels["source"].eq(source).sum())
        print(f"  labels test ({source}):  {count:>7,} traces")
    data = {"train_labels": train_labels, "test_labels": test_labels}
    if not load_traces:
        return data

    sources = tuple(dict.fromkeys((train_source, *resolved_test_sources)))
    trace_frames = {
        source: read_parquet(
            task,
            source,
            TRACES_DIR,
            TRACES_FILE,
            version=version,
            data_root=data_root,
            download=download,
            columns=trace_columns,
        )
        for source in sources
    }
    _validate_disjoint_trace_ids(trace_frames)
    traces = pd.concat(trace_frames.values(), ignore_index=True)
    print(
        f"  traces ({', '.join(sources)}): "
        f"{traces['trace_id'].nunique():>7,} traces / {len(traces):>9,} spans"
    )
    data["traces"] = traces
    return data


def probability_columns(classes: tuple[str, ...]) -> list[str]:
    """Return probability-column names in canonical class order."""
    _validate_classes(classes)
    return [f"prob_{label}" for label in classes]


def _read_source_labels(
    task: str,
    source: str,
    filename: str,
    *,
    version: str | None,
    data_root: str | Path | None,
    download: bool,
) -> pd.DataFrame:
    labels = read_parquet(
        task,
        source,
        LABELS_DIR,
        filename,
        version=version,
        data_root=data_root,
        download=download,
    )
    labels = labels.copy()
    labels["source"] = source
    return labels


def _resolve_sources(
    train_source: str,
    test_sources: list[str] | tuple[str, ...] | None,
) -> tuple[str, ...]:
    _validate_source(train_source)
    resolved = tuple(test_sources or (train_source,))
    if not resolved:
        raise ValueError("test_sources must contain at least one source")
    for source in resolved:
        _validate_source(source)
    if len(set(resolved)) != len(resolved):
        raise ValueError("test_sources must not contain duplicates")
    return resolved


def _validate_trace_options(
    load_traces: bool,
    trace_columns: list[str] | None,
) -> None:
    if not load_traces and trace_columns is not None:
        raise ValueError("trace_columns requires load_traces=True")
    if trace_columns is not None and "trace_id" not in trace_columns:
        raise ValueError("trace_columns must include 'trace_id'")


def _validate_disjoint_trace_ids(trace_frames: dict[str, pd.DataFrame]) -> None:
    seen: set[str] = set()
    for source, traces in trace_frames.items():
        trace_ids = set(traces["trace_id"].astype(str))
        overlap = seen & trace_ids
        if overlap:
            raise ValueError(
                f"Trace ids collide across sources at {source}: {sorted(overlap)[:3]}"
            )
        seen.update(trace_ids)


def _validate_source(source: str) -> None:
    if source not in INTRINSIC_SOURCES:
        raise ValueError(
            f"Unknown intrinsic source {source!r}; expected one of {INTRINSIC_SOURCES}."
        )


def _validate_classes(classes: tuple[str, ...]) -> None:
    if len(classes) < 2 or len(set(classes)) != len(classes):
        raise ValueError("classes must contain at least two unique labels")


def _validate_labels(
    task: str,
    classes: tuple[str, ...],
    labels: pd.DataFrame,
    split: str,
) -> None:
    _validate_classes(classes)
    required = {"trace_id", "label"}
    missing = required - set(labels.columns)
    if missing:
        raise ValueError(f"{task} {split} labels missing columns: {sorted(missing)}")
    if labels["trace_id"].duplicated().any():
        raise ValueError(f"{task} {split} labels contain duplicate trace_id values")
    unexpected = set(labels["label"]) - set(classes)
    if unexpected:
        raise ValueError(
            f"{task} {split} labels contain unknown classes: {sorted(unexpected)}"
        )
