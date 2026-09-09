from pathlib import Path

import pandas as pd

from iditarod.config import (
    FD_LABELS_DIR,
    FD_METRICS_DIR,
    FD_SUBTASKS,
    FD_TRACES_DIR,
    TEST_FILE,
    TRAIN_FILE,
)
from iditarod.io import read_parquet

METRICS_FILE = "metrics.parquet"


def load_fd_data(
    subtask: str,
    version: str | None = None,
    *,
    data_root: str | Path | None = None,
    download: bool = True,
) -> dict[str, pd.DataFrame]:
    """Load FD labels and metrics for one subtask from a local/public tree.

    Missing files are read directly from anonymous S3 unless ``download=False``.
    No raw files are cached. Traces are loaded separately, per instance, and never
    fetched here, since metric-based baselines only need labels + metrics.
    """
    _validate_subtask(subtask)

    def read(*parts: str) -> pd.DataFrame:
        return read_parquet(
            "fd",
            subtask,
            *parts,
            version=version,
            data_root=data_root,
            download=download,
        )

    train_df = read(FD_LABELS_DIR, TRAIN_FILE)
    print(f"  labels train: {len(train_df):>6,} instances")

    test_df = read(FD_LABELS_DIR, TEST_FILE)
    print(f"  labels test:  {len(test_df):>6,} instances")

    metrics_df = read(FD_METRICS_DIR, METRICS_FILE)
    print(f"  metrics:      {len(metrics_df):>6,} (instance, version) series")

    return {
        "train_labels": train_df,
        "test_labels": test_df,
        "metrics": metrics_df,
    }


def load_instance_traces(
    subtask: str,
    instance_id: str,
    version: str | None = None,
    columns: list[str] | None = None,
    *,
    data_root: str | Path | None = None,
    download: bool = True,
) -> pd.DataFrame:
    """Read one FD instance (one row per span), with local or remote projection.

    Prefer a local/manual file. Otherwise read only this instance directly from
    anonymous S3 without persisting raw Parquet. ``download=False`` is offline.
    No other instance or subtask is fetched.
    """
    _validate_subtask(subtask)
    return read_parquet(
        "fd",
        subtask,
        FD_TRACES_DIR,
        f"{instance_id}.parquet",
        version=version,
        data_root=data_root,
        download=download,
        columns=columns,
    )


def _validate_subtask(subtask: str) -> None:
    if subtask not in FD_SUBTASKS:
        raise ValueError(
            f"Unknown subtask {subtask!r}; expected one of {sorted(FD_SUBTASKS)}."
        )
