from pathlib import Path

import pandas as pd

from iditarod.config import (
    FD_LABELS_DIR,
    FD_TIME_SERIES_DIR,
    FD_SUBTASKS,
    FD_TRACES_DIR,
    TEST_FILE,
    TRAIN_FILE,
)
from iditarod.io import read_parquet

TIME_SERIES_FILE = "time_series.parquet"


def load_fd_data(
    subtask: str,
    version: str | None = None,
    *,
    data_root: str | Path | None = None,
    download: bool = True,
) -> dict[str, pd.DataFrame]:
    """Load FD labels and time series for one subtask from a local tree or Hugging Face.

    Missing files are read directly from Hugging Face unless ``download=False``.
    No raw files are cached. Traces are loaded separately, per instance, and never
    fetched here, since time-series baselines only need labels and time series.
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

    time_series_df = read(FD_TIME_SERIES_DIR, TIME_SERIES_FILE)
    print(f"  time series:  {len(time_series_df):>6,} (instance, version) series")

    return {
        "train_labels": train_df,
        "test_labels": test_df,
        "time_series": time_series_df,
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
    Hugging Face without persisting raw Parquet. ``download=False`` is offline.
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
