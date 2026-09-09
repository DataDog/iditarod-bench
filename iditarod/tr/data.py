from pathlib import Path

import pandas as pd

from iditarod.config import (
    CORPUS,
    QRELS,
    QUERIES,
    QUERIES_FILE,
    TEST_FILE,
    TRACES_FILE,
    TRAIN_FILE,
)
from iditarod.io import read_parquet


def load_tr_data(
    B: int,
    version: str | None = None,
    *,
    data_root: str | Path | None = None,
    download: bool = True,
    trace_columns: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Read local or anonymous public TR Parquet without persisting raw files.

    Only the requested budget's qrels are loaded. ``trace_columns`` projects
    local and remote reads. Use ``download=False`` to require local files.
    """

    def read(*parts: str, columns: list[str] | None = None) -> pd.DataFrame:
        return read_parquet(
            "tr",
            *parts,
            version=version,
            data_root=data_root,
            download=download,
            columns=columns,
        )

    traces_df = read(CORPUS, TRACES_FILE, columns=trace_columns)
    print(f"  traces:      {len(traces_df):>7,} spans")

    queries_df = read(QUERIES, QUERIES_FILE)
    print(f"  queries:     {len(queries_df):>7,}")

    train_qrels_df = read(*QRELS.format(B=B).split("/"), TRAIN_FILE)
    print(f"  train qrels: {len(train_qrels_df):>7,} pairs")

    test_qrels_df = read(*QRELS.format(B=B).split("/"), TEST_FILE)
    print(f"  test qrels:  {len(test_qrels_df):>7,} pairs")

    return {
        "traces": traces_df,
        "queries": queries_df,
        "train_qrels": train_qrels_df,
        "test_qrels": test_qrels_df,
    }
