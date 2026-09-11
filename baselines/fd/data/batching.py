import pandas as pd
from torch.utils.data import DataLoader, Dataset


class IndexDataset(Dataset):
    """Yields row indices. The split object owns the tensors and does the real work in ``collate``."""

    def __init__(self, n: int):
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> int:
        return i


def index_loader(n: int, collate_fn, *, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    """Loader over row indices for a split of ``n`` rows."""
    return DataLoader(
        IndexDataset(n), batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        persistent_workers=num_workers > 0, collate_fn=collate_fn,
    )


def subsample(labels: pd.DataFrame, fraction: float) -> pd.DataFrame:
    """Deterministic prefix, not a random sample, so data_fraction yields cache-stable contents."""
    return labels.iloc[: max(1, int(len(labels) * fraction))].reset_index(drop=True)
