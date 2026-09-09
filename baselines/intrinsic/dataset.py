import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from baselines.trace_encoder.data.dataset import TraceDataset


class IntrinsicDataset(Dataset):
    """Label rows composed with a cached trace-feature store by ``trace_id``."""

    def __init__(
        self,
        labels: pd.DataFrame,
        trace_dataset: TraceDataset,
        class_to_index: dict[str, int],
        *,
        augment: bool = False,
        max_chunks_per_trace: int | None = None,
    ) -> None:
        missing = set(labels["trace_id"]) - set(trace_dataset.id_to_idx)
        if missing:
            raise ValueError(
                f"{len(missing)} labelled traces are absent from the feature store "
                f"(e.g. {sorted(missing)[:3]})"
            )
        unknown = set(labels["label"]) - set(class_to_index)
        if unknown:
            raise ValueError(f"Unknown labels: {sorted(unknown)}")

        self.labels_df = labels[["trace_id", "label"]].reset_index(drop=True)
        self._trace_dataset = trace_dataset
        self._trace_ids = self.labels_df["trace_id"].astype(str).to_numpy()
        self._labels = np.asarray(
            [class_to_index[label] for label in self.labels_df["label"]],
            dtype=np.int64,
        )
        self._augment = augment
        self._max_chunks_per_trace = max_chunks_per_trace

    def __len__(self) -> int:
        return len(self.labels_df)

    def __getitem__(self, index: int) -> tuple[str, int, object]:
        trace_id = str(self._trace_ids[index])
        sample = self._trace_dataset.get_by_id(trace_id, augment=self._augment)
        if (
            self._max_chunks_per_trace is not None
            and len(sample) > self._max_chunks_per_trace
        ):
            indices = np.sort(
                np.random.choice(
                    len(sample),
                    size=self._max_chunks_per_trace,
                    replace=False,
                )
            )
            sample = [sample[index] for index in indices]
        return trace_id, int(self._labels[index]), sample


class IntrinsicCollator:
    """Collate trace samples with only the dense graph structures the encoder consumes."""

    def __init__(self, trace_dataset: TraceDataset, dense_keep: frozenset[str]) -> None:
        self._trace_dataset = trace_dataset
        self._dense_keep = dense_keep

    def __call__(self, batch: list[tuple[str, int, object]]) -> dict:
        trace_ids, labels, samples = zip(*batch)
        return {
            "traces": self._trace_dataset.collate(
                list(samples),
                dense_keep=self._dense_keep,
            ),
            "labels": torch.tensor(labels, dtype=torch.long),
            "trace_ids": list(trace_ids),
        }
