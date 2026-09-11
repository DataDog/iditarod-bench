from __future__ import annotations

import math
from collections.abc import Iterator, Sequence

import torch
from torch.utils.data import Dataset
from torch.utils.data.distributed import DistributedSampler


class DistributedLoadBalancedSampler(DistributedSampler[int]):
    """Balance per-sample work across ranks within each synchronous global batch.

    The shuffled examples in every global batch stay unchanged. Only their assignment to
    ranks changes: larger samples are greedily placed on the currently least-loaded rank,
    while every rank keeps the same local batch cardinality required by DDP.

    Subclassing ``DistributedSampler`` tells Lightning that distribution is already handled,
    so it leaves this sampler intact and continues calling ``set_epoch`` normally.
    """

    def __init__(
        self,
        dataset: Dataset,
        loads: Sequence[int | float],
        batch_size: int,
        *,
        num_replicas: int | None = None,
        rank: int | None = None,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if len(loads) != len(dataset):
            raise ValueError(
                f"loads length ({len(loads)}) must match dataset length ({len(dataset)})"
            )
        normalized_loads = tuple(float(load) for load in loads)
        if any(not math.isfinite(load) or load < 0 for load in normalized_loads):
            raise ValueError("loads must contain only finite, non-negative values")

        super().__init__(
            dataset,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last,
        )
        self.loads = normalized_loads
        self.batch_size = batch_size

    def __iter__(self) -> Iterator[int]:
        indices = self._epoch_indices()
        rank_indices = self._indices_for_rank(indices)
        if len(rank_indices) != self.num_samples:
            raise AssertionError(
                f"Rank {self.rank} received {len(rank_indices)} samples; expected {self.num_samples}"
            )
        return iter(rank_indices)

    def _epoch_indices(self) -> list[int]:
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(len(self.dataset), generator=generator).tolist()
        else:
            indices = list(range(len(self.dataset)))

        if self.drop_last:
            return indices[: self.total_size]

        padding_size = self.total_size - len(indices)
        if padding_size == 0:
            return indices
        if not indices:
            raise RuntimeError("Cannot pad an empty dataset")
        repeats = math.ceil(padding_size / len(indices))
        return indices + (indices * repeats)[:padding_size]

    def _indices_for_rank(self, indices: list[int]) -> list[int]:
        if len(indices) != self.total_size:
            raise AssertionError(
                f"Number of indices ({len(indices)}) does not match total_size ({self.total_size})"
            )

        global_batch_size = self.batch_size * self.num_replicas
        rank_indices: list[int] = []
        for batch_number, start in enumerate(range(0, len(indices), global_batch_size)):
            global_batch = indices[start : start + global_batch_size]
            assignments = self._balance_global_batch(global_batch, batch_number)
            rank_indices.extend(assignments[self.rank])
        return rank_indices

    def _balance_global_batch(
        self,
        indices: list[int],
        batch_number: int,
    ) -> list[list[int]]:
        if len(indices) % self.num_replicas != 0:
            raise AssertionError(
                f"Global batch size ({len(indices)}) must be divisible by replicas ({self.num_replicas})"
            )

        local_size = len(indices) // self.num_replicas
        assignments: list[list[int]] = [[] for _ in range(self.num_replicas)]
        assigned_loads = [0.0] * self.num_replicas
        rank_offset = (self.epoch + batch_number) % self.num_replicas
        rank_priority = {
            (rank_offset + position) % self.num_replicas: position
            for position in range(self.num_replicas)
        }

        for index in sorted(indices, key=lambda item: -self.loads[item]):
            available_ranks = (
                rank
                for rank in range(self.num_replicas)
                if len(assignments[rank]) < local_size
            )
            target_rank = min(
                available_ranks,
                key=lambda rank: (assigned_loads[rank], rank_priority[rank]),
            )
            assignments[target_rank].append(index)
            assigned_loads[target_rank] += self.loads[index]
        return assignments
