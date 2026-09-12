from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class CrossCell(nn.Module, ABC):
    """Per-cell vectors to the single vector the head consumes.

    Every operator reads what the set pool emits: one needing individual traces asks for a pool that retains them.
    """

    @abstractmethod
    def output_dim(self, per_cell_dims: dict[str, int], n_extras: int = 0) -> int:
        """Head width, from each cell's pooled width. Resolved before any batch is seen."""

    @abstractmethod
    def forward(
        self,
        cell_vectors: dict[str, torch.Tensor],
        n: int,
        device: torch.device,
        extras: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Absent cells contribute zeros. ``device`` is explicit because an all-empty batch leaves
        no tensor to infer it from. ``extras`` carries the data-layer scalar block, time-series side only."""
