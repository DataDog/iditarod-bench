import torch
import torch.nn as nn
from torch_geometric.utils import scatter

from baselines.fd.models.set_pool.base import SetPool


class AttentionPool(SetPool):
    """Single-score attention-weighted pooling over each instance cell."""

    requires_full_set = True

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self._out_dim = out_dim
        self.score = nn.Linear(in_dim, 1)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    @classmethod
    def from_kwargs(cls, in_dim: int, hidden_dim: int, out_dim: int, **kwargs) -> "AttentionPool":
        return cls(in_dim, out_dim, dropout=kwargs["dropout"])

    @property
    def output_dim(self) -> int:
        return self._out_dim

    def forward(self, H: torch.Tensor, segment: torch.Tensor, n_segments: int) -> torch.Tensor:
        logits = self.score(H).squeeze(-1)
        segment_max = scatter(logits, segment, dim=0, dim_size=n_segments, reduce="max")
        weights = (logits - segment_max[segment]).exp()
        normalizer = scatter(weights, segment, dim=0, dim_size=n_segments, reduce="sum").clamp(min=1e-9)
        weights = weights / normalizer[segment]
        pooled = scatter(
            H * weights.unsqueeze(-1),
            segment,
            dim=0,
            dim_size=n_segments,
            reduce="sum",
        )
        counts = scatter(
            torch.ones_like(segment, dtype=H.dtype),
            segment,
            dim=0,
            dim_size=n_segments,
            reduce="sum",
        )
        return self.proj(pooled) * (counts > 0).unsqueeze(1)
