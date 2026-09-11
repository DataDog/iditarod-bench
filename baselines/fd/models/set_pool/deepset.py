import torch
import torch.nn as nn
from torch_geometric.utils import scatter

from baselines.fd.models.set_pool.base import SetPool

_AGGS = ("mean", "sum", "max")


class DeepSetPool(SetPool):
    """DeepSet pooling ``rho(agg_i phi(h_i))`` over each instance's trace set.

    ``segment`` tags each row of ``H`` with its instance. An instance with no traces pools to zeros.
    """

    requires_full_set = False  # commutative agg -> the trace forward streams it chunk by chunk

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float = 0.1,
        agg: str = "mean",
    ):
        super().__init__()
        if agg not in _AGGS:
            raise ValueError(f"Unknown agg {agg!r}; expected one of {_AGGS}")
        self.agg = agg
        self._out_dim = out_dim
        self._hidden = hidden_dim
        self.phi = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.rho = nn.Sequential(nn.Linear(hidden_dim, out_dim), nn.ReLU(), nn.Dropout(dropout))

    @classmethod
    def from_kwargs(cls, in_dim: int, hidden_dim: int, out_dim: int, **kwargs) -> "DeepSetPool":
        return cls(in_dim, hidden_dim, out_dim, dropout=kwargs["dropout"], agg=kwargs["agg"])

    @property
    def output_dim(self) -> int:
        return self._out_dim

    def forward(self, H: torch.Tensor, segment: torch.Tensor, n_segments: int) -> torch.Tensor:
        x = self.phi(H)
        pooled = scatter(x, segment, dim=0, dim_size=n_segments, reduce=self.agg)
        return self.rho(pooled)

    # -- streaming API: fold phi(h) per chunk so a step never holds all traces at once. All three aggs
    #    are commutative, so order does not matter and eval matches forward() (train redraws dropout).
    def begin(self, n_segments: int, device) -> dict:
        init = float("-inf") if self.agg == "max" else 0.0
        return {
            "acc": torch.full((n_segments, self._hidden), init, device=device),
            "cnt": torch.zeros(n_segments, device=device),
        }

    def phi_of(self, h_chunk: torch.Tensor) -> torch.Tensor:
        return self.phi(h_chunk)

    def update(self, state: dict, h_chunk: torch.Tensor, segment_chunk: torch.Tensor, n_segments: int) -> dict:
        return self.scatter_x(state, self.phi_of(h_chunk), segment_chunk, n_segments)

    def scatter_x(self, state: dict, x: torch.Tensor, segment_chunk: torch.Tensor, n_segments: int) -> dict:
        """Fold an already-``phi``'d chunk ``x`` into the running accumulator. Separate from ``update``
        so a checkpointed forward can compute ``x = phi(encode(...))`` inside the checkpoint and fold
        only the narrow ``x`` here, leaving the wide ``h`` inside."""
        chunk_cnt = scatter(
            torch.ones_like(segment_chunk, dtype=x.dtype), segment_chunk, dim=0, dim_size=n_segments, reduce="sum"
        )
        state["cnt"] = state["cnt"] + chunk_cnt
        if self.agg == "max":
            # scatter "max" returns 0 for segments absent from this chunk, so fold only the ones
            # present here (else a 0 clobbers a genuinely-negative running max).
            chunk_max = scatter(x, segment_chunk, dim=0, dim_size=n_segments, reduce="max")
            present = (chunk_cnt > 0).unsqueeze(1)
            state["acc"] = torch.where(present, torch.maximum(state["acc"], chunk_max), state["acc"])
        else:  # mean / sum: out-of-place add => each chunk is a distinct autograd node
            state["acc"] = state["acc"] + scatter(x, segment_chunk, dim=0, dim_size=n_segments, reduce="sum")
        return state

    def finish(self, state: dict) -> torch.Tensor:
        pooled = state["acc"]
        if self.agg == "mean":
            pooled = pooled / state["cnt"].clamp(min=1).unsqueeze(1)
        elif self.agg == "max":
            # Segments that never received a trace are still -inf, so zero them before rho.
            pooled = torch.where((state["cnt"] == 0).unsqueeze(1), torch.zeros_like(pooled), pooled)
        return self.rho(pooled)
