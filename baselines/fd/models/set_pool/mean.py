import torch
from torch_geometric.utils import scatter

from baselines.fd.models.set_pool.base import SetPool


class MeanPool(SetPool):
    """Parameter-free mean of the per-trace embeddings in each instance cell."""

    requires_full_set = False

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self._out_dim = in_dim
        self.register_buffer("_probe", torch.zeros(0), persistent=False)

    @classmethod
    def from_kwargs(cls, in_dim: int, hidden_dim: int, out_dim: int, **kwargs) -> "MeanPool":
        return cls(in_dim)

    @property
    def output_dim(self) -> int:
        return self._out_dim

    def forward(self, H: torch.Tensor, segment: torch.Tensor, n_segments: int) -> torch.Tensor:
        return scatter(H, segment, dim=0, dim_size=n_segments, reduce="mean")

    def begin(self, n_segments: int, device: torch.device) -> dict:
        return {"acc": None, "cnt": None, "n_segments": n_segments, "device": device}

    def phi_of(self, h_chunk: torch.Tensor) -> torch.Tensor:
        return h_chunk

    def update(
        self,
        state: dict,
        h_chunk: torch.Tensor,
        segment_chunk: torch.Tensor,
        n_segments: int,
    ) -> dict:
        return self.scatter_x(state, h_chunk, segment_chunk, n_segments)

    def scatter_x(
        self,
        state: dict,
        x: torch.Tensor,
        segment_chunk: torch.Tensor,
        n_segments: int,
    ) -> dict:
        chunk_sum = scatter(x, segment_chunk, dim=0, dim_size=n_segments, reduce="sum")
        chunk_cnt = scatter(
            torch.ones_like(segment_chunk, dtype=x.dtype),
            segment_chunk,
            dim=0,
            dim_size=n_segments,
            reduce="sum",
        )
        state["acc"] = chunk_sum if state["acc"] is None else state["acc"] + chunk_sum
        state["cnt"] = chunk_cnt if state["cnt"] is None else state["cnt"] + chunk_cnt
        return state

    def finish(self, state: dict) -> torch.Tensor:
        if state["acc"] is None:
            return torch.zeros(
                state["n_segments"],
                self.output_dim,
                device=state["device"],
                dtype=self._probe.dtype,
            )
        return state["acc"] / state["cnt"].clamp(min=1).unsqueeze(1)
