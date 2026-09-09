import torch
import torch.nn as nn

class IdentityTraceEncoder(nn.Module):
    """Identity passthrough for pre-computed trace vectors (STV, CRISP, etc.)."""

    def __init__(self, input_dim: int):
        super().__init__()
        self._output_dim = input_dim

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def forward(self, batch: torch.Tensor, ids: list[str] | None = None) -> torch.Tensor:
        return batch  # (B, input_dim) passthrough
