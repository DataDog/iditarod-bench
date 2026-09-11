import torch
from torch_geometric.utils import to_dense_batch

from baselines.fd.models.set_pool.base import SetPool, as_quantiles

_CHUNK = 64
# Same float64 reasoning as the tail statistic: a float32 quantile rounds to a different value, and a
# strict ">" downstream then flips a whole trace rather than shifting by an ulp.
_COMPUTE_DTYPE = torch.float64


class QuantileScalePool(SetPool):
    """A bag to its per-dimension quantile(s) and spread: one block per level, then one spread.

    The spread comes out DETACHED: a consumer that divides by it would otherwise let the encoder widen
    its own tolerance by shrinking this bag instead of doing the work.
    """

    requires_full_set = True   # a quantile is not a streaming reduction

    def __init__(self, in_dim: int, q: float | list | tuple | None = None, chunk: int = _CHUNK):
        super().__init__()
        self.q = as_quantiles(q, "QuantileScalePool")
        self._in_dim = int(in_dim)
        self.chunk = int(chunk)

    @classmethod
    def from_kwargs(cls, in_dim: int, hidden_dim: int, out_dim: int, **kwargs) -> "QuantileScalePool":
        return cls(in_dim, q=kwargs.get("q"))

    @property
    def output_dim(self) -> int:
        return (len(self.q) + 1) * self._in_dim   # one block per level, then the spread

    def forward(self, H: torch.Tensor, segment: torch.Tensor, n_segments: int) -> torch.Tensor:
        # to_dense_batch places row i at i - cum_count[segment[i]], which only groups correctly when
        # rows arrive in non-decreasing instance order.
        assert segment.numel() == 0 or bool((segment[1:] >= segment[:-1]).all()), \
            "QuantileScalePool: segment must be sorted ascending by instance index"
        src = H.to(_COMPUTE_DTYPE)
        out = src.new_full((n_segments, self.output_dim), float("nan"))
        levels = torch.tensor(self.q, dtype=_COMPUTE_DTYPE, device=H.device)
        width = len(self.q) * self._in_dim
        for lo in range(0, n_segments, self.chunk):
            hi = min(lo + self.chunk, n_segments)
            take = (segment >= lo) & (segment < hi)
            if not bool(take.any()):
                continue
            # Densified in instance chunks, because padding a whole batch to the largest bag is what
            # actually blows up memory once traces are uncapped.
            dense, mask = to_dense_batch(src[take], segment[take] - lo, batch_size=hi - lo)
            bag = dense.masked_fill(~mask.unsqueeze(-1) | dense.isnan(), float("nan"))
            # nanquantile puts the level axis first, so move it next to the dims it belongs to.
            qs = torch.nanquantile(bag, levels, dim=1)
            out[lo:hi, :width] = qs.permute(1, 0, 2).reshape(hi - lo, width)
            out[lo:hi, width:] = self._spread(bag)
        # An empty bag leaves NaN on purpose: it says "no reference", which a zero cannot.
        return out.to(H.dtype)

    def _spread(self, bag: torch.Tensor) -> torch.Tensor:
        """Per-dimension standard deviation, floored and detached so it can only scale, never learn."""
        mean = bag.nanmean(dim=1, keepdim=True)
        var = ((bag - mean) ** 2).nanmean(dim=1)
        return var.clamp(min=1e-12).sqrt().clamp(min=1e-6).detach()
