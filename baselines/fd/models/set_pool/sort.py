import torch
from torch_geometric.utils import to_dense_batch

from baselines.fd.models.set_pool.base import SetPool

SIDES = ("upper", "lower", "both")
_CHUNK = 64
# float64 for the same reason as tail_exceedance: a downstream threshold comparison must shift by an
# ulp rather than flip a whole trace. float32 -> float64 -> float32 round-trips exactly.
_COMPUTE_DTYPE = torch.float64


class SortPool(SetPool):
    """A bag to its per-dimension order statistics, truncated to ``top_k`` per retained side.

    Each dimension is sorted INDEPENDENTLY, which is what lets a per-dimension threshold count be exact.
    """

    requires_full_set = True   # order statistics are not a streaming reduction

    def __init__(self, in_dim: int, top_k: int | None, side: str = "upper", chunk: int = _CHUNK):
        super().__init__()
        if top_k is None:
            raise ValueError(
                "SortPool needs an explicit set_pool_top_k: the pool is built before any batch is "
                "seen, so it cannot derive a budget from the observed bag sizes."
            )
        if int(top_k) < 1:
            raise ValueError(f"set_pool_top_k must be >= 1, got {top_k}")
        if side not in SIDES:
            raise ValueError(f"set_pool_side must be one of {SIDES}, got {side!r}")
        self._in_dim = int(in_dim)
        self.top_k = int(top_k)
        self.side = side
        self.chunk = int(chunk)

    @classmethod
    def from_kwargs(cls, in_dim: int, hidden_dim: int, out_dim: int, **kwargs) -> "SortPool":
        return cls(in_dim, top_k=kwargs.get("top_k"), side=kwargs.get("side", "upper"))

    @property
    def n_blocks(self) -> int:
        return 2 if self.side == "both" else 1

    @property
    def output_dim(self) -> int:
        # Two trailers: the bag size, which turns a retained count into a rate and tells an absent cell
        # from a cell of zeros, and the per-dimension non-NaN count, which keeps the complement
        # ``above = n_valid - below`` right since a NaN counts in the denominator but never exceeds.
        return self.n_blocks * self.top_k * self._in_dim + 1 + self._in_dim

    def forward(self, H: torch.Tensor, segment: torch.Tensor, n_segments: int) -> torch.Tensor:
        # to_dense_batch places row i at i - cum_count[segment[i]], which only groups correctly when
        # rows arrive in non-decreasing instance order.
        assert segment.numel() == 0 or bool((segment[1:] >= segment[:-1]).all()), \
            "SortPool: segment must be sorted ascending by instance index"
        src = H.to(_COMPUTE_DTYPE)
        blocks = src.new_zeros(n_segments, self.n_blocks, self.top_k, self._in_dim)
        sizes = src.new_zeros(n_segments)
        n_valid = src.new_zeros(n_segments, self._in_dim)
        for lo in range(0, n_segments, self.chunk):
            hi = min(lo + self.chunk, n_segments)
            take = (segment >= lo) & (segment < hi)
            if not bool(take.any()):
                continue
            # Densified in instance chunks, because padding a whole batch to the largest bag is what
            # actually blows up memory once traces are uncapped.
            dense, mask = to_dense_batch(src[take], segment[take] - lo, batch_size=hi - lo)
            # A NaN never exceeds a threshold, so it is ordered out with the padding rather than left
            # to win a topk slot ahead of a real value. It still counts in the bag size.
            absent = ~mask.unsqueeze(-1) | dense.isnan()
            sizes[lo:hi] = mask.sum(dim=1).to(src.dtype)
            n_valid[lo:hi] = (~absent).sum(dim=1).to(src.dtype)
            kk = min(self.top_k, dense.shape[1])
            rank = torch.arange(kk, device=src.device).view(1, kk, 1)
            keep = rank < (~absent).sum(dim=1).unsqueeze(1)
            for b, largest in enumerate(self._largest_flags()):
                # Ordered-out slots go to the losing infinity so topk never selects them, then the
                # ranks past the real values are zeroed, since an infinity poisons the arithmetic.
                fill = float("-inf") if largest else float("inf")
                vals = dense.masked_fill(absent, fill).topk(kk, dim=1, largest=largest).values
                blocks[lo:hi, b, :kk] = torch.where(keep, vals, torch.zeros_like(vals))
        out = torch.cat([blocks.reshape(n_segments, -1), sizes.unsqueeze(1), n_valid], dim=1)
        return self._checked_cast(out, sizes, n_valid, H.dtype)

    def _checked_cast(self, out, sizes, n_valid, dtype: torch.dtype) -> torch.Tensor:
        """Emit in the embedding dtype, refusing if that would round a count: bfloat16 carries 8
        mantissa bits, so it holds integers exactly only to 256, and a rounded bag size silently
        drops a rank and turns a saturated count into a certified one."""
        cast = out.to(dtype)
        counts = torch.cat([sizes.unsqueeze(1), n_valid], dim=1)
        if not torch.equal(cast[:, -counts.shape[1]:].to(counts.dtype), counts):
            raise ValueError(
                f"SortPool cannot emit exact bag sizes in {dtype}: a count up to {int(sizes.max())} "
                f"does not round-trip. Use a wider embedding dtype, or lower traces_per_cell."
            )
        return cast

    def _largest_flags(self) -> tuple[bool, ...]:
        """Which extreme each emitted block holds, in layout order."""
        if self.side == "upper":
            return (True,)
        if self.side == "lower":
            return (False,)
        return (True, False)
