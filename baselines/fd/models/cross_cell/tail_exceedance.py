import logging

import torch
import torch.nn as nn

from baselines.fd.data.splits import BASELINE_POST, BASELINE_PRE, NEW_POST
from baselines.fd.models.cross_cell.base import CrossCell
from baselines.fd.models.set_pool.base import as_levels

logger = logging.getLogger(__name__)

REFERENCE_CELL = BASELINE_PRE
# Order is the emitted block order, so it fixes the column layout the head reads.
CONTRAST_CELLS = (NEW_POST, BASELINE_POST)
# How the per-level exceedance rates collapse into the emitted block.
LEVEL_AGGS = ("concat", "mean", "max")
# Thresholds and comparisons run in float64 though traces arrive as float32: a float32 quantile rounds
# to a different value, and a strict ">" then flips a trace, moving a rate by a whole 1/bag_size.
# Contrast bags are often 4 to 16 traces, so that is a swing of 0.25 to 0.06, not a rounding wobble.
_COMPUTE_DTYPE = torch.float64


class TailExceedanceCrossCell(CrossCell):
    """Per dimension, the rate at which a cell's traces exceed the reference cell's ``q`` quantile.

    Reads the order statistics a ``sort`` set pool emits, exact whenever the retained budget covers
    the bag. One block per contrast cell, none for the reference, so the head forms any difference.
    """

    def __init__(
        self,
        cells: tuple[str, ...],
        in_dim: int,
        q: float | None = None,
        top_k: int | None = None,
        side: str = "upper",
        reference_pool: str = "sort",
        reference_cell: str = REFERENCE_CELL,
        contrast_cells: tuple[str, ...] = CONTRAST_CELLS,
        tau: float = 0.0,
        level_agg: str = "concat",
        level_side: str | list | tuple | None = None,
    ) -> None:
        super().__init__()
        # Levels and their directions come back as sorted PAIRS, so the written order cannot swap them.
        # The direction is per level and is NOT the pool's ``side``, which only picks the
        # order-statistic block that certifies a count.
        self.q, self.level_side = as_levels(
            q, level_side, "tail_exceedance (tail_exceedance_q / tail_exceedance_side)")
        if level_agg not in LEVEL_AGGS:
            raise ValueError(f"tail_exceedance level_agg must be one of {sorted(LEVEL_AGGS)}, got {level_agg!r}")
        # How several levels become the emitted block. "concat" widens it by len(q), which on a small
        # train set dilutes the informative columns, so "mean" and "max" keep the single-level width.
        self.level_agg = level_agg
        if top_k is None or int(top_k) < 1:
            raise ValueError(
                f"tail_exceedance needs the sort pool's set_pool_top_k, got {top_k}. Configs written before "
                "tail_exceedance read a pool have neither key: add `set_pool: sort` and `set_pool_top_k`. "
                "Set top_k = data.traces_per_cell to be exact by construction. Uncapped, no finite "
                "budget is exact, so pick one large enough for the tail and watch for the saturation "
                "warning."
            )
        missing = [c for c in (reference_cell, *contrast_cells) if c not in cells]
        if missing:
            raise ValueError(f"tail_exceedance needs cells {missing} which are not in {list(cells)}")
        self.cells = tuple(cells)
        # The ENCODER width, not the pooled width: it sizes the emitted block and parses the layout.
        self.in_dim = int(in_dim)
        self.top_k = int(top_k)
        self.side = side
        self.reference_pool = reference_pool
        self.n_blocks = 2 if side == "both" else 1
        self.reference_cell = reference_cell
        self.contrast_cells = tuple(contrast_cells)
        # Straight-through width. 0 = the plain hard indicator (no gradient). Above 0 the FORWARD is
        # still hard and only the BACKWARD is a sigmoid of this width, so emitted values never move.
        self.tau = float(tau)
        if self.tau < 0:
            raise ValueError(f"tail_exceedance tau must be >= 0, got {tau}")
        self._warned_saturation = False
        # Zero-size buffer so ``.to(dtype)`` / ``.double()`` are observable: the empty-batch fallbacks
        # have no input tensor to take a dtype from, and defaulting to fp32 breaks autocast runs.
        self.register_buffer("_probe", torch.zeros(0), persistent=False)

    def output_dim(self, per_cell_dims: dict[str, int], n_extras: int = 0) -> int:
        want_ref = self._reference_width()
        want_con = self.n_blocks * self.top_k * self.in_dim + 1 + self.in_dim
        for cell, want in [(self.reference_cell, want_ref)] + [(c, want_con) for c in self.contrast_cells]:
            got = per_cell_dims.get(cell)
            if got != want:
                raise ValueError(
                    f"tail_exceedance expects cell {cell!r} pooled to width {want}, got {got}. Contrast "
                    f"cells need set_pool=sort (top_k={self.top_k}, side={self.side!r}) and the reference "
                    f"needs {self.reference_pool!r} at q={list(self.q)}. A projector must run per trace, "
                    "before the pool."
                )
        return self.in_dim * len(self.contrast_cells) * self._levels_emitted() + n_extras

    def _levels_emitted(self) -> int:
        """Concat keeps one block per level, a reduction keeps the single-level width."""
        return len(self.q) if self.level_agg == "concat" else 1

    def _reference_width(self) -> int:
        """The reference pool emits one quantile block per level plus a spread, or a contrast layout."""
        if self.reference_pool == "quantile_scale":
            return (len(self.q) + 1) * self.in_dim
        return self.n_blocks * self.top_k * self.in_dim + 1 + self.in_dim

    def forward(
        self,
        cell_vectors: dict[str, torch.Tensor],
        n: int,
        device: torch.device,
        extras: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out_dtype = self._probe.dtype
        width = self.in_dim * len(self.contrast_cells) * self._levels_emitted()
        ref = cell_vectors.get(self.reference_cell)
        if ref is None:
            out = torch.zeros(n, width, device=device, dtype=out_dtype)
            return out if extras is None else torch.cat([out, extras], dim=1)
        # Let nanquantile find the thresholds on the retained values. Interpolating the order
        # statistics by hand differs by an ulp, and a strict ">" then flips a whole trace.
        thr, scale = self._threshold(ref, n)

        # Cell-major, level-minor, so a single level reproduces the original column layout exactly.
        blocks = []
        for name in self.contrast_cells:
            got = cell_vectors.get(name)
            if got is None:
                blocks.append(torch.zeros(n, self.in_dim * self._levels_emitted(),
                                          device=device, dtype=out_dtype))
                continue
            per_level = [_finite(self._rate(got, n, thr[j], scale, self.level_side[j]))
                         for j in range(len(self.q))]
            blocks.extend(self._collapse(per_level, out_dtype))
        if extras is not None:
            blocks.append(extras)
        return torch.cat(blocks, dim=1)

    def _collapse(self, per_level: list[torch.Tensor], out_dtype: torch.dtype) -> list[torch.Tensor]:
        """One cell's per-level rates to the emitted block(s), in ascending level order."""
        if self.level_agg == "concat":
            return [x.to(out_dtype) for x in per_level]
        stacked = torch.stack(per_level, dim=0)
        agg = stacked.mean(dim=0) if self.level_agg == "mean" else stacked.amax(dim=0)
        return [agg.to(out_dtype)]

    def _threshold(self, ref: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Thresholds as ``(n_levels, n, in_dim)``, plus the straight-through width tau may ask for."""
        n_q = len(self.q)
        if self.reference_pool == "quantile_scale":
            x = ref.to(_COMPUTE_DTYPE)
            width = n_q * self.in_dim
            # The pool emits level-major within each row, so undo that into a leading level axis.
            thr = x[:, :width].view(n, n_q, self.in_dim).permute(1, 0, 2)
            return thr, (x[:, width:] if self.tau > 0 else None)
        # A sort pool hands over order statistics, so nanquantile runs here instead. Interpolating them
        # by hand differs by an ulp, which flips a whole trace under a strict ">".
        ref_vals, n_valid = self._retained(ref, n)
        levels = torch.tensor(self.q, dtype=ref_vals.dtype, device=ref_vals.device)
        thr = torch.nanquantile(ref_vals, levels, dim=1)
        return thr, (self._reference_scale(ref_vals) if self.tau > 0 else None)

    def _rate(
        self, pooled: torch.Tensor, n: int, thr: torch.Tensor, scale: torch.Tensor | None,
        direction: str = ">",
    ) -> torch.Tensor:
        """Per-dimension rate of values on ``direction``'s side of the threshold."""
        vals, m, n_valid = self._split(pooled, n)
        valid = self._valid(n_valid)
        t = thr.unsqueeze(1)
        k = self.top_k
        hits = sat = None
        # A count is certified by the block ordered TOWARDS the direction: the k largest for ">", the
        # k smallest for "<". Block 0 is the k largest, block -1 the k smallest (the same one when the
        # pool emitted only a single block, which still certifies once the budget covers the bag).
        primary, opposite = (0, -1) if direction == ">" else (-1, 0)
        if self.side in ("upper", "both") or direction == "<":
            hits = (self._indicator(vals[:, primary], t, scale, direction) * valid).sum(dim=1)
            sat = (n_valid > k) & (hits >= k)
        if self.side == "both" or (self.side == "lower" and direction == ">"):
            # The opposite block counts the complement, which is exact exactly where the first block
            # saturates. Against the non-NaN count, since a NaN satisfies neither direction.
            miss = ((1.0 - self._indicator(vals[:, opposite], t, scale, direction)) * valid).sum(dim=1)
            alt, sat_alt = n_valid - miss, (n_valid > k) & (miss >= k)
            hits, sat = (alt, sat_alt) if hits is None else (
                torch.where(sat, alt, hits), sat & sat_alt)
        self._warn_saturated(sat)
        # The denominator is the WHOLE bag, not the non-NaN count, so a NaN trace dilutes the rate.
        rate = hits / m.unsqueeze(-1).clamp(min=1.0)
        return torch.where(m.unsqueeze(-1) > 0, rate, torch.zeros_like(rate))

    def _retained(self, pooled: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The retained values with padding masked to NaN, which is all nanquantile needs.

        Their order does not matter: nanquantile sorts internally, so the emitted descending block
        gives the same threshold as an ascending one, bit for bit.
        """
        vals, _, n_valid = self._split(pooled, n)
        # How many slots hold a value, per dimension: the pool orders NaNs out, and past the budget
        # only part of the bag is retained, so this covers that window and _warn_saturated says so.
        held = torch.minimum(n_valid, torch.full_like(n_valid, float(self.top_k)))
        rank = torch.arange(self.top_k, device=pooled.device).view(1, -1, 1)
        self._warn_saturated(n_valid > self.top_k)
        block = vals[:, 0]
        return torch.where(rank < held.unsqueeze(1), block, torch.full_like(block, float("nan"))), n_valid

    def _split(self, pooled: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Parse the sort-pool layout into ``(n, blocks, top_k, in_dim)`` values, the bag size and
        the per-dimension non-NaN count."""
        expected = self.n_blocks * self.top_k * self.in_dim + 1 + self.in_dim
        if pooled.shape[1] != expected:
            raise ValueError(
                f"tail_exceedance expected a sort-pool block of width {expected}, got {pooled.shape[1]}"
            )
        x = pooled.to(_COMPUTE_DTYPE)
        width = self.n_blocks * self.top_k * self.in_dim
        return (x[:, :width].view(n, self.n_blocks, self.top_k, self.in_dim),
                x[:, width], x[:, width + 1:])

    def _valid(self, n_valid: torch.Tensor) -> torch.Tensor:
        """Which retained ranks hold a real value, per dimension, from the emitted non-NaN counts."""
        return torch.arange(self.top_k, device=n_valid.device).view(1, -1, 1) < n_valid.unsqueeze(1)

    def _indicator(self, v: torch.Tensor, thr: torch.Tensor, scale: torch.Tensor | None,
                   direction: str = ">") -> torch.Tensor:
        """Strict ``>`` or ``<`` in the forward, optionally a sigmoid in the backward only, so the value
        is the exact count either way and ``tau`` reaches only a trainable encoder, never the block."""
        hard = (v > thr if direction == ">" else v < thr).to(_COMPUTE_DTYPE)
        if self.tau == 0.0 or scale is None:
            return hard
        # A NaN threshold or scale (empty reference bag) must not enter the graph, not merely the
        # output: masking the result afterwards still lets the NaN branch contribute a NaN derivative.
        ok = torch.isfinite(thr)
        safe_thr = torch.where(ok, thr, torch.zeros_like(thr))
        safe_scale = torch.nan_to_num(scale.unsqueeze(1), nan=1.0, posinf=1.0, neginf=1.0)
        # The gradient must push the SAME way the hard comparison points, so "<" flips the argument.
        gap = (v - safe_thr) if direction == ">" else (safe_thr - v)
        soft = torch.sigmoid(gap / (self.tau * safe_scale))
        soft = torch.where(ok, soft, torch.zeros_like(soft))
        return soft + (hard - soft).detach()

    def _reference_scale(self, ref_vals: torch.Tensor) -> torch.Tensor:
        """Per-instance spread of the reference bag, DETACHED so the encoder cannot game the width by
        shrinking the reference instead of separating the cells."""
        mean = ref_vals.nanmean(dim=1, keepdim=True)
        var = ((ref_vals - mean) ** 2).nanmean(dim=1)
        return var.clamp(min=1e-12).sqrt().clamp(min=1e-6).detach()

    def _warn_saturated(self, sat: torch.Tensor) -> None:
        """Say it once when the budget was too small to certify a count, rather than failing silently."""
        if self._warned_saturation or not bool(sat.any()):
            return
        self._warned_saturation = True
        logger.warning(
            "tail_exceedance: set_pool_top_k=%d is too small to count exactly on some bags (side=%r), so "
            "those rates are approximate. Cap data.traces_per_cell at or below top_k to make the "
            "count exact by construction.", self.top_k, self.side,
        )


def _finite(x: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
