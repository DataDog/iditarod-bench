from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class SetPool(nn.Module, ABC):
    """One instance's bag of per-trace vectors to one fixed-size vector.
    ``requires_full_set = False`` also promises the streaming protocol, ``begin`` / ``phi_of`` /
    ``update`` / ``scatter_x`` / ``finish``, over chunks arriving in any order.
    """

    requires_full_set: bool = True

    @classmethod
    def from_kwargs(cls, in_dim: int, hidden_dim: int, out_dim: int, **kwargs) -> "SetPool":
        """Build from the resolved config bag, reading only the knobs this pool consumes."""
        raise NotImplementedError

    @property
    @abstractmethod
    def output_dim(self) -> int:
        """Width of the pooled vector, known at build time so the head can be sized."""

    @abstractmethod
    def forward(self, H: torch.Tensor, segment: torch.Tensor, n_segments: int) -> torch.Tensor:
        """``H`` is flat ragged ``(total_traces, in_dim)``, ``segment`` the ascending instance row.
        Returns ``(n_segments, output_dim)``, finite even for an instance with no traces."""


def as_quantiles(q: float | list | tuple | None, who: str) -> tuple[float, ...]:
    """One or several quantile levels, ascending and deduplicated so the emitted layout is canonical.

    Sorting matters: the level order fixes the column order the head reads, and two configs listing
    the same levels differently would otherwise train different models.
    """
    return as_levels(q, None, who)[0]


def as_levels(q: float | list | tuple | None, side: str | list | tuple | None,
              who: str) -> tuple[tuple[float, ...], tuple[str, ...]]:
    """Quantile levels with one comparison direction each, sorted TOGETHER by level.

    ``">"`` counts values above the level, ``"<"`` counts values below it, which is what makes a low
    level an extremeness rate near 0 instead of near 1. Without it, averaging or maxing a low level
    against a high one compares two quantities on opposite scales and the max always returns the low one.

    The levels and the directions have to be sorted as PAIRS. Sorting the levels alone would leave the
    directions on their original positions, so ``q: [0.975, 0.025]`` with ``side: [">", "<"]`` would
    silently come out as 0.025 counted above and 0.975 counted below, the reverse of what was written.
    """
    levels = _as_level_tuple(q, who)
    directions = _as_direction_tuple(side, len(levels), who)
    by_level: dict[float, str] = {}
    for level, direction in zip(levels, directions):
        if by_level.get(level, direction) != direction:
            raise ValueError(
                f"{who} lists level {level} twice with different sides, "
                f"{by_level[level]!r} and {direction!r}, so the intent is ambiguous")
        by_level[level] = direction
    ordered = sorted(by_level)
    return tuple(ordered), tuple(by_level[level] for level in ordered)


def _as_level_tuple(q: float | list | tuple | None, who: str) -> tuple[float, ...]:
    """Validated levels in the order they were written, so directions can still be paired to them."""
    if q is None:
        raise ValueError(f"{who} needs explicit quantile level(s), there is no safe default")
    levels = (q,) if isinstance(q, (int, float)) else tuple(q)
    if not levels:
        raise ValueError(f"{who} was given an empty quantile list")
    bad = [x for x in levels if not 0.0 < float(x) < 1.0]
    if bad:
        raise ValueError(f"{who} quantile levels must be in (0, 1), got {bad}")
    return tuple(float(x) for x in levels)


def _as_direction_tuple(side: str | list | tuple | None, n: int, who: str) -> tuple[str, ...]:
    """One direction per level, defaulting to ``">"`` and broadcasting a single stated direction."""
    if side is None:
        return (">",) * n
    given = (side,) if isinstance(side, str) else tuple(side)
    if len(given) == 1 and n > 1:
        given = given * n   # one direction stated, applied to every level
    if len(given) != n:
        raise ValueError(f"{who} needs one side per quantile level: {n} levels, {len(given)} sides")
    bad = [s for s in given if s not in (">", "<")]
    if bad:
        raise ValueError(f"{who} sides must each be '>' or '<', got {bad}")
    return tuple(given)
