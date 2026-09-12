from baselines.fd.models.cross_cell.base import CrossCell
from baselines.fd.models.cross_cell.concat import ConcatCrossCell, ConcatVersionErrorDelta
from baselines.fd.models.cross_cell.reference_diff import ReferenceDiffCrossCell
from baselines.fd.models.cross_cell.tail_exceedance import TailExceedanceCrossCell

# Two registries, not one: the time-series variant reads a scalar block that has no trace-side meaning,
# and tail_exceedance reads a trace-side sort-pool layout.
TRACE_CROSS_CELLS: dict[str, type[CrossCell]] = {
    "concat": ConcatCrossCell,
    "reference_diff": ReferenceDiffCrossCell,
    "tail_exceedance": TailExceedanceCrossCell,
}

TIME_SERIES_CROSS_CELLS: dict[str, type[CrossCell]] = {
    "concat": ConcatCrossCell,
    "concat_version_error_delta": ConcatVersionErrorDelta,
}

# Per-class ctor knobs, so a new option declares its own without widening a shared signature.
_ACCEPTED: dict[type[CrossCell], set[str]] = {
    ConcatCrossCell: set(),
    ConcatVersionErrorDelta: {"scalar_names"},
    ReferenceDiffCrossCell: {"reference_cell", "contrast_cells"},
    TailExceedanceCrossCell: {"in_dim", "q", "top_k", "side", "reference_pool", "reference_cell", "contrast_cells", "tau", "level_agg", "level_side"},
}

__all__ = [
    "CrossCell",
    "ConcatCrossCell",
    "ConcatVersionErrorDelta",
    "ReferenceDiffCrossCell",
    "TailExceedanceCrossCell",
    "TRACE_CROSS_CELLS",
    "TIME_SERIES_CROSS_CELLS",
    "build_trace_cross_cell",
    "build_time_series_cross_cell",
]


def build_trace_cross_cell(name: str, cells: tuple[str, ...], **kwargs) -> CrossCell:
    """Build the trace-side cross-cell aggregation by registry name."""
    return _build(TRACE_CROSS_CELLS, "trace_cross_cell", name, cells, **kwargs)


def build_time_series_cross_cell(name: str, cells: tuple[str, ...], **kwargs) -> CrossCell:
    """Build the time-series-side cross-cell aggregation by registry name."""
    return _build(TIME_SERIES_CROSS_CELLS, "time_series_cross_cell", name, cells, **kwargs)


def _build(registry: dict, field: str, name: str, cells: tuple[str, ...], **kwargs) -> CrossCell:
    if name not in registry:
        raise ValueError(f"Unknown {field} {name!r}; expected one of {sorted(registry)}")
    cls = registry[name]
    accepted = _ACCEPTED[cls]
    return cls(cells, **{k: v for k, v in kwargs.items() if k in accepted})
