import torch

from baselines.fd.models.cross_cell.base import CrossCell

VERSION_ERROR_DELTA = "version_error_delta"
_VED_OPTION = "concat_version_error_delta"  # the config-facing name, used in the error messages


class ConcatCrossCell(CrossCell):
    """Concatenate the per-cell vectors in a fixed cell order, then the scalar block if present.

    Inputs arrive present-masked, so an instance missing a cell contributes zeros, not a bias-shifted vector.
    """

    def __init__(self, cells: tuple[str, ...]) -> None:
        super().__init__()
        self.cells = tuple(cells)

    def output_dim(self, per_cell_dims: dict[str, int], n_extras: int = 0) -> int:
        return sum(per_cell_dims[c] for c in self.cells) + n_extras

    def forward(
        self,
        cell_vectors: dict[str, torch.Tensor],
        n: int,
        device: torch.device,
        extras: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Fail loudly on a missing cell rather than silently returning a short vector: output_dim
        # reserves a slot per cell, so a skipped key would leave the head reading misaligned columns.
        missing = [name for name in self.cells if name not in cell_vectors]
        if missing:
            raise ValueError(f"concat cross-cell got no vector for cells {missing}, expected all of {list(self.cells)}")
        parts = [cell_vectors[name] for name in self.cells]
        if extras is not None:
            parts.append(extras)
        return torch.cat(parts, dim=1)


class ConcatVersionErrorDelta(ConcatCrossCell):
    """``concat`` plus the data-layer scalar block, which must carry ``version_error_delta``.

    The delta is computed in the data layer, on raw hits and errors before channel projection.
    """

    def __init__(self, cells: tuple[str, ...], scalar_names: tuple[str, ...] = ()) -> None:
        super().__init__(cells)
        if VERSION_ERROR_DELTA not in scalar_names:
            raise ValueError(
                f"time_series_cross_cell={_VED_OPTION!r} needs {VERSION_ERROR_DELTA!r} in data.scalars, "
                f"got {list(scalar_names)}"
            )
        self.scalar_names = tuple(scalar_names)

    def forward(
        self,
        cell_vectors: dict[str, torch.Tensor],
        n: int,
        device: torch.device,
        extras: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if extras is None:
            raise ValueError(f"time_series_cross_cell={_VED_OPTION!r} requires the scalar block, got extras=None")
        return super().forward(cell_vectors, n, device, extras)
