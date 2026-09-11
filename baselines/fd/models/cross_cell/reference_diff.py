import torch

from baselines.fd.data.splits import BASELINE_POST, BASELINE_PRE, NEW_POST
from baselines.fd.models.cross_cell.base import CrossCell

REFERENCE_CELL = BASELINE_PRE
CONTRAST_CELLS = (NEW_POST, BASELINE_POST)


class ReferenceDiffCrossCell(CrossCell):
    """Concatenate each contrast cell minus the shared reference cell."""

    def __init__(
        self,
        cells: tuple[str, ...],
        reference_cell: str = REFERENCE_CELL,
        contrast_cells: tuple[str, ...] = CONTRAST_CELLS,
    ) -> None:
        super().__init__()
        missing = [cell for cell in (reference_cell, *contrast_cells) if cell not in cells]
        if missing:
            raise ValueError(f"reference_diff needs cells {missing} which are not in {list(cells)}")
        self.cells = tuple(cells)
        self.reference_cell = reference_cell
        self.contrast_cells = tuple(contrast_cells)
        self.sentinel_cells = frozenset((reference_cell, *contrast_cells))

    def output_dim(self, per_cell_dims: dict[str, int], n_extras: int = 0) -> int:
        missing = [cell for cell in self.sentinel_cells if cell not in per_cell_dims]
        if missing:
            raise ValueError(
                f"reference_diff got no pooled width for cells {missing}, expected {list(self.sentinel_cells)}"
            )
        reference_dim = per_cell_dims[self.reference_cell]
        mismatched = {
            cell: per_cell_dims[cell]
            for cell in self.contrast_cells
            if per_cell_dims[cell] != reference_dim
        }
        if mismatched:
            raise ValueError(
                f"reference_diff needs equal pooled widths; reference {self.reference_cell!r} "
                f"has {reference_dim}, contrasts have {mismatched}"
            )
        return reference_dim * len(self.contrast_cells) + n_extras

    def forward(
        self,
        cell_vectors: dict[str, torch.Tensor],
        n: int,
        device: torch.device,
        extras: torch.Tensor | None = None,
    ) -> torch.Tensor:
        missing = [cell for cell in self.sentinel_cells if cell not in cell_vectors]
        if missing:
            raise ValueError(
                f"reference_diff got no vector for cells {missing}, expected {list(self.sentinel_cells)}"
            )

        reference = cell_vectors[self.reference_cell]
        reference_present = torch.isfinite(reference).all(dim=1, keepdim=True)
        safe_reference = torch.nan_to_num(reference)
        blocks = []
        for cell in self.contrast_cells:
            contrast = cell_vectors[cell]
            both_present = reference_present & torch.isfinite(contrast).all(dim=1, keepdim=True)
            difference = torch.nan_to_num(contrast) - safe_reference
            blocks.append(torch.where(both_present, difference, torch.zeros_like(difference)))
        if extras is not None:
            blocks.append(extras)
        return torch.cat(blocks, dim=1)
