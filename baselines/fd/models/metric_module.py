import torch
import torch.nn as nn

class FDMetricModule(nn.Module):
    """Metric branch of the classifier: each cell's flattened raw target series plus the
    engineered scalars, concatenated in cell order and normalised. Layers are
    built by ``build()``, not here, because the block width is known only once the dm is set up.
    """

    def __init__(self, hparams, cells: tuple[str, ...]) -> None:
        super().__init__()
        # The run's resolved hyperparameters, shared with the owning classifier.
        self.hparams = hparams
        self.cells = tuple(cells)
        self.norm = None
        self.output_dim = 0
        self._metric_norm = "none"

    def build(self) -> None:
        """Construct the block norm and resolve ``output_dim``."""
        self.output_dim = self.hparams.feature_dim + self.hparams.n_scalars
        # Metric-block norm. Unset falls back to the input_norm bool. "standard" = a fixed train-stat
        # StandardScaler (batch-independent, filled in by fit_scaler). See the classifier's __init__ docs.
        mn = self.hparams.metric_norm or ("batchnorm" if self.hparams.input_norm else "none")
        self._metric_norm = mn
        if mn == "batchnorm":
            self.norm = nn.BatchNorm1d(self.output_dim)
        elif mn == "layernorm":
            self.norm = nn.LayerNorm(self.output_dim)
        elif mn == "standard":
            self.norm = nn.Identity()
            self.register_buffer("_feat_mean", torch.zeros(self.output_dim))
            self.register_buffer("_feat_std", torch.ones(self.output_dim))
            self.register_buffer("_stats_ready", torch.tensor(False))
        else:  # "none"
            self.norm = nn.Identity()

    def forward(self, batch: dict) -> torch.Tensor:
        """The batch's metric cells to one ``(n, output_dim)`` block."""
        cells = batch["metric_cells"] if "metric_cells" in batch else batch["cells"]
        raw = metric_block(cells, self.cells, batch["scalars"] if self.hparams.n_scalars else None)
        if self._metric_norm == "standard":
            return (raw - self._feat_mean) / self._feat_std
        return self.norm(raw)

    def needs_scaler_fit(self) -> bool:
        """True when this is a fixed-StandardScaler build whose train stats are not filled in yet
        (a resumed run restores them from the checkpoint buffers instead)."""
        return self._metric_norm == "standard" and not bool(self._stats_ready)

    def fit_scaler(self, train_set) -> None:
        """Fit the fixed StandardScaler's (mean, std) on the TRAIN metric cells directly: no trace
        loading, and batch-independent unlike a BatchNorm."""
        X = self._train_metric_matrix(train_set)
        mean = X.mean(0)
        std = X.std(0, unbiased=False)
        std = torch.where(std < 1e-6, torch.ones_like(std), std)
        self._feat_mean.copy_(mean.to(self._feat_mean.dtype))
        self._feat_std.copy_(std.to(self._feat_std.dtype))
        self._stats_ready.fill_(True)

    def _train_metric_matrix(self, train_set) -> torch.Tensor:
        """Build the (N, output_dim) train metric feature matrix EXACTLY as ``forward`` builds its
        block (per-cell present-masked flattened target + scalars), for the StandardScaler fit."""
        scalars = train_set.scalars if self.hparams.n_scalars else None
        return metric_block(train_set.cells, self.cells, scalars).double()


def metric_block(cells: dict, cell_names: tuple[str, ...], scalars: torch.Tensor | None) -> torch.Tensor:
    """Per-cell flattened target, present-masked, concatenated in cell order, then the scalar block.
    Masking zeroes the RAW target pre-norm, so an absent cell is a constant post-BatchNorm, not 0."""
    parts = [cells[n]["target"].flatten(1) * cells[n]["present"].unsqueeze(1) for n in cell_names]
    if scalars is not None:
        parts.append(scalars)
    return torch.cat(parts, dim=1)
