import torch
import torch.nn as nn
from torch_geometric.utils import to_dense_batch

from baselines.fd.models.set_pool.base import SetPool


class SetTransformerPool(SetPool):
    """Attention-based permutation-invariant set pooling: input proj, ISAB x L, PMA(1 seed), rho.

    Unlike DeepSet it models inter-trace interactions, so it needs the whole set at once.
    """

    requires_full_set = True

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_heads: int = 4,
        num_inducing: int = 32,
        num_layers: int = 2,
        layer_norm: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        if num_heads < 1 or hidden_dim % num_heads != 0:
            raise ValueError(f"set_pool_hidden ({hidden_dim}) must be a positive multiple of num_heads ({num_heads})")
        if num_inducing < 1:
            raise ValueError(f"set_pool_num_inducing must be >= 1, got {num_inducing}")
        self._out_dim = out_dim
        self.input_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.encoder = nn.ModuleList(
            [_ISAB(hidden_dim, num_heads, num_inducing, layer_norm, dropout) for _ in range(num_layers)]
        )
        self.pma = _PMA(hidden_dim, num_heads, 1, layer_norm, dropout)
        self.rho = nn.Sequential(nn.Linear(hidden_dim, out_dim), nn.ReLU(), nn.Dropout(dropout))

    @classmethod
    def from_kwargs(cls, in_dim: int, hidden_dim: int, out_dim: int, **kwargs) -> "SetTransformerPool":
        return cls(
            in_dim, hidden_dim, out_dim, num_heads=kwargs["num_heads"],
            num_inducing=kwargs["num_inducing"], num_layers=kwargs["num_layers"],
            layer_norm=kwargs["layer_norm"], dropout=kwargs["dropout"],
        )

    @property
    def output_dim(self) -> int:
        return self._out_dim

    def forward(self, H: torch.Tensor, segment: torch.Tensor, n_segments: int) -> torch.Tensor:
        # to_dense_batch groups by ascending segment, so the flat bag must be sorted by instance
        # (guaranteed by the trace collate). Assert it, since an unsorted bag silently mis-groups.
        assert segment.numel() == 0 or bool((segment[1:] >= segment[:-1]).all()), \
            "SetTransformerPool: segment must be sorted ascending by instance index"
        x = self.input_proj(H)  # (total_traces, hidden), projected flat so densifying never pads at full width
        dense, mask = to_dense_batch(x, segment, batch_size=n_segments)  # (n, Nmax, hidden), (n, Nmax) bool
        out = x.new_zeros(n_segments, self._out_dim)
        # Run attention ONLY on non-empty sets: an instance with 0 traces in this cell has an all-padding
        # row, and attending over an all-masked key set yields NaN (incl. NaN grads). Its output stays 0.
        nonempty = mask.any(dim=1)
        if bool(nonempty.any()):
            d = dense[nonempty]
            kpm = ~mask[nonempty]  # True = padding to ignore
            for isab in self.encoder:
                d = isab(d, key_padding_mask=kpm)
            pooled = self.pma(d, key_padding_mask=kpm).squeeze(1)  # (m, hidden)
            out[nonempty] = self.rho(pooled)
        return out


class _ISAB(nn.Module):
    """Induced Set Attention Block: m learnable inducing points reduce self-attention to O(n*m).
    ``H = MAB(I, X)`` (inducing points attend to the set), then ``MAB(X, H)`` (set attends back)."""

    def __init__(self, dim: int, num_heads: int, num_inducing: int, layer_norm: bool, dropout: float):
        super().__init__()
        self.inducing = nn.Parameter(torch.empty(1, num_inducing, dim))
        nn.init.xavier_uniform_(self.inducing)
        self.mab0 = _MAB(dim, num_heads, layer_norm, dropout)
        self.mab1 = _MAB(dim, num_heads, layer_norm, dropout)

    def forward(self, X: torch.Tensor, key_padding_mask=None) -> torch.Tensor:
        h = self.mab0(self.inducing.expand(X.size(0), -1, -1), X, key_padding_mask=key_padding_mask)
        return self.mab1(X, h)  # H has no padding -> no mask on this side


class _PMA(nn.Module):
    """Pooling by Multihead Attention: k learnable seeds attend to the set -> k pooled vectors
    (the permutation-invariant readout, in place of a commutative agg)."""

    def __init__(self, dim: int, num_heads: int, num_seeds: int, layer_norm: bool, dropout: float):
        super().__init__()
        self.seeds = nn.Parameter(torch.empty(1, num_seeds, dim))
        nn.init.xavier_uniform_(self.seeds)
        self.mab = _MAB(dim, num_heads, layer_norm, dropout)

    def forward(self, X: torch.Tensor, key_padding_mask=None) -> torch.Tensor:
        return self.mab(self.seeds.expand(X.size(0), -1, -1), X, key_padding_mask=key_padding_mask)


class _MAB(nn.Module):
    """Multihead Attention Block (Set Transformer, Lee et al. 2019). O = LN(Q + MHA(Q,K,K)), then
    O = LN(O + rFF(O)), rFF a row-wise Linear+ReLU, all tensors ``dim``-wide. Deviates from the
    canonical explicit fc_q/k/v by using ``nn.MultiheadAttention``'s built-in projections plus a
    raw-Q residual, an equivalent post-LN block."""

    def __init__(self, dim: int, num_heads: int, layer_norm: bool, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.rff = nn.Sequential(nn.Linear(dim, dim), nn.ReLU())
        self.ln0 = nn.LayerNorm(dim) if layer_norm else nn.Identity()
        self.ln1 = nn.LayerNorm(dim) if layer_norm else nn.Identity()

    def forward(self, Q: torch.Tensor, K: torch.Tensor, key_padding_mask=None) -> torch.Tensor:
        a, _ = self.attn(Q, K, K, key_padding_mask=key_padding_mask, need_weights=False)
        O = self.ln0(Q + a)
        return self.ln1(O + self.rff(O))
