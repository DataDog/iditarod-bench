import torch.nn as nn

from baselines.fd.models.set_pool.base import SetPool
from baselines.fd.models.set_pool.attention import AttentionPool
from baselines.fd.models.set_pool.deepset import DeepSetPool
from baselines.fd.models.set_pool.mean import MeanPool
from baselines.fd.models.set_pool.quantile_scale import QuantileScalePool
from baselines.fd.models.set_pool.set_transformer import SetTransformerPool
from baselines.fd.models.set_pool.sort import SortPool

SET_POOLS: dict[str, type[SetPool]] = {
    "attention": AttentionPool,
    "deepset": DeepSetPool,
    "mean": MeanPool,
    "set_transformer": SetTransformerPool,
    "sort": SortPool,
    "quantile_scale": QuantileScalePool,
}

# Resolved once here rather than in every pool's from_kwargs, so a new pool declares only its own
# knobs and no shared signature has to widen.
_DEFAULTS = {
    "dropout": 0.1,
    "agg": "mean",
    "num_heads": 4,
    "num_inducing": 32,
    "num_layers": 2,
    "layer_norm": True,
    "top_k": None,
    "side": "upper",
    "q": None,
}

__all__ = ["SET_POOLS", "SetPool", "AttentionPool", "DeepSetPool", "MeanPool",
           "QuantileScalePool", "SetTransformerPool", "SortPool", "build_set_pool"]


def build_set_pool(name: str, in_dim: int, hidden_dim: int, out_dim: int, **kwargs) -> nn.Module:
    """Build a registered set pool. Knobs the selected pool does not read are ignored."""
    if name not in SET_POOLS:
        raise ValueError(f"Unknown set pooling {name!r}; expected one of {sorted(SET_POOLS)}")
    return SET_POOLS[name].from_kwargs(in_dim, hidden_dim, out_dim, **{**_DEFAULTS, **kwargs})
