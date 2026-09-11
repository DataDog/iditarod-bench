from __future__ import annotations

import torch.nn as nn

from baselines.trace_encoder.models.set_encoders.deepset import DeepSetTraceEncoder
from baselines.trace_encoder.models.set_encoders.set_transformer import (
    SetTransformerTraceEncoder,
)

_REGISTRY: dict[str, type[nn.Module]] = {
    "deepset": DeepSetTraceEncoder,
    "set_transformer": SetTransformerTraceEncoder,
}


def build_set_encoder(
    model_name: str,
    embed_vocab_sizes: dict[str, int],
    embed_dim: int,
    onehot_total_dim: int,
    n_numerical: int,
    hidden_dim: int,
    output_dim: int,
    dropout: float,
    phi_num_layers: int = 4,
    rho_num_layers: int = 4,
    aggregation: str = "sum",
    num_isab_layers: int = 4,
    num_heads: int = 8,
    num_inducing_points: int = 32,
    layer_norm: bool = True,
    freeze: bool = False,
) -> nn.Module:
    """Build a registered set trace encoder."""
    encoder_cls = _REGISTRY.get(model_name)
    if encoder_cls is None:
        raise ValueError(
            f"Unknown set model: {model_name!r}. Valid: {sorted(_REGISTRY)}"
        )
    common_args = {
        "embed_vocab_sizes": embed_vocab_sizes,
        "embed_dim": embed_dim,
        "onehot_total_dim": onehot_total_dim,
        "n_numerical": n_numerical,
        "hidden_dim": hidden_dim,
        "output_dim": output_dim,
        "dropout": dropout,
    }
    if model_name == "deepset":
        encoder = encoder_cls(
            **common_args,
            phi_num_layers=phi_num_layers,
            rho_num_layers=rho_num_layers,
            aggregation=aggregation,
        )
    else:
        encoder = encoder_cls(
            **common_args,
            num_isab_layers=num_isab_layers,
            num_heads=num_heads,
            num_inducing_points=num_inducing_points,
            layer_norm=layer_norm,
        )
    if freeze:
        for parameter in encoder.parameters():
            parameter.requires_grad_(False)
        encoder.eval()
    return encoder
