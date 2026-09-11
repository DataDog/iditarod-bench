from typing import Any

import torch.nn as nn

from baselines.config import TraceEncoderConfig
from baselines.trace_encoder.models.graph_encoders.factory import (
    build_graph_encoder,
    graph_encoder_dense_struct,
)
from baselines.trace_encoder.models.language_encoder.language import build_language_encoder
from baselines.trace_encoder.models.set_encoders.factory import build_set_encoder
from baselines.trace_encoder.models.vector_encoder.vector import build_vector_encoder


def build_trace_encoder(
    cfg: TraceEncoderConfig,
    spec: dict[str, Any],
    *,
    embedding_cache_root: str | None = None,
) -> nn.Module:
    """Build a trace encoder with the shared ``forward(batch, ids) -> (n, d)`` contract."""
    encoder_type = cfg.encoder_type
    if encoder_type == "language":
        return build_language_encoder(
            cfg.model_name,
            use_lora=cfg.use_lora,
            token_pool=cfg.token_pool,
            doc_pool=cfg.doc_pool,
            freeze=cfg.freeze,
            max_forward_batch=cfg.max_forward_batch,
            gradient_checkpointing=cfg.gradient_checkpointing,
            attn_implementation=cfg.attn_implementation,
            use_cache=cfg.use_embedding_cache,
            force_rebuild_cache=cfg.force_rebuild_embedding_cache,
            cache_residency=cfg.embedding_cache_residency,
            cache_key_extra=(
                f"chunking={cfg.chunking}:chunk_size={cfg.chunk_size}:overlap={cfg.overlap}"
                f":max_length={cfg.max_length}"
            ),
            cache_root=embedding_cache_root,
        )
    if encoder_type == "vector":
        return build_vector_encoder(cfg.model_name, input_dim=spec["input_dim"])
    if encoder_type == "graph":
        return build_graph_encoder(
            model_name=cfg.model_name,
            embed_vocab_sizes=spec["embed_vocab_sizes"],
            embed_dim=spec["embed_dim"],
            onehot_total_dim=spec["onehot_total_dim"],
            n_numerical=spec["n_numerical"],
            hidden_dim=cfg.gnn_hidden_dim,
            output_dim=cfg.gnn_output_dim,
            num_layers=cfg.gnn_num_layers,
            dropout=cfg.gnn_dropout,
            use_vn=cfg.use_vn,
            pooling=cfg.pooling,
            freeze=cfg.freeze,
            extra_args=cfg.gnn_extra_args or {},
        )
    if encoder_type == "set":
        return build_set_encoder(
            model_name=cfg.model_name,
            embed_vocab_sizes=spec["embed_vocab_sizes"],
            embed_dim=spec["embed_dim"],
            onehot_total_dim=spec["onehot_total_dim"],
            n_numerical=spec["n_numerical"],
            hidden_dim=cfg.hidden_dim,
            output_dim=cfg.output_dim,
            dropout=cfg.dropout,
            phi_num_layers=cfg.phi_num_layers,
            rho_num_layers=cfg.rho_num_layers,
            aggregation=cfg.aggregation,
            num_isab_layers=cfg.num_isab_layers,
            num_heads=cfg.num_heads,
            num_inducing_points=cfg.num_inducing_points,
            layer_norm=cfg.layer_norm,
            freeze=cfg.freeze,
        )
    raise ValueError(
        f"Unknown encoder_type {encoder_type!r}; expected 'language', 'vector', 'graph', or 'set'"
    )


def encoder_dense_struct(cfg: TraceEncoderConfig) -> frozenset[str]:
    """Dense graph attributes required during collation for this encoder."""
    if cfg.encoder_type != "graph":
        return frozenset()
    return graph_encoder_dense_struct(cfg.model_name)
