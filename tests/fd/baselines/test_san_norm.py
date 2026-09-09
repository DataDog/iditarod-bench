import pytest
import torch.nn as nn

from baselines.trace_encoder.models.graph_encoders.san import SANTraceEncoder


def test_san_internal_norm_defaults_to_batchnorm() -> None:
    encoder = _make_san_encoder()

    assert isinstance(encoder.layers[0].bn1, nn.BatchNorm1d)
    assert isinstance(encoder.layers[0].bn2, nn.BatchNorm1d)


def test_san_internal_norm_can_use_layernorm() -> None:
    encoder = _make_san_encoder(norm="layernorm")

    assert isinstance(encoder.layers[0].bn1, nn.LayerNorm)
    assert isinstance(encoder.layers[0].bn2, nn.LayerNorm)


def test_san_rejects_unknown_internal_norm() -> None:
    with pytest.raises(ValueError, match="norm must be"):
        _make_san_encoder(norm="groupnorm")


def _make_san_encoder(**kwargs) -> SANTraceEncoder:
    return SANTraceEncoder(
        embed_vocab_sizes={"service": 4},
        embed_dim=2,
        onehot_total_dim=3,
        n_numerical=2,
        hidden_dim=16,
        output_dim=8,
        num_layers=1,
        num_heads=4,
        lap_eig_k=3,
        lpe_layers=1,
        lpe_dim=4,
        lpe_heads=2,
        **kwargs,
    )
