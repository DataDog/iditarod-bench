import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from baselines.trace_encoder.models.graph_encoders.gt import GTTraceEncoder, _GTLayer


def test_gt_layernorm_stays_finite_through_checkpoint_recompute() -> None:
    layer = _GTLayer(hidden_dim=8, num_heads=2, dropout=0.0, normalization="layernorm")
    hidden = torch.randn(12, 8, requires_grad=True)
    edge_index = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]],
        dtype=torch.long,
    )

    output = checkpoint(lambda value: layer(value, edge_index), hidden, use_reentrant=False)
    output.square().mean().backward()

    assert not any(isinstance(module, nn.BatchNorm1d) for module in layer.modules())
    assert torch.isfinite(output).all()
    assert torch.isfinite(hidden.grad).all()


def test_gt_rejects_unknown_normalization() -> None:
    with pytest.raises(ValueError, match="normalization"):
        GTTraceEncoder(
            embed_vocab_sizes={},
            embed_dim=4,
            onehot_total_dim=2,
            n_numerical=1,
            normalization="unknown",
        )
