import pytest
import torch
from torch_geometric.data import Batch, Data

from baselines.config import TraceEncoderConfig
from baselines.trace_encoder.models.factory import build_trace_encoder
from baselines.trace_encoder.models.set_encoders.factory import build_set_encoder


@pytest.mark.parametrize("model_name", ["deepset", "set_transformer"])
def test_set_encoder_is_permutation_invariant(model_name: str) -> None:
    torch.manual_seed(7)
    model = _build_model(model_name).eval()
    traces = [_trace(3, offset=0), _trace(2, offset=3)]
    permuted = [
        _permute(traces[0], torch.tensor([2, 0, 1])),
        _permute(traces[1], torch.tensor([1, 0])),
    ]

    actual = model(Batch.from_data_list(traces))
    reordered = model(Batch.from_data_list(permuted))

    assert actual.shape == (2, 128)
    torch.testing.assert_close(actual, reordered, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("model_name", ["deepset", "set_transformer"])
def test_set_encoder_backward_reaches_trainable_parameters(model_name: str) -> None:
    model = _build_model(model_name)
    output = model(Batch.from_data_list([_trace(1), _trace(4, offset=1)]))

    output.square().mean().backward()

    assert output.shape == (2, 128)
    assert all(
        parameter.grad is not None
        for parameter in model.parameters()
        if parameter.requires_grad
    )


@pytest.mark.parametrize("model_name", ["deepset", "set_transformer"])
def test_set_encoder_core_parameter_budget_is_about_one_million(
    model_name: str,
) -> None:
    model = _build_model(model_name)
    embedding_parameters = sum(
        parameter.numel() for parameter in model.embed_layers.parameters()
    )
    core_parameters = (
        sum(parameter.numel() for parameter in model.parameters())
        - embedding_parameters
    )

    assert 900_000 <= core_parameters <= 1_100_000
    if model_name == "set_transformer":
        assert core_parameters < 2_000_000


@pytest.mark.parametrize("model_name", ["deepset", "set_transformer"])
def test_set_encoder_rejects_structured_edges(model_name: str) -> None:
    trace = _trace(2)
    trace.edge_index = torch.tensor([[0], [1]], dtype=torch.long)

    with pytest.raises(ValueError, match="empty edge_index"):
        _build_model(model_name)(Batch.from_data_list([trace]))


def test_set_encoder_factory_rejects_unknown_model() -> None:
    with pytest.raises(ValueError, match="Unknown set model"):
        build_set_encoder(
            "unknown",
            embed_vocab_sizes={},
            embed_dim=32,
            onehot_total_dim=1,
            n_numerical=1,
            hidden_dim=128,
            output_dim=128,
            dropout=0.0,
        )


@pytest.mark.parametrize("model_name", ["deepset", "set_transformer"])
def test_trace_encoder_factory_uses_set_specific_config(model_name: str) -> None:
    model_args = (
        {"hidden_dim": 384, "phi_num_layers": 4, "rho_num_layers": 4}
        if model_name == "deepset"
        else {"hidden_dim": 128, "num_isab_layers": 5}
    )
    cfg = TraceEncoderConfig(
        encoder_type="set",
        model_name=model_name,
        output_dim=128,
        **model_args,
    )

    model = build_trace_encoder(
        cfg,
        {
            "embed_vocab_sizes": {
                "service": 16,
                "operation_name": 16,
                "resource_name": 16,
            },
            "embed_dim": 32,
            "onehot_total_dim": 9,
            "n_numerical": 2,
        },
    )

    assert model.output_dim == 128
    if model_name == "deepset":
        assert sum(isinstance(layer, torch.nn.Linear) for layer in model.phi) == 4
        assert sum(isinstance(layer, torch.nn.Linear) for layer in model.rho) == 4
    else:
        assert len(model.encoder) == 5


def _build_model(model_name: str):
    if model_name == "deepset":
        hidden_dim = 384
        model_args = {
            "phi_num_layers": 4,
            "rho_num_layers": 4,
            "aggregation": "sum",
        }
    else:
        hidden_dim = 128
        model_args = {
            "num_isab_layers": 5,
            "num_heads": 8,
            "num_inducing_points": 32,
            "layer_norm": True,
        }
    return build_set_encoder(
        model_name,
        embed_vocab_sizes={"service": 16, "operation_name": 16, "resource_name": 16},
        embed_dim=32,
        onehot_total_dim=9,
        n_numerical=2,
        hidden_dim=hidden_dim,
        output_dim=128,
        dropout=0.1,
        **model_args,
    )


def _trace(num_nodes: int, offset: int = 0) -> Data:
    values = torch.arange(offset, offset + num_nodes)
    return Data(
        x_cat=torch.stack([values % 16, (values + 1) % 16, (values + 2) % 16], dim=1),
        x_onehot=torch.nn.functional.one_hot(values % 9, num_classes=9).float(),
        x_num=torch.stack([values.float(), values.float() / 10], dim=1),
        edge_index=torch.zeros((2, 0), dtype=torch.long),
        num_nodes=num_nodes,
    )


def _permute(trace: Data, permutation: torch.Tensor) -> Data:
    return Data(
        x_cat=trace.x_cat[permutation],
        x_onehot=trace.x_onehot[permutation],
        x_num=trace.x_num[permutation],
        edge_index=torch.zeros((2, 0), dtype=torch.long),
        num_nodes=trace.num_nodes,
    )
