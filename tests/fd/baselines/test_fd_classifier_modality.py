from types import SimpleNamespace

import pytest
import torch

from baselines.config import TraceEncoderConfig
from baselines.fd.data.splits import CELLS
from baselines.fd.models.classifier import FDClassifier

CFG = TraceEncoderConfig(encoder_type="vector", model_name="handcrafted", feature_set="soedge18")
N = 3


# tail_exceedance reads order statistics, so the classifier has to be wired to the pool that emits them.
TOP_K = 32


def _model(modality: str, trace_dim: int = 9, feature_set: str = "soedge18", **over):
    cfg = CFG if feature_set == "soedge18" else TraceEncoderConfig(
        encoder_type="vector", model_name="handcrafted", feature_set=feature_set)
    trace_args = {
        "trace_cross_cell": "tail_exceedance",
        "tail_exceedance_q": 0.95,
        "set_pool": "sort",
        "set_pool_top_k": TOP_K,
        **over,
    }
    m = FDClassifier(
        trace_encoder=cfg.__dict__, cache_dir="/tmp/x", cells=CELLS, hidden_dims=[],
        modality=modality, feature_dim=12, n_scalars=(0 if modality == "trace" else 1),
        **trace_args)
    m._build_layers({"input_dim": trace_dim}, pos_weight=1.0)
    if m.trace is not None:
        m.trace._encode_chunk = lambda ids: torch.randn(len(ids), trace_dim)
        # _encode_chunk is stubbed, so the dataset is never read, but the pooled path asserts it is wired.
        m.trace.ds = object()
    return m


def _head_in(m):
    return m.head[0].in_features if hasattr(m.head, "__getitem__") else m.head.in_features


def _tcell(counts):
    seg = torch.tensor([i for i, k in enumerate(counts) for _ in range(k)], dtype=torch.long)
    return {"ids": list(range(sum(counts))), "segment": seg, "present": torch.ones(N)}


def _batch(modality):
    m_cells = {c: {"target": torch.randn(N, 4), "present": torch.ones(N)} for c in CELLS}
    t_cells = {"baseline_pre": _tcell([9, 7, 8]), "baseline_post": _tcell([3, 2, 4]),
               "new_post": _tcell([2, 3, 0])}
    if modality == "time_series":
        return {"labels": torch.zeros(N), "scalars": torch.randn(N, 1), "cells": m_cells}
    if modality == "trace":
        return {"labels": torch.zeros(N), "cells": t_cells}
    return {"labels": torch.zeros(N), "scalars": torch.randn(N, 1),
            "time_series_cells": m_cells, "trace_cells": t_cells}


@pytest.mark.parametrize("modality,expected", [("time_series", 13), ("trace", 18), ("trace_time_series", 31)])
def test_head_width_follows_the_modality(modality, expected):
    """13 = 12 time-series + 1 scalar, 18 = tail_exceedance over 9 dims x 2 cells, 31 = both."""
    assert _head_in(_model(modality)) == expected


def test_time_series_modality_builds_no_trace_encoder():
    """A time-series-only run must not attach a trace store or instantiate an unused encoder."""
    m = _model("time_series")
    assert m.trace is None


@pytest.mark.parametrize("modality", ["time_series", "trace", "trace_time_series"])
def test_forward_runs_and_backward_reaches_every_trainable_param(modality):
    m = _model(modality)
    m.train()
    out = m(_batch(modality))
    assert out.shape == (N,) and bool(torch.isfinite(out).all())
    out.sum().backward()
    missing = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"no gradient for {missing}"   # DDP hangs on an unused parameter


def test_an_absent_reference_cell_keeps_its_sentinel_through_the_full_trace_path():
    model = _model(
        "trace",
        set_pool_reference="quantile_scale",
        tail_exceedance_tau=0.1,
        trace_proj_dim=4,
    )
    empty = {"ids": [], "segment": torch.zeros(0, dtype=torch.long), "present": torch.zeros(1)}
    present = {"ids": [0], "segment": torch.zeros(1, dtype=torch.long), "present": torch.ones(1)}
    batch = {
        "labels": torch.zeros(1),
        "cells": {"baseline_pre": empty, "baseline_post": present, "new_post": present},
    }

    block = model.trace(batch)

    assert torch.equal(block, torch.zeros_like(block))
    block.sum().backward()
    assert all(
        parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
        for parameter in model.parameters()
    )


def test_reference_diff_full_trace_path_zeros_an_absent_contrast_without_erasing_the_other():
    model = _model(
        "trace",
        set_pool="mean",
        set_pool_top_k=None,
        trace_cross_cell="reference_diff",
    )
    model.trace._encode_chunk = lambda ids: torch.tensor(ids, dtype=torch.float32).unsqueeze(1).repeat(1, 9)
    empty = {"ids": [], "segment": torch.zeros(0, dtype=torch.long), "present": torch.zeros(1)}
    reference = {"ids": [1], "segment": torch.zeros(1, dtype=torch.long), "present": torch.ones(1)}
    new = {"ids": [3], "segment": torch.zeros(1, dtype=torch.long), "present": torch.ones(1)}
    batch = {
        "labels": torch.zeros(1),
        "cells": {"baseline_pre": reference, "baseline_post": empty, "new_post": new},
    }

    block = model.trace(batch)

    torch.testing.assert_close(block[:, :9], torch.full((1, 9), 2.0))
    assert torch.equal(block[:, 9:], torch.zeros(1, 9))


def test_reference_diff_full_trace_path_zeros_every_block_when_the_reference_is_absent():
    model = _model(
        "trace",
        set_pool="mean",
        set_pool_top_k=None,
        trace_cross_cell="reference_diff",
    )
    model.trace._encode_chunk = lambda ids: torch.ones(len(ids), 9)
    empty = {"ids": [], "segment": torch.zeros(0, dtype=torch.long), "present": torch.zeros(1)}
    present = {"ids": [1], "segment": torch.zeros(1, dtype=torch.long), "present": torch.ones(1)}
    batch = {
        "labels": torch.zeros(1),
        "cells": {"baseline_pre": empty, "baseline_post": present, "new_post": present},
    }

    block = model.trace(batch)

    assert torch.equal(block, torch.zeros_like(block))


def test_fixed_block_noise_is_stable_across_passes():
    """The control is a fixed nuisance feature, not fresh prediction noise on every forward."""
    m = _model("trace_time_series", trace_block_noise=True)
    batch = _batch("trace_time_series")
    batch["instance_ids"] = [f"i{k}" for k in range(N)]

    first = m.trace(batch)
    second = m.trace(batch)

    assert torch.equal(first, second)


def test_fixed_block_noise_differs_between_instances():
    m = _model("trace_time_series", trace_block_noise=True)
    batch = _batch("trace_time_series")
    batch["instance_ids"] = [f"i{k}" for k in range(N)]

    block = m.trace(batch)

    assert not torch.equal(block[0], block[1])


def test_fixed_block_noise_backward_keeps_trainable_parameters_ddp_safe():
    m = _model("trace_time_series", trace_block_noise=True)
    m.train()
    batch = _batch("trace_time_series")
    batch["instance_ids"] = [f"i{k}" for k in range(N)]

    m(batch).sum().backward()

    missing = [name for name, param in m.named_parameters() if param.requires_grad and param.grad is None]
    assert not missing, f"no gradient for {missing}"


def test_trace_branch_l2_matches_explicit_objective_on_l1_scope():
    model = _model(
        "trace_time_series",
        trace_branch_l2=0.25,
        trace_proj_dim=4,
        tail_exceedance_tau=1.0,
    )
    trace_width = model.trace.output_dim
    with torch.no_grad():
        model.head[0].weight.fill_(1.0)
        model.trace.trace_proj.weight.fill_(2.0)
        model.trace.trace_proj.bias.fill_(3.0)

    expected_squared_norm = (
        model.head[0].weight[:, :trace_width].square().sum()
        + model.trace.trace_proj.weight.square().sum()
    )

    torch.testing.assert_close(
        model._trace_branch_l2_penalty(),
        0.5 * 0.25 * expected_squared_norm,
    )


def test_trace_branch_l2_gradient_spares_time_series_columns_and_biases():
    model = _model(
        "trace_time_series",
        trace_branch_l2=0.25,
        trace_proj_dim=4,
        tail_exceedance_tau=1.0,
    )
    trace_width = model.trace.output_dim
    model._trace_branch_l2_penalty().backward()

    torch.testing.assert_close(
        model.head[0].weight.grad[:, :trace_width],
        0.25 * model.head[0].weight[:, :trace_width],
    )
    torch.testing.assert_close(
        model.head[0].weight.grad[:, trace_width:],
        torch.zeros_like(model.head[0].weight[:, trace_width:]),
    )
    torch.testing.assert_close(
        model.trace.trace_proj.weight.grad,
        0.25 * model.trace.trace_proj.weight,
    )
    assert model.head[0].bias.grad is None
    assert model.trace.trace_proj.bias.grad is None


def test_trace_branch_l2_zero_is_exactly_inert():
    model = _model("trace_time_series", trace_branch_l2=0.0)

    assert model._trace_branch_l2_penalty().item() == 0.0


@pytest.mark.parametrize("name", ["trace_branch_l1", "trace_branch_l2"])
def test_trace_branch_penalties_must_be_non_negative(name):
    with pytest.raises(ValueError, match="must be non-negative"):
        _model("trace_time_series", **{name: -0.1})


def test_trace_branch_l1_and_l2_are_mutually_exclusive():
    with pytest.raises(ValueError, match="cannot both be positive"):
        _model("trace_time_series", trace_branch_l1=0.1, trace_branch_l2=0.1)


def test_trace_branch_l2_requires_trace_modality():
    with pytest.raises(ValueError, match="requires a trace modality"):
        _model("time_series", trace_branch_l2=0.1)


def test_unknown_modality_fails_loudly():
    with pytest.raises(ValueError, match="Unknown modality"):
        FDClassifier(trace_encoder=CFG.__dict__, cache_dir="", modality="both", cells=CELLS)


@pytest.mark.parametrize("modality", ["trace", "trace_time_series"])
def test_tail_exceedance_tau_reaches_the_cross_cell(modality):
    """The knob is config-level, so a plumbing gap would silently run the whole campaign at tau=0
    while the run name claims otherwise."""
    assert _model(modality).trace.cross_cell.tau == 0.0
    assert _model(modality, tail_exceedance_tau=1.0).trace.cross_cell.tau == 1.0


def test_tail_exceedance_tau_does_not_move_the_logits():
    """Same straight-through guarantee as the operator test, but through the full model path."""
    torch.manual_seed(0)
    hard = _model("trace_time_series")
    torch.manual_seed(0)
    ste = _model("trace_time_series", tail_exceedance_tau=1.0)
    ste.load_state_dict(hard.state_dict())
    ste.trace._encode_chunk = hard.trace._encode_chunk = lambda ids: torch.arange(
        len(ids) * 9, dtype=torch.float32).reshape(len(ids), 9) % 7
    batch = _batch("trace_time_series")
    hard.eval(), ste.eval()
    with torch.no_grad():
        torch.testing.assert_close(ste(batch), hard(batch), rtol=0, atol=0)


def test_a_trainable_module_in_front_of_a_hard_indicator_is_refused():
    """tau=0 severs the gradient, so nothing upstream can learn. Verified separately: such a parameter
    receives a POPULATED, exactly-zero gradient, so DDP does not starve. It just trains nothing while
    weight decay drifts it. Raising beats the old silent freeze, which swapped in a random-projection
    model that still looked trained, and which did not cover the encoder anyway."""
    with pytest.raises(ValueError, match="every module in front of it"):
        _model("trace_time_series", trace_proj_dim=4, tail_exceedance_tau=0.0)


def test_the_same_module_is_trainable_once_the_straight_through_path_is_live():
    m = _model("trace_time_series", trace_proj_dim=4, tail_exceedance_tau=1.0)
    assert m.trace.trace_proj is not None
    assert all(p.requires_grad for p in m.trace.trace_proj.parameters())


def test_the_projector_runs_per_trace_so_the_pool_is_built_at_the_projected_width():
    """Projecting after the pool would scramble a structured layout and would not shrink the pool."""
    m = _model("trace_time_series", trace_proj_dim=4, tail_exceedance_tau=1.0)
    assert m.trace.trace_dim == 4
    assert set(m.trace.per_cell_dims.values()) == {TOP_K * 4 + 1 + 4}
    assert m.trace.cross_cell.output_dim(m.trace.per_cell_dims) == 4 * 2


def test_grad_norm_breakdown_is_zero_for_a_module_with_no_populated_gradient():
    """0.0 has to mean 'no signal reached it', which is the whole point of logging the breakdown."""
    from baselines.fd.models.trace_module import group_grad_norm
    lin = torch.nn.Linear(3, 2)
    assert group_grad_norm(None) == 0.0
    assert group_grad_norm(lin) == 0.0
    lin(torch.randn(4, 3)).sum().backward()
    assert group_grad_norm(lin) > 0.0


def test_top_k_is_derived_from_the_largest_train_bag_and_flags_a_larger_test_bag(caplog):
    """traces_per_cell is allowed to be None, so it cannot anchor the budget. The observed bags can."""
    # Built WITHOUT _build_layers on purpose: in production configure_model resolves the budget
    # before the cross-cell is constructed, and the cross-cell refuses to exist without one.
    m = FDClassifier(
        trace_encoder=CFG.__dict__, cache_dir="/tmp/x", cells=CELLS, hidden_dims=[],
        modality="trace_time_series", feature_dim=12, n_scalars=1, trace_cross_cell="tail_exceedance",
        tail_exceedance_q=0.95, set_pool="sort", set_pool_top_k=None)
    split = lambda sizes: SimpleNamespace(cell_tids=[{f"c{i}": ["t"] * n for i, n in enumerate(row)}
                                                     for row in sizes])
    dm = SimpleNamespace(trace_dm=SimpleNamespace(
        train_set=split([[3, 7], [5, 2]]), val_set=split([[4]]), test_set=split([[11]])))
    with caplog.at_level("WARNING"):
        m.trace.resolve_top_k(dm)
    assert m.hparams.set_pool_top_k == 7   # written through to the classifier, so it is checkpointed
    assert any("hold larger bags" in r.message for r in caplog.records)


@pytest.mark.parametrize("feature_set,dim", [("soedge18", 9), ("soedge24", 12), ("soedge50", 25)])
def test_head_width_and_forward_follow_the_span_type_vocabulary(feature_set, dim):
    """The span-type vocabulary widens the encoder, so the pool, the cross cell and the head all have to
    track it. tail_exceedance emits dim x 2 contrast cells. A mismatch here is exactly the shape error
    that would otherwise only surface on a cluster, after the trace cache had already been built."""
    m = _model("trace", trace_dim=dim, feature_set=feature_set)
    assert _head_in(m) == 2 * dim
    out = m(_batch("trace"))
    assert out.shape == (N,) and torch.isfinite(out).all()
