import numpy as np
import pandas as pd
import pytest
import torch

from baselines.fd.models.cross_cell.factory import build_time_series_cross_cell, build_trace_cross_cell
from baselines.fd.models.set_pool.sort import SortPool
from tests.fd.baselines._tail_exceedance_oracle import baseline_relative

CELLS = ("baseline_pre", "baseline_post", "new_post")
FEATURES = ("f0", "f1", "f2")
# Above every bag size used below, so the sort pool retains whole bags and the operator is exact.
TOP_K = 64


def _windowed(rng: np.random.Generator, counts: dict[str, list[int]]) -> pd.DataFrame:
    """Synthetic per-trace frame. ``counts[cell][i]`` is instance i's bag size in that cell."""
    rows = []
    n = len(next(iter(counts.values())))
    for inst in range(n):
        for cell in CELLS:
            for _ in range(counts[cell][inst]):
                row = {"instance_id": f"i{inst:02d}", "cell": cell}
                row.update({f: float(rng.normal()) for f in FEATURES})
                rows.append(row)
    return pd.DataFrame(rows)


def _as_bags(windowed: pd.DataFrame, instances: list[str]) -> dict:
    """Tensor bags keyed by cell, with segment ascending as the trace collate guarantees."""
    idx = {inst: i for i, inst in enumerate(instances)}
    bags = {}
    for cell in CELLS:
        sub = windowed[windowed.cell == cell].copy()
        if sub.empty:
            continue
        sub["seg"] = sub.instance_id.map(idx)
        sub = sub.sort_values("seg", kind="stable")
        bags[cell] = (
            torch.tensor(sub[list(FEATURES)].to_numpy(), dtype=torch.float64),
            torch.tensor(sub["seg"].to_numpy(), dtype=torch.long),
        )
    return bags


def _as_pooled(windowed: pd.DataFrame, instances: list[str], side: str = "upper",
               top_k: int = TOP_K, chunk: int = 64) -> dict:
    """The bags as the sort pool emits them, which is what the cross-cell actually reads."""
    pool = SortPool(len(FEATURES), top_k=top_k, side=side, chunk=chunk)
    return {cell: pool(H, seg, len(instances))
            for cell, (H, seg) in _as_bags(windowed, instances).items()}


def _tail_exceedance(q: float = 0.95, in_dim: int = len(FEATURES), **kwargs):
    """Build the operator with the pool geometry it has to parse."""
    kwargs.setdefault("top_k", TOP_K)
    return build_trace_cross_cell("tail_exceedance", CELLS, in_dim=in_dim, q=q, **kwargs)


def _pandas_reference(windowed: pd.DataFrame, instances: list[str], q: float) -> np.ndarray:
    """The shipped 2-block layout: every feature's exc_new, then every feature's exc_base."""
    exc = baseline_relative(windowed, FEATURES, q=q)
    cols = [f"{f}__exc_new" for f in FEATURES] + [f"{f}__exc_base" for f in FEATURES]
    return exc.reindex(instances)[cols].fillna(0.0).to_numpy()


def _multi_q_fixture():
    rng = np.random.default_rng(7)
    counts = {"baseline_pre": [40, 25, 60, 33], "baseline_post": [9, 4, 12, 7], "new_post": [5, 16, 4, 8]}
    windowed = _windowed(rng, counts)
    instances = sorted(windowed.instance_id.unique())
    return windowed, instances, _as_pooled(windowed, instances)


@pytest.mark.parametrize("q", [0.05, 0.5, 0.95])
def test_a_single_level_list_is_the_scalar_path_bit_for_bit(q):
    """A one-element list must not perturb the shipped single-q layout or its values by one bit,
    otherwise the multi-level generalisation silently rewrites every existing result."""
    windowed, instances, pooled = _multi_q_fixture()
    scalar = _tail_exceedance(q).double()(pooled, len(instances), torch.device("cpu"))
    listed = _tail_exceedance([q]).double()(pooled, len(instances), torch.device("cpu"))
    assert torch.equal(scalar, listed)


def test_multi_q_is_the_concatenation_of_the_single_q_runs():
    """Column layout is cell-major, level-minor: for each contrast cell, every level in ascending
    order. Pinned against running one level at a time and stitching the blocks."""
    windowed, instances, pooled = _multi_q_fixture()
    levels = [0.25, 0.75, 0.95]
    n, d = len(instances), len(FEATURES)
    got = _tail_exceedance(levels).double()(pooled, n, torch.device("cpu"))
    assert got.shape == (n, d * 2 * len(levels))

    singles = [_tail_exceedance(q).double()(pooled, n, torch.device("cpu")) for q in levels]
    for cell_idx in range(2):                      # new_post, then baseline_post
        for lvl_idx, single in enumerate(singles):
            lo = (cell_idx * len(levels) + lvl_idx) * d
            expected = single[:, cell_idx * d:(cell_idx + 1) * d]
            assert torch.equal(got[:, lo:lo + d], expected), f"cell {cell_idx} level {levels[lvl_idx]}"


def test_quantile_levels_are_sorted_and_deduplicated():
    """The level order fixes the column order, so two configs naming the same levels in a different
    order must build the SAME model rather than two silently different ones."""
    windowed, instances, pooled = _multi_q_fixture()
    n = len(instances)
    a = _tail_exceedance([0.95, 0.25, 0.75]).double()(pooled, n, torch.device("cpu"))
    b = _tail_exceedance([0.25, 0.75, 0.95]).double()(pooled, n, torch.device("cpu"))
    assert torch.equal(a, b)
    assert _tail_exceedance([0.5, 0.5, 0.9]).q == (0.5, 0.9)


@pytest.mark.parametrize("q", [0.5, 0.95, 0.975, 0.99])
def test_tail_exceedance_matches_pandas_baseline_relative(q):
    rng = np.random.default_rng(0)
    counts = {"baseline_pre": [40, 25, 60, 33], "baseline_post": [9, 4, 12, 7], "new_post": [5, 16, 4, 8]}
    windowed = _windowed(rng, counts)
    instances = sorted(windowed.instance_id.unique())

    cc = _tail_exceedance(q).double()
    got = cc(_as_pooled(windowed, instances), len(instances), torch.device("cpu")).numpy()

    np.testing.assert_allclose(got, _pandas_reference(windowed, instances, q), rtol=0, atol=1e-12)


def test_tail_exceedance_handles_empty_contrast_bags():
    """An instance with no traces in a contrast cell scores 0 there, as the pandas fillna does."""
    rng = np.random.default_rng(1)
    counts = {"baseline_pre": [30, 30, 30], "baseline_post": [0, 5, 6], "new_post": [4, 0, 7]}
    windowed = _windowed(rng, counts)
    instances = sorted(windowed.instance_id.unique())

    cc = _tail_exceedance(0.95).double()
    got = cc(_as_pooled(windowed, instances), len(instances), torch.device("cpu")).numpy()

    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got[0, len(FEATURES):], 0.0)  # instance 0 has no baseline_post
    np.testing.assert_allclose(got[1, :len(FEATURES)], 0.0)  # instance 1 has no new_post
    np.testing.assert_allclose(got, _pandas_reference(windowed, instances, 0.95), rtol=0, atol=1e-12)


def test_tail_exceedance_matches_pandas_from_float32_inputs():
    """Production feeds float32. A float32 quantile rounds differently and a strict > then flips whole
    traces, so the statistic is computed in float64 internally. Ties on the threshold are the risk."""
    rng = np.random.default_rng(3)
    counts = {"baseline_pre": [10, 14, 9], "baseline_post": [6, 5, 8], "new_post": [4, 7, 5]}
    windowed = _windowed(rng, counts)
    # Force exact ties on the reference bag values, which is what depthshare-style ratios really do.
    windowed.loc[windowed.cell == "new_post", "f0"] = windowed[windowed.cell == "baseline_pre"].f0.iloc[0]
    windowed[list(FEATURES)] = windowed[list(FEATURES)].astype(np.float32).astype(np.float64)
    instances = sorted(windowed.instance_id.unique())

    bags = _as_pooled(windowed, instances)
    bags = {c: v.float() for c, v in bags.items()}  # production dtype
    cc = _tail_exceedance(0.95)
    got = cc(bags, len(instances), torch.device("cpu")).numpy()

    assert got.dtype == np.float32
    np.testing.assert_allclose(got, _pandas_reference(windowed, instances, 0.95), rtol=0, atol=1e-7)


def test_tail_exceedance_requires_an_explicit_q():
    with pytest.raises(ValueError, match="explicit quantile level"):
        build_trace_cross_cell("tail_exceedance", CELLS, in_dim=3)


def test_concat_fails_loudly_on_a_missing_cell():
    """output_dim reserves a slot per cell, so a skipped key would misalign the head's columns."""
    cc = build_trace_cross_cell("concat", CELLS)
    with pytest.raises(ValueError, match="no vector for cells"):
        cc({"baseline_pre": torch.randn(2, 4)}, 2, torch.device("cpu"))


@pytest.mark.parametrize("chunk", [1, 2, 3, 5, 64])
def test_tail_exceedance_threshold_chunking_does_not_change_results(chunk):
    """The pool densifies in instance chunks to bound memory, so the chunk size must be inert."""
    rng = np.random.default_rng(2)
    counts = {"baseline_pre": [12, 0, 30, 7, 21], "baseline_post": [5, 4, 0, 7, 3], "new_post": [4, 6, 9, 0, 2]}
    windowed = _windowed(rng, counts)
    instances = sorted(windowed.instance_id.unique())
    bags = _as_pooled(windowed, instances)

    cc = _tail_exceedance(0.95).double()
    got = cc(bags, len(instances), torch.device("cpu")).numpy()

    np.testing.assert_allclose(got, _pandas_reference(windowed, instances, 0.95), rtol=0, atol=1e-12)


def test_tail_exceedance_without_reference_cell_is_zero_not_a_crash():
    """An all-empty batch has no tensor to infer width or device from, so both are held."""
    cc = _tail_exceedance(0.95, in_dim=4)
    out = cc({}, 3, torch.device("cpu"))
    assert out.shape == (3, 8)
    assert torch.all(out == 0)


def test_tail_exceedance_output_dim_drops_the_reference_cell():
    cc = _tail_exceedance(0.975, in_dim=9)
    assert cc.output_dim({c: TOP_K * 9 + 1 + 9 for c in CELLS}) == 18  # the shipped soedge18 width


def test_concat_output_dim_and_order_match_a_plain_cat():
    cc = build_trace_cross_cell("concat", CELLS)
    vecs = {c: torch.randn(3, 4) for c in CELLS}
    assert cc.output_dim({c: 4 for c in CELLS}) == 12
    torch.testing.assert_close(cc(vecs, 3, torch.device("cpu")), torch.cat([vecs[c] for c in CELLS], dim=1))


def test_unknown_cross_cell_names_fail_loudly():
    with pytest.raises(ValueError, match="Unknown trace_cross_cell"):
        build_trace_cross_cell("nope", CELLS)
    with pytest.raises(ValueError, match="Unknown time_series_cross_cell"):
        build_time_series_cross_cell("tail_exceedance", CELLS)  # trace-only option, not on the time-series registry


def test_time_series_concat_version_error_delta_requires_its_scalar():
    with pytest.raises(ValueError, match="version_error_delta"):
        build_time_series_cross_cell("concat_version_error_delta", CELLS, scalar_names=("something_else",))


def test_tail_exceedance_rejects_a_q_outside_the_unit_interval():
    with pytest.raises(ValueError, match="levels must be in"):
        _tail_exceedance(1.0, in_dim=3)
    with pytest.raises(ValueError, match="levels must be in"):
        _tail_exceedance([0.5, 1.0], in_dim=3)


def test_tail_exceedance_rejects_an_empty_quantile_list():
    with pytest.raises(ValueError, match="empty quantile list"):
        _tail_exceedance([], in_dim=3)


@pytest.mark.parametrize("tau", [0.0, 0.01, 0.2, 1.0, 5.0])
def test_tau_never_moves_the_emitted_values(tau):
    """The straight-through forward IS the hard indicator, so the 18-column block must be bit-identical
    at every tau. This is what lets one operator serve the handcrafted and the learned arm."""
    rng = np.random.default_rng(11)
    counts = {"baseline_pre": [40, 25, 31], "baseline_post": [9, 4, 7], "new_post": [5, 0, 4]}
    windowed = _windowed(rng, counts)
    # Force exact ties on the threshold, which is what ratios of small integers really do.
    ref0 = windowed[windowed.cell == "baseline_pre"].f0.iloc[0]
    windowed.loc[windowed.cell == "new_post", "f0"] = ref0
    instances = sorted(windowed.instance_id.unique())
    bags = _as_pooled(windowed, instances)

    base = _tail_exceedance(0.95).double()
    got = _tail_exceedance(0.95, tau=tau).double()
    torch.testing.assert_close(got(bags, len(instances), torch.device("cpu")),
                               base(bags, len(instances), torch.device("cpu")), rtol=0, atol=0)


def test_tau_turns_a_dead_gradient_into_a_live_one():
    """tau=0 is the hard indicator, whose gradient is zero everywhere, so a trainable encoder learns
    nothing. tau>0 keeps that forward but routes a sigmoid gradient to the traces."""
    rng = np.random.default_rng(12)
    counts = {"baseline_pre": [30, 30], "baseline_post": [6, 5], "new_post": [4, 6]}
    windowed = _windowed(rng, counts)
    instances = sorted(windowed.instance_id.unique())

    def run(tau):
        # Pooling sits between the leaf and the operator, so this also proves the straight-through
        # gradient survives the topk selection rather than dying at the pool boundary.
        pool = SortPool(len(FEATURES), top_k=TOP_K)
        leaves, pooled = {}, {}
        for c, (H, s) in _as_bags(windowed, instances).items():
            leaves[c] = H.clone().requires_grad_(True)
            pooled[c] = pool(leaves[c], s, len(instances))
        cc = _tail_exceedance(0.95, tau=tau).double()
        out = cc(pooled, len(instances), torch.device("cpu"))
        if not out.requires_grad:
            return None                      # hard indicator: detached from the graph entirely
        out.sum().backward()
        g = leaves["new_post"].grad
        return None if g is None else float(g.abs().sum())

    # Reading through a pool, the bag-size column keeps the output attached to the graph, so tau=0
    # yields an exactly zero gradient rather than no graph at all. Either way nothing can be learned.
    assert run(0.0) in (None, 0.0)   # hard indicator: no signal reaches the traces
    assert run(1.0) > 0.0            # straight-through: same values, live gradient


@pytest.mark.parametrize("agg", ["mean", "max"])
def test_level_agg_keeps_the_single_level_width_and_reduces_over_levels(agg):
    """concat widens the block by len(q), which dilutes a small train set. mean and max hold the
    18-column width instead, so several thresholds cost no extra columns."""
    windowed, instances, pooled = _multi_q_fixture()
    levels, n, d = [0.75, 0.9, 0.95], len(instances), len(FEATURES)
    got = _tail_exceedance(levels, level_agg=agg).double()(pooled, n, torch.device("cpu"))
    assert got.shape == (n, d * 2)

    singles = [_tail_exceedance(q).double()(pooled, n, torch.device("cpu")) for q in levels]
    stack = torch.stack(singles, dim=0)
    expected = stack.mean(dim=0) if agg == "mean" else stack.amax(dim=0)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


@pytest.mark.parametrize("agg", ["concat", "mean", "max"])
def test_level_agg_is_inert_on_a_single_level(agg):
    """With one level there is nothing to reduce, so every agg must give the shipped block."""
    windowed, instances, pooled = _multi_q_fixture()
    n = len(instances)
    base = _tail_exceedance(0.95).double()(pooled, n, torch.device("cpu"))
    got = _tail_exceedance([0.95], level_agg=agg).double()(pooled, n, torch.device("cpu"))
    assert torch.equal(base, got)


def test_level_agg_rejects_an_unknown_name():
    with pytest.raises(ValueError, match="level_agg must be one of"):
        _tail_exceedance([0.9, 0.95], level_agg="median")


def test_accepted_kwargs_match_each_cross_cell_signature():
    """_ACCEPTED is hand-written, so a ctor knob missing from it is silently DROPPED by the factory and
    the run trains a different model than the config asked for, with no error anywhere."""
    import inspect

    from baselines.fd.models.cross_cell.factory import _ACCEPTED

    for cls, accepted in _ACCEPTED.items():
        params = set(inspect.signature(cls.__init__).parameters) - {"self", "cells", "kwargs"}
        assert accepted == params, (
            f"{cls.__name__}: _ACCEPTED is {sorted(accepted)} but the ctor takes {sorted(params)}. "
            f"Missing {sorted(params - accepted)} would be dropped silently."
        )


def test_all_greater_than_sides_are_the_shipped_behaviour_bit_for_bit():
    """Every existing arm ran with an implicit ">". Adding a per-level side must not move one bit of
    them, otherwise the whole measured campaign is silently rewritten."""
    windowed, instances, pooled = _multi_q_fixture()
    n = len(instances)
    for q in (0.05, 0.5, 0.95):
        base = _tail_exceedance(q).double()(pooled, n, torch.device("cpu"))
        for side in (None, ">", [">"]):
            got = _tail_exceedance(q, level_side=side).double()(pooled, n, torch.device("cpu"))
            assert torch.equal(base, got), f"q={q} side={side!r} moved the block"
    for levels in ([0.25, 0.95], [0.9, 0.95, 0.99]):
        base = _tail_exceedance(levels).double()(pooled, n, torch.device("cpu"))
        got = _tail_exceedance(levels, level_side=[">"] * len(levels)).double()(
            pooled, n, torch.device("cpu"))
        assert torch.equal(base, got)


def test_a_lower_side_counts_below_and_is_the_complement_of_the_upper_count():
    """A "<" level must be an extremeness rate near 0, not the near-1 complement. With no ties, the
    rate below and the rate above the SAME threshold sum to the bag fraction that is non-NaN."""
    windowed, instances, pooled = _multi_q_fixture()
    n = len(instances)
    up = _tail_exceedance(0.05, level_side=">").double()(pooled, n, torch.device("cpu"))
    lo = _tail_exceedance(0.05, level_side="<").double()(pooled, n, torch.device("cpu"))
    assert lo.shape == up.shape
    # Continuous synthetic values, so nothing sits exactly on the threshold.
    torch.testing.assert_close(up + lo, torch.ones_like(up), rtol=0, atol=1e-9)
    # And the point of it all: at q=0.05 the "<" rate is small while the ">" rate is large.
    assert lo.mean() < 0.2 < up.mean()


def test_two_sided_levels_put_both_rates_on_the_same_small_scale():
    """The reason mean and max need a real side: with all ">" a low level sits near 1 and a high level
    near 0, so max always returns the low one. With "<" on the low level both sit near their tail mass."""
    windowed, instances, pooled = _multi_q_fixture()
    n, d = len(instances), len(FEATURES)
    naive = _tail_exceedance([0.05, 0.95]).double()(pooled, n, torch.device("cpu"))
    real = _tail_exceedance([0.05, 0.95], level_side=["<", ">"]).double()(pooled, n, torch.device("cpu"))
    # Column layout is cell-major, level-minor: block 0 is new_post at the 0.05 level.
    assert naive[:, :d].mean() > 0.7, "all-'>' low level should sit near 1"
    assert real[:, :d].mean() < 0.3, "'<' low level should sit near the tail mass"
    # So max over levels stops being pinned to the low level.
    naive_max = _tail_exceedance([0.05, 0.95], level_agg="max").double()(pooled, n, torch.device("cpu"))
    real_max = _tail_exceedance([0.05, 0.95], level_agg="max",
                                level_side=["<", ">"]).double()(pooled, n, torch.device("cpu"))
    assert naive_max.mean() > real_max.mean()


def test_side_length_must_match_the_number_of_levels():
    with pytest.raises(ValueError, match="one side per quantile level"):
        _tail_exceedance([0.05, 0.95], level_side=["<"] * 3)
    with pytest.raises(ValueError, match="must each be"):
        _tail_exceedance([0.05, 0.95], level_side=["<", "=="])


def test_sides_follow_their_own_level_when_the_levels_are_written_descending():
    """Levels get sorted, so a side must travel WITH its level rather than stay on its position.
    Written descending, 0.975 keeps ">" and 0.025 keeps "<", and the model is the ascending one."""
    descending = _tail_exceedance([0.975, 0.025], level_side=[">", "<"])
    assert descending.q == (0.025, 0.975)
    assert descending.level_side == ("<", ">")
    ascending = _tail_exceedance([0.025, 0.975], level_side=["<", ">"])
    assert (ascending.q, ascending.level_side) == (descending.q, descending.level_side)
    windowed, instances, pooled = _multi_q_fixture()
    n = len(instances)
    assert torch.equal(descending.double()(pooled, n, torch.device("cpu")),
                       ascending.double()(pooled, n, torch.device("cpu")))


def test_one_level_named_twice_with_two_different_sides_is_ambiguous_and_fails():
    """Deduplication would otherwise keep whichever side happened to be written last."""
    with pytest.raises(ValueError, match="different sides"):
        _tail_exceedance([0.95, 0.95], level_side=[">", "<"])
    # Named twice with the SAME side is merely redundant, so it collapses without complaint.
    assert _tail_exceedance([0.95, 0.95], level_side=[">", ">"]).q == (0.95,)
