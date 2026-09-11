import numpy as np
import pytest
import torch

from baselines.fd.models.cross_cell.factory import build_trace_cross_cell
from baselines.fd.models.set_pool.factory import build_set_pool
from baselines.fd.models.set_pool.quantile_scale import QuantileScalePool
from baselines.fd.models.set_pool.sort import SortPool

CELLS = ("baseline_pre", "baseline_post", "new_post")
D = 3
Q = 0.95


def _bags(sizes: list[int], seed: int = 0, dim: int = D) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    H = torch.randn(sum(sizes), dim, generator=g, dtype=torch.float64)
    return H, torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes))


def _raw_bag_rate(bags: dict, n: int, q: float = Q) -> torch.Tensor:
    """The pre-refactor operator, kept here as the reference the pooled path must reproduce."""
    from torch_geometric.utils import to_dense_batch
    H, s = bags["baseline_pre"]
    dense, mask = to_dense_batch(H, s, batch_size=n)
    thr = torch.nanquantile(dense.masked_fill(~mask.unsqueeze(-1), float("nan")), q, dim=1)
    out = []
    for cell in ("new_post", "baseline_post"):
        h, seg = bags[cell]
        over = (h > thr[seg]).to(torch.float64)
        cnt = torch.zeros(n, h.shape[1], dtype=torch.float64).index_add_(0, seg, over)
        m = torch.zeros(n, dtype=torch.float64).index_add_(
            0, seg, torch.ones(seg.numel(), dtype=torch.float64)).unsqueeze(-1)
        out.append(torch.where(m > 0, cnt / m.clamp(min=1.0), torch.zeros_like(cnt)))
    return torch.cat(out, dim=1)


@pytest.mark.parametrize("side", ["upper", "lower", "both"])
def test_pooled_tail_exceedance_is_bit_exact_when_the_budget_covers_the_bag(side):
    """The whole point of the rewrite: with top_k >= bag size the pooled path is not an approximation
    of the raw-bag operator, it is the same number."""
    n, top_k = 5, 64
    sizes = {"baseline_pre": [40, 1, 0, 17, 33],
             "baseline_post": [6, 2, 9, 0, 11],
             "new_post": [4, 7, 5, 3, 0]}
    bags = {c: _bags(sizes[c], seed=i) for i, c in enumerate(CELLS)}
    pool = SortPool(D, top_k=top_k, side=side)
    cc = build_trace_cross_cell("tail_exceedance", CELLS, in_dim=D, q=Q, top_k=top_k, side=side).double()

    got = cc({c: pool(H, s, n) for c, (H, s) in bags.items()}, n, torch.device("cpu"))

    torch.testing.assert_close(got, _raw_bag_rate(bags, n), rtol=0, atol=0)


def test_output_dim_and_layout_are_known_before_any_batch():
    """The head is sized at build time, so the width cannot depend on the data."""
    assert SortPool(9, top_k=128, side="upper").output_dim == 128 * 9 + 1 + 9
    assert SortPool(9, top_k=128, side="lower").output_dim == 128 * 9 + 1 + 9
    assert SortPool(9, top_k=128, side="both").output_dim == 2 * 128 * 9 + 1 + 9


def test_bag_size_rides_along_and_an_absent_bag_is_not_a_bag_of_zeros():
    """Without the emitted size, a zero-filled absent cell is indistinguishable from real zeros."""
    pool = SortPool(D, top_k=8)
    H, s = _bags([3, 0, 5])
    out = pool(H, s, 3)
    assert out.shape == (3, 8 * D + 1 + D)
    np.testing.assert_array_equal(out[:, -(D + 1)].numpy(), [3.0, 0.0, 5.0])
    assert torch.all(torch.isfinite(out))


def test_ranks_past_the_bag_are_zero_not_infinity():
    """Padding goes to +-inf inside topk, so it has to be cleared or it poisons the arithmetic."""
    pool = SortPool(D, top_k=16)
    H, s = _bags([2])
    out = pool(H, s, 1)[:, :16 * D].view(1, 1, 16, D)
    assert torch.all(out[0, 0, 2:] == 0.0)
    assert torch.all(torch.isfinite(out))


@pytest.mark.parametrize("chunk", [1, 2, 3, 64])
def test_instance_chunking_is_inert(chunk):
    """Chunking only bounds the densification, so it must not touch a single emitted value."""
    H, s = _bags([7, 0, 12, 3, 9])
    ref = SortPool(D, top_k=16, chunk=64)(H, s, 5)
    torch.testing.assert_close(SortPool(D, top_k=16, chunk=chunk)(H, s, 5), ref, rtol=0, atol=0)


def test_a_budget_smaller_than_the_bag_is_approximate_and_says_so(caplog):
    """Saturation is the one regime where the count is not certified, and it must not pass silently."""
    n, top_k = 1, 4
    sizes = {"baseline_pre": [50], "baseline_post": [40], "new_post": [40]}
    bags = {c: _bags(sizes[c], seed=i) for i, c in enumerate(CELLS)}
    pool = SortPool(D, top_k=top_k)
    cc = build_trace_cross_cell("tail_exceedance", CELLS, in_dim=D, q=0.5, top_k=top_k).double()
    with caplog.at_level("WARNING"):
        cc({c: pool(H, s, n) for c, (H, s) in bags.items()}, n, torch.device("cpu"))
    assert any("too small to count exactly" in r.message for r in caplog.records)


def test_bilateral_certifies_a_high_rate_that_the_upper_side_alone_cannot():
    """Near rate 1 the top-k saturates while the bottom-k still counts exactly, which is the whole
    reason the lower block exists."""
    n, top_k = 1, 4
    ref = torch.full((10, 1), -5.0, dtype=torch.float64)          # threshold sits far below
    contrast = torch.cat([torch.zeros(19, 1), torch.full((1, 1), -9.0)]).double()
    bags = {"baseline_pre": (ref, torch.zeros(10, dtype=torch.long)),
            "new_post": (contrast, torch.zeros(20, dtype=torch.long)),
            "baseline_post": (contrast, torch.zeros(20, dtype=torch.long))}
    exact = _raw_bag_rate(bags, n, q=Q)

    both = SortPool(1, top_k=top_k, side="both")
    cc = build_trace_cross_cell("tail_exceedance", CELLS, in_dim=1, q=Q, top_k=top_k, side="both").double()
    got = cc({c: both(H, s, n) for c, (H, s) in bags.items()}, n, torch.device("cpu"))

    torch.testing.assert_close(got, exact, rtol=0, atol=0)


def test_the_factory_exposes_it_and_rejects_a_missing_budget():
    pool = build_set_pool("sort", in_dim=4, hidden_dim=0, out_dim=0, top_k=8, side="lower")
    assert isinstance(pool, SortPool) and pool.output_dim == 8 * 4 + 1 + 4
    with pytest.raises(ValueError, match="explicit set_pool_top_k"):
        build_set_pool("sort", in_dim=4, hidden_dim=0, out_dim=0)
    with pytest.raises(ValueError, match="set_pool_side"):
        build_set_pool("sort", in_dim=4, hidden_dim=0, out_dim=0, top_k=8, side="sideways")


def test_a_projector_placed_after_the_pool_fails_loudly():
    """A post-pool projection destroys the layout tail_exceedance parses, so it must not be silently read."""
    cc = build_trace_cross_cell("tail_exceedance", CELLS, in_dim=9, q=Q, top_k=32)
    with pytest.raises(ValueError, match="must run per trace"):
        cc.output_dim({c: 64 for c in CELLS})


def test_a_nan_trace_dilutes_the_rate_but_never_exceeds_the_threshold():
    """Old semantics: a NaN comparison is false, so the trace counts in the denominator only. The pool
    orders NaN out so it cannot occupy a retained slot ahead of a real value."""
    n, top_k = 1, 2
    ref = torch.tensor([[5.0], [5.0]], dtype=torch.float64)
    contrast = torch.tensor([[float("nan")], [float("nan")], [10.0], [9.0], [0.0]], dtype=torch.float64)
    bags = {"baseline_pre": (ref, torch.zeros(2, dtype=torch.long)),
            "new_post": (contrast, torch.zeros(5, dtype=torch.long)),
            "baseline_post": (contrast, torch.zeros(5, dtype=torch.long))}
    pool = SortPool(1, top_k=top_k, side="both")
    cc = build_trace_cross_cell("tail_exceedance", CELLS, in_dim=1, q=0.5, top_k=top_k, side="both").double()
    got = cc({c: pool(H, s, n) for c, (H, s) in bags.items()}, n, torch.device("cpu"))
    torch.testing.assert_close(got, _raw_bag_rate(bags, n, q=0.5), rtol=0, atol=0)


def test_an_empty_reference_bag_does_not_poison_the_straight_through_gradient():
    """The threshold is NaN by design there. Neutralising it after the arithmetic would still leave a
    NaN derivative, which would wreck a trainable encoder on exactly that instance."""
    n = 1
    contrast = torch.tensor([[1.0], [2.0]], dtype=torch.float64, requires_grad=True)
    pool = SortPool(1, top_k=4)
    bags = {"baseline_pre": (torch.zeros(0, 1, dtype=torch.float64), torch.zeros(0, dtype=torch.long)),
            "new_post": (contrast, torch.zeros(2, dtype=torch.long)),
            "baseline_post": (contrast, torch.zeros(2, dtype=torch.long))}
    cc = build_trace_cross_cell("tail_exceedance", CELLS, in_dim=1, q=Q, top_k=4, tau=1.0).double()
    out = cc({c: pool(H, s, n) for c, (H, s) in bags.items()}, n, torch.device("cpu"))
    assert torch.all(out == 0)
    out.sum().backward()
    assert torch.all(torch.isfinite(contrast.grad))


def test_a_dtype_that_cannot_hold_the_bag_size_is_refused():
    """bfloat16 represents integers exactly only to 256, and a rounded size drops a rank silently."""
    pool = SortPool(1, top_k=300)
    H = torch.zeros(257, 1, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="cannot emit exact bag sizes"):
        pool(H, torch.zeros(257, dtype=torch.long), 1)


def _quantile_scale_pooled(bags: dict, n: int, top_k: int, q: float = Q) -> dict:
    """Reference cell through QuantileScalePool, contrast cells through SortPool."""
    sp, qs = SortPool(D, top_k=top_k), QuantileScalePool(D, q=q)
    return {c: (qs if c == "baseline_pre" else sp)(H, s, n) for c, (H, s) in bags.items()}


def test_a_quantile_scale_reference_gives_the_same_rates_as_a_sorted_one():
    """The reference cell only ever yields a threshold, so pooling it to two numbers per dimension has
    to be indistinguishable from handing over its whole sorted bag."""
    n, top_k = 5, 64
    sizes = {"baseline_pre": [40, 1, 0, 17, 33],
             "baseline_post": [6, 2, 9, 0, 11], "new_post": [4, 7, 5, 3, 0]}
    bags = {c: _bags(sizes[c], seed=i) for i, c in enumerate(CELLS)}
    kw = dict(in_dim=D, q=Q, top_k=top_k)
    sorted_ref = build_trace_cross_cell("tail_exceedance", CELLS, reference_pool="sort", **kw).double()
    qs_ref = build_trace_cross_cell("tail_exceedance", CELLS, reference_pool="quantile_scale", **kw).double()

    pool = SortPool(D, top_k=top_k)
    a = sorted_ref({c: pool(H, s, n) for c, (H, s) in bags.items()}, n, torch.device("cpu"))
    b = qs_ref(_quantile_scale_pooled(bags, n, top_k), n, torch.device("cpu"))

    torch.testing.assert_close(a, _raw_bag_rate(bags, n), rtol=0, atol=0)
    torch.testing.assert_close(b, _raw_bag_rate(bags, n), rtol=0, atol=0)


def test_a_multi_level_quantile_scale_reference_matches_a_sorted_one():
    """The two reference pools must agree at several levels too, which is the path the sweep runs:
    quantile_scale emits one block per level and the operator has to undo that layout correctly."""
    n, top_k, levels = 5, 64, [0.25, 0.75, 0.95]
    sizes = {"baseline_pre": [40, 1, 0, 17, 33],
             "baseline_post": [6, 2, 9, 0, 11], "new_post": [4, 7, 5, 3, 0]}
    bags = {c: _bags(sizes[c], seed=i) for i, c in enumerate(CELLS)}
    kw = dict(in_dim=D, q=levels, top_k=top_k)
    sorted_ref = build_trace_cross_cell("tail_exceedance", CELLS, reference_pool="sort", **kw).double()
    qs_ref = build_trace_cross_cell("tail_exceedance", CELLS, reference_pool="quantile_scale", **kw).double()

    pool, qs = SortPool(D, top_k=top_k), QuantileScalePool(D, q=levels)
    a = sorted_ref({c: pool(H, s, n) for c, (H, s) in bags.items()}, n, torch.device("cpu"))
    b = qs_ref({c: (qs if c == "baseline_pre" else pool)(H, s, n) for c, (H, s) in bags.items()},
               n, torch.device("cpu"))

    assert a.shape == (n, D * 2 * len(levels))
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    # And each level's slice equals that level run on its own, so no block landed in another's column.
    for cell_idx in range(2):
        for lvl_idx, q in enumerate(levels):
            one = build_trace_cross_cell("tail_exceedance", CELLS, in_dim=D, q=q, top_k=top_k).double()
            single = one({c: pool(H, s, n) for c, (H, s) in bags.items()}, n, torch.device("cpu"))
            lo = (cell_idx * len(levels) + lvl_idx) * D
            torch.testing.assert_close(a[:, lo:lo + D], single[:, cell_idx * D:(cell_idx + 1) * D],
                                       rtol=0, atol=0)


def test_the_quantile_scale_pool_emits_two_numbers_per_dimension_and_a_nan_for_an_empty_bag():
    """NaN says "no reference", which a zero cannot: a zero is a legitimate threshold."""
    pool = QuantileScalePool(2, q=0.95)
    assert pool.output_dim == 4
    H, s = _bags([5, 0, 3], dim=2)
    out = pool(H, s, 3)
    assert out.shape == (3, 4)
    assert torch.isnan(out[1]).all()          # the empty bag
    assert torch.isfinite(out[[0, 2]]).all()
    assert (out[[0, 2], 2:] > 0).all()        # the spread is floored, never zero


def test_the_reference_spread_cannot_be_learned_away():
    """Dividing the straight-through width by a learnable spread would let the encoder widen its own
    tolerance instead of separating the cells."""
    # The emitted block is one tensor filled by assignment, so a slice of it reports requires_grad
    # whatever was written there. What matters is that no gradient actually flows back through it.
    def grad_through(cols):
        H = torch.randn(12, 2, dtype=torch.float64, requires_grad=True)
        out = QuantileScalePool(2, q=0.95)(H, torch.zeros(12, dtype=torch.long), 1)
        out[:, cols].sum().backward()
        return 0.0 if H.grad is None else float(H.grad.abs().sum())

    assert grad_through(slice(2, 4)) == 0.0    # the spread cannot be learned away
    assert grad_through(slice(0, 2)) > 0.0     # the quantile still trains the encoder


def test_a_width_mismatch_on_the_reference_cell_fails_at_build_time():
    cc = build_trace_cross_cell("tail_exceedance", CELLS, in_dim=9, q=Q, top_k=32,
                                reference_pool="quantile_scale")
    wide = {c: 32 * 9 + 1 + 9 for c in CELLS}          # every cell pooled with sort
    with pytest.raises(ValueError, match="baseline_pre"):
        cc.output_dim(wide)
    ok = dict(wide, baseline_pre=2 * 9)
    assert cc.output_dim(ok) == 18
