import pytest
import torch

from baselines.fd.models.cross_cell.factory import build_trace_cross_cell
from baselines.fd.models.cross_cell.reference_diff import ReferenceDiffCrossCell
from baselines.fd.models.set_pool.attention import AttentionPool
from baselines.fd.models.set_pool.factory import build_set_pool
from baselines.fd.models.set_pool.mean import MeanPool

CELLS = ("baseline_pre", "baseline_post", "new_post")


def test_mean_pool_is_parameter_free_and_handles_empty_segments():
    pool = build_set_pool("mean", in_dim=2, hidden_dim=99, out_dim=77)
    values = torch.tensor([[1.0, 3.0], [3.0, 5.0], [7.0, 9.0]])
    segment = torch.tensor([0, 0, 2])

    pooled = pool(values, segment, 4)

    assert isinstance(pool, MeanPool)
    assert pool.output_dim == 2
    assert not list(pool.parameters())
    torch.testing.assert_close(
        pooled,
        torch.tensor([[2.0, 4.0], [0.0, 0.0], [7.0, 9.0], [0.0, 0.0]]),
    )


def test_mean_pool_streaming_matches_the_full_set_statistic():
    pool = MeanPool(3)
    values = torch.arange(21, dtype=torch.float32).reshape(7, 3)
    segment = torch.tensor([0, 0, 0, 1, 2, 2, 2])
    state = pool.begin(4, torch.device("cpu"))
    state = pool.update(state, values[:4], segment[:4], 4)
    state = pool.update(state, values[4:], segment[4:], 4)

    torch.testing.assert_close(pool.finish(state), pool(values, segment, 4))


def test_mean_pool_empty_stream_emits_the_declared_shape():
    pool = MeanPool(5).double()

    pooled = pool.finish(pool.begin(3, torch.device("cpu")))

    assert pooled.shape == (3, 5)
    assert pooled.dtype == torch.float64
    assert torch.equal(pooled, torch.zeros_like(pooled))


def test_attention_pool_with_uniform_scores_reduces_to_a_projected_mean():
    pool = AttentionPool(2, 2, dropout=0.0)
    with torch.no_grad():
        pool.score.weight.zero_()
        pool.score.bias.zero_()
        pool.proj[0].weight.copy_(torch.eye(2))
        pool.proj[0].bias.zero_()
    values = torch.tensor([[1.0, 3.0], [3.0, 5.0], [7.0, 9.0]])
    segment = torch.tensor([0, 0, 2])

    pooled = pool(values, segment, 4)

    torch.testing.assert_close(
        pooled,
        torch.tensor([[2.0, 4.0], [0.0, 0.0], [7.0, 9.0], [0.0, 0.0]]),
    )


def test_attention_pool_uses_a_segment_local_softmax_and_backpropagates():
    pool = build_set_pool("attention", in_dim=2, hidden_dim=99, out_dim=2, dropout=0.0)
    with torch.no_grad():
        pool.score.weight.copy_(torch.tensor([[1.0, 0.0]]))
        pool.score.bias.zero_()
        pool.proj[0].weight.copy_(torch.eye(2))
        pool.proj[0].bias.zero_()
    values = torch.tensor([[1.0, 2.0], [3.0, 4.0], [2.0, 6.0]], requires_grad=True)
    segment = torch.tensor([0, 0, 1])
    expected_weights = torch.softmax(torch.tensor([1.0, 3.0]), dim=0)
    expected_first = (values.detach()[:2] * expected_weights.unsqueeze(1)).sum(dim=0)

    pooled = pool(values, segment, 3)
    pooled.sum().backward()

    assert isinstance(pool, AttentionPool)
    torch.testing.assert_close(pooled[0], expected_first)
    torch.testing.assert_close(pooled[1], values.detach()[2])
    assert torch.equal(pooled[2], torch.zeros_like(pooled[2]))
    assert values.grad is not None and bool(torch.isfinite(values.grad).all())
    assert all(parameter.grad is not None for parameter in pool.parameters())


def test_reference_diff_matches_tail_exceedance_block_order_and_width():
    cross = build_trace_cross_cell("reference_diff", CELLS)
    vectors = {
        "baseline_pre": torch.tensor([[1.0, 2.0], [4.0, 6.0]]),
        "baseline_post": torch.tensor([[2.0, 5.0], [7.0, 10.0]]),
        "new_post": torch.tensor([[4.0, 8.0], [5.0, 8.0]]),
    }

    block = cross(vectors, 2, torch.device("cpu"))

    assert isinstance(cross, ReferenceDiffCrossCell)
    assert cross.output_dim({cell: 2 for cell in CELLS}) == 4
    torch.testing.assert_close(
        block,
        torch.tensor([[3.0, 6.0, 1.0, 3.0], [1.0, 2.0, 3.0, 4.0]]),
    )


def test_reference_diff_zeros_only_the_contrasts_with_an_absent_required_cell():
    cross = ReferenceDiffCrossCell(CELLS)
    nan = torch.tensor([float("nan"), float("nan")])
    vectors = {
        "baseline_pre": torch.stack([torch.tensor([1.0, 2.0]), nan, torch.tensor([4.0, 5.0])]),
        "baseline_post": torch.stack([nan, torch.tensor([7.0, 8.0]), torch.tensor([8.0, 9.0])]),
        "new_post": torch.stack([torch.tensor([3.0, 6.0]), torch.tensor([9.0, 10.0]), nan]),
    }

    block = cross(vectors, 3, torch.device("cpu"))

    torch.testing.assert_close(
        block,
        torch.tensor([[2.0, 4.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 4.0, 4.0]]),
    )


def test_reference_diff_rejects_missing_cells_or_mismatched_pool_widths():
    with pytest.raises(ValueError, match="needs cells"):
        ReferenceDiffCrossCell(("baseline_pre", "new_post"))
    cross = ReferenceDiffCrossCell(CELLS)
    with pytest.raises(ValueError, match="equal pooled widths"):
        cross.output_dim({"baseline_pre": 2, "baseline_post": 3, "new_post": 2})
