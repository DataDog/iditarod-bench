"""DAGformer padding keeps ptr/CLS placement, paired indexing and gradients."""
import pytest
import torch

from baselines.trace_encoder.models.graph_encoders.dagformer.utils import pad_batch, pad_batch2


def _expected(feature, cls):
    zero = feature.new_zeros(1, feature.shape[-1])
    rows = [torch.cat([feature[:2], zero]), feature[2:5], torch.cat([zero] * 3)]
    if cls:
        rows = [torch.cat([row, feature[5 + i:6 + i]]) for i, row in enumerate(rows)]
    return torch.stack(rows)


@pytest.mark.parametrize("container", [list, tuple, None])
@pytest.mark.parametrize("cls", [False, True])
@pytest.mark.parametrize("return_mask", [False, True])
def test_pad_batch_and_pad_batch2_exact_values_masks_and_autograd(container, cls, return_mask):
    n = 8 if cls else 5
    ptr = torch.tensor([0, 2, 5, 5])
    x = [torch.arange(n * d, dtype=dtype).reshape(n, d).requires_grad_()
         for d, dtype in [(2, torch.float64), (3, torch.float32)]]
    tx = [(-f.detach()).requires_grad_() for f in x]
    inputs = container(x) if container else x[0]
    paired = container(tx) if container else tx[0]
    result = pad_batch(inputs, ptr, return_mask=return_mask)
    result2 = pad_batch2(inputs, paired, ptr, return_mask=return_mask)
    padded = result[0] if return_mask else result
    padded2, padded_tx = result2[:2]
    expected_mask = torch.tensor([[False, False, True], [False] * 3, [True] * 3])
    if cls:
        expected_mask = torch.cat([expected_mask, torch.zeros(3, 1, dtype=torch.bool)], dim=1)
    if return_mask:
        assert torch.equal(result[-1], expected_mask)
        assert torch.equal(result2[-1], expected_mask)
    for originals, values in [(x, padded), (x, padded2), (tx, padded_tx)]:
        for feature, value in zip(originals, values if container else [values]):
            expected = _expected(feature, cls)
            assert torch.equal(value, expected)
            assert value.dtype == feature.dtype and value.device == feature.device
            grad = torch.autograd.grad(value.sum(), feature, retain_graph=True)[0]
            expected_grad = torch.autograd.grad(expected.sum(), feature)[0]
            assert torch.equal(grad, expected_grad)
    if container:
        assert isinstance(padded, list) and isinstance(padded_tx, list)


def test_pad_batch2_retains_malformed_pair_indexing():
    x = [torch.ones(2, 1), torch.ones(2, 1)]
    with pytest.raises(IndexError):
        pad_batch2(x, x[:1], torch.tensor([0, 2]))
    _, tx = pad_batch2(x[:1], x, torch.tensor([0, 2]))
    assert torch.count_nonzero(tx[1]) == 0  # Extra tx entries are allocated, not truncated.
