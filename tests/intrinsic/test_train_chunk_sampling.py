import numpy as np
import pandas as pd
import pytest

from baselines.config import TraceEncoderConfig
from baselines.intrinsic.dataset import IntrinsicDataset


def test_train_chunk_sampling_caps_and_preserves_chunk_order(monkeypatch) -> None:
    trace_dataset = _TraceDataset(["chunk-0", "chunk-1", "chunk-2", "chunk-3"])
    dataset = IntrinsicDataset(
        _labels(),
        trace_dataset,
        {"positive": 1},
        augment=True,
        max_chunks_per_trace=2,
    )
    monkeypatch.setattr(np.random, "choice", lambda *_args, **_kwargs: np.array([3, 1]))

    _, _, chunks = dataset[0]

    assert chunks == ["chunk-1", "chunk-3"]


def test_chunk_sampling_is_disabled_when_cap_is_none() -> None:
    chunks = ["chunk-0", "chunk-1", "chunk-2"]
    dataset = IntrinsicDataset(
        _labels(),
        _TraceDataset(chunks),
        {"positive": 1},
        max_chunks_per_trace=None,
    )

    assert dataset[0][2] == chunks


@pytest.mark.parametrize("value", [0, -1])
def test_chunk_sampling_cap_must_be_positive(value: int) -> None:
    with pytest.raises(ValueError, match="max_train_chunks_per_trace"):
        TraceEncoderConfig(
            encoder_type="language",
            chunking=True,
            max_train_chunks_per_trace=value,
        )


def _labels() -> pd.DataFrame:
    return pd.DataFrame({"trace_id": ["trace-1"], "label": ["positive"]})


class _TraceDataset:
    def __init__(self, sample: list[str]) -> None:
        self.id_to_idx = {"trace-1": 0}
        self._sample = sample

    def get_by_id(self, trace_id: str, augment: bool = False) -> list[str]:
        assert trace_id == "trace-1"
        return list(self._sample)
