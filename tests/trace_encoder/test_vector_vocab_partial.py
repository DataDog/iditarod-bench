"""Parity for the STV/SCPV feature-statistics extraction from fit_partial."""
import numpy as np
import pandas as pd
import pytest

from baselines.trace_encoder.data.vector.vocab import SCPVVocabulary, STVVocabulary


def _frame(trace_id, duration):
    return pd.DataFrame([
        dict(trace_id=trace_id, span_id="r", parent_id="0", service="root", start_time=0, duration=duration),
        dict(trace_id=trace_id, span_id="c", parent_id="r", service="child", start_time=1, duration=duration / 2),
    ])


def _original_partial(vocab, frames):
    stats = {}
    n_traces = 0
    for frame in frames:
        for _, group in frame.groupby("trace_id"):
            n_traces += 1
            for path, value in vocab._extract_features(group).items():
                v = float(value)
                s = stats.get(path)
                if s is None:
                    stats[path] = [1.0, v, v * v]
                else:
                    s[0] += 1.0
                    s[1] += v
                    s[2] += v * v
    return {"stats": stats, "n_traces": n_traces}


@pytest.mark.parametrize("cls", [STVVocabulary, SCPVVocabulary])
@pytest.mark.parametrize("size", [0, 1, 3])
def test_fit_partial_exact_order_count_and_subclass_features(cls, size):
    assert cls().fit_partial(iter(())) == {"stats": {}, "n_traces": 0}
    frames = [_frame("same-id", duration) for duration in [1e16, 4.1, 9.3]][:size]
    frames.insert(0, _frame("empty", 1).iloc[:0])
    # Repeated IDs in different frames still count as separate groups.
    expected = _original_partial(cls(), frames)
    partial = cls().fit_partial(iter(frames))
    assert partial == expected
    assert list(partial["stats"]) == list(expected["stats"])
    assert partial["n_traces"] == size
    assert all(type(value) is float for stat in partial["stats"].values() for value in stat)


@pytest.mark.parametrize("cls", [STVVocabulary, SCPVVocabulary])
@pytest.mark.parametrize("normalize", ["zscore", "log1p"])
def test_fit_streaming_merge_and_batch_parity(cls, normalize):
    frames = [_frame(str(i), duration) for i, duration in enumerate([4, 8, 12])]
    spans = pd.concat(frames)
    batch = cls(normalize).fit(spans, {"0", "1", "2"})
    stream = cls(normalize).fit_streaming(iter(frames))
    merged = cls.fit_merge([cls().fit_partial([f]) for f in frames], normalize)
    assert batch._paths == stream._paths == merged._paths
    for candidate in [stream, merged]:
        if normalize == "zscore":
            np.testing.assert_allclose(candidate._mean, batch._mean)
            np.testing.assert_allclose(candidate._std, batch._std)
        for key, vec in batch.transform(spans).items():
            np.testing.assert_allclose(candidate.transform(spans)[key], vec)
