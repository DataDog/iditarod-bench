import pandas as pd
import pytest

from baselines.tr.naive import bm25_predict, random_predict, serialize_traces


def test_tr_random_predict_preserves_pairs_and_seed():
    qrels = pd.DataFrame(
        {"query_id": ["q2", "q1", "q2"], "trace_id": ["z", "a", "z"], "relevance": [0, 3, 1]},
        index=[8, 3, 1],
    )
    expected = qrels[["query_id", "trace_id"]].reset_index(drop=True).assign(
        score=[0.6394267984578837, 0.025010755222666936, 0.27502931836911926]
    )
    pd.testing.assert_frame_equal(random_predict(qrels), expected)
    pd.testing.assert_frame_equal(random_predict(qrels, seed=42), expected)
    pd.testing.assert_frame_equal(random_predict(qrels.assign(relevance=0)), expected)
    assert random_predict(qrels, seed=7)["score"].tolist() != expected["score"].tolist()
    assert random_predict(qrels.iloc[:0]).columns.tolist() == ["query_id", "trace_id", "score"]


def test_tr_serialize_traces_keeps_json_format_group_and_span_order():
    traces = pd.DataFrame({
        "trace_id": ["z", "a", "z"],
        "service": ["caf\u00e9", "database", 'quote"'],
        "duration": [2, 1, 3],
    })
    assert list(serialize_traces(traces)) == ["a", "z"]
    assert serialize_traces(traces) == {
        "a": '[{"trace_id": "a", "service": "database", "duration": 1}]',
        "z": '[{"trace_id": "z", "service": "caf\\u00e9", "duration": 2}, {"trace_id": "z", "service": "quote\\\"", "duration": 3}]',
    }
    assert serialize_traces(traces.iloc[:0]) == {}


def test_tr_bm25_keeps_qrels_population_group_order_and_scores():
    traces = pd.DataFrame({
        "trace_id": ["z", "a", "a", "unused"],
        "service": ["checkout", "database", "database", "checkout"],
    })
    queries = pd.DataFrame({"query_id": ["q2", "q1"], "nlq": ["database", "checkout"]})
    qrels = pd.DataFrame({
        "query_id": ["q2", "q1", "q1", "q2", "q1", "q_missing", "q2"],
        "trace_id": ["a", "z", "a", "z", "missing", "a", "a"],
    })
    before = [frame.copy(deep=True) for frame in (traces, queries, qrels)]
    predictions = bm25_predict(traces, queries, qrels)
    assert predictions.columns.tolist() == ["query_id", "trace_id", "score"]
    assert predictions[["query_id", "trace_id"]].values.tolist() == [
        ["q1", "z"], ["q1", "a"], ["q2", "a"], ["q2", "z"], ["q2", "a"],
    ]
    # Frozen from the pre-move implementation, including its token-ID handling.
    assert predictions["score"].tolist() == pytest.approx([
        0.08579838275909424, 0.0941014513373375, 0.0941014513373375,
        0.08579838275909424, 0.0941014513373375,
    ])
    pd.testing.assert_frame_equal(bm25_predict(traces, queries, qrels), predictions)
    for frame, original in zip((traces, queries, qrels), before):
        pd.testing.assert_frame_equal(frame, original)
