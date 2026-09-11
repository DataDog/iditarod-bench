import json
import random as _random

import bm25s
import pandas as pd
from tqdm import tqdm


def serialize_traces(traces_df: pd.DataFrame) -> dict[str, str]:
    """Serialize spans into trace-level JSON strings.

    Returns dict mapping trace_id to JSON string of span list.
    """
    trace_texts = {}
    for trace_id, group in tqdm(traces_df.groupby("trace_id"), desc="Serializing traces"):
        trace_texts[trace_id] = json.dumps(group.to_dict(orient="records"))
    return trace_texts


def random_predict(qrels_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Assign uniform random scores to all qrels pairs."""
    rng = _random.Random(seed)
    scores = [rng.random() for _ in range(len(qrels_df))]
    return pd.DataFrame({
        "query_id": qrels_df["query_id"].values,
        "trace_id": qrels_df["trace_id"].values,
        "score": scores,
    })


def bm25_predict(
    traces_df: pd.DataFrame,
    queries_df: pd.DataFrame,
    qrels_df: pd.DataFrame,
) -> pd.DataFrame:
    """Score qrels pairs using BM25 over trace JSON representations."""
    qrel_trace_ids = set(qrels_df["trace_id"].unique())
    corpus_spans = traces_df[traces_df["trace_id"].isin(qrel_trace_ids)]
    trace_texts = serialize_traces(corpus_spans)

    corpus_ids = list(trace_texts.keys())
    corpus_docs = list(trace_texts.values())

    corpus_tokens = bm25s.tokenize(corpus_docs, show_progress=False)
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens, show_progress=False)

    trace_id_to_idx = {tid: idx for idx, tid in enumerate(corpus_ids)}
    query_id_to_text = dict(zip(queries_df["query_id"], queries_df["nlq"]))

    results = []
    for qid, group in tqdm(qrels_df.groupby("query_id"), desc="BM25 scoring"):
        query_text = query_id_to_text.get(qid)
        if query_text is None:
            continue

        query_tokens = bm25s.tokenize([query_text], show_progress=False)
        all_scores = retriever.get_scores(query_tokens.ids[0])

        for _, row in group.iterrows():
            idx = trace_id_to_idx.get(row["trace_id"])
            if idx is not None:
                results.append({
                    "query_id": qid,
                    "trace_id": row["trace_id"],
                    "score": float(all_scores[idx]),
                })

    return pd.DataFrame(results)
