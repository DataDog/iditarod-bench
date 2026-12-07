import warnings

import pandas as pd
from ranx import Qrels, Run
from ranx import evaluate as ranx_evaluate

from iditarod.config import NUM_LABELS

GRADED_METRICS = ["ndcg@5", "ndcg@10", "ndcg@20", "ndcg"]
BINARY_METRICS = [
    "precision@5",
    "precision@10",
    "precision@20",
    "recall@5",
    "recall@10",
    "recall@20",
    "mrr@5",
    "mrr@10",
    "mrr@20",
    "mrr",
    "map@5",
    "map@10",
    "map@20",
    "map",
]
ALL_METRICS = GRADED_METRICS + BINARY_METRICS

REQUIRED_PRED_COLUMNS = {"query_id", "trace_id", "score"}


def evaluate(
    predictions_df: pd.DataFrame,
    qrels_df: pd.DataFrame,
    queries_df: pd.DataFrame | None = None,
    group_col: str = "taxonomy",
) -> pd.DataFrame:
    """Compute IR metrics on predictions against qrels.

    Returns a DataFrame with an "All" row and optionally per-group rows
    (if queries_df is provided).

    Columns: [group, n_queries, n_binary_queries, *ALL_METRICS].
    """
    _validate_predictions(predictions_df, qrels_df)

    all_metrics = _compute_metrics(predictions_df, qrels_df)
    pred_qids = set(predictions_df["query_id"].unique())
    qrel_qids = set(qrels_df["query_id"].unique())
    n_all = len(pred_qids & qrel_qids)

    rows = [
        {
            group_col: "All",
            "n_queries": n_all,
            "n_binary_queries": all_metrics.pop("_n_binary_queries", 0),
            **all_metrics,
        }
    ]

    if queries_df is not None:
        for group_val, group_queries in queries_df.groupby(group_col):
            group_qids = set(group_queries["query_id"].unique())
            group_qrels = qrels_df[qrels_df["query_id"].isin(group_qids)]
            group_preds = predictions_df[predictions_df["query_id"].isin(group_qids)]

            if group_qrels.empty or group_preds.empty:
                continue

            group_metrics = _compute_metrics(group_preds, group_qrels)
            rows.append(
                {
                    group_col: group_val,
                    "n_queries": len(
                        group_qids & set(group_preds["query_id"].unique())
                    ),
                    "n_binary_queries": group_metrics.pop("_n_binary_queries", 0),
                    **group_metrics,
                }
            )

    col_order = [group_col, "n_queries", "n_binary_queries"] + ALL_METRICS
    df = pd.DataFrame(rows)
    return df[[c for c in col_order if c in df.columns]]


def print_results(
    results_df: pd.DataFrame,
    baseline_name: str = "",
    group_col: str = "taxonomy",
) -> None:
    """Pretty-print a results DataFrame (output of evaluate())."""
    skip_cols = {group_col, "n_queries", "n_binary_queries"}
    metric_cols = [c for c in results_df.columns if c not in skip_cols]
    title = f"Results: {baseline_name}" if baseline_name else "Results"

    header = f"  {'':<15s} {'n':>5s} {'n_bin':>5s}" + "".join(
        f" {m:>12s}" for m in metric_cols
    )
    width = max(len(header), len(title) + 4)
    sep = "=" * width
    thin_sep = "  " + "-" * (width - 2)

    print(f"\n{sep}")
    print(f"  {title}")
    print(f"  (n = all queries, n_bin = queries with exact match)")
    print(sep)
    print(header)
    print(thin_sep)

    for i, row in results_df.iterrows():
        nb = (
            int(row["n_binary_queries"])
            if "n_binary_queries" in row.index
            else int(row["n_queries"])
        )
        line = f"  {str(row[group_col]):<15s} {int(row['n_queries']):>5d} {nb:>5d}"
        line += "".join(f" {row[m]:>12.4f}" for m in metric_cols)
        print(line)
        if i == 0:
            print(thin_sep)

    print(sep)


# =============================================================================
# Internal
# =============================================================================


def _validate_predictions(predictions_df: pd.DataFrame, qrels_df: pd.DataFrame) -> None:
    missing = REQUIRED_PRED_COLUMNS - set(predictions_df.columns)
    if missing:
        raise ValueError(f"Predictions missing columns: {missing}")

    if not pd.api.types.is_numeric_dtype(predictions_df["score"]):
        raise ValueError("'score' column must be numeric")

    pred_qids = set(predictions_df["query_id"].unique())
    qrel_qids = set(qrels_df["query_id"].unique())
    missing_qids = qrel_qids - pred_qids
    if missing_qids:
        warnings.warn(
            f"{len(missing_qids)}/{len(qrel_qids)} query_ids in qrels have no "
            f"predictions (e.g. {sorted(missing_qids)[:5]}). "
            f"Metrics will be computed on the {len(qrel_qids - missing_qids)} covered queries only."
        )


def _compute_metrics(
    predictions_df: pd.DataFrame, qrels_df: pd.DataFrame
) -> dict[str, float]:
    """Compute graded + binary IR metrics for a single subset."""
    run_dict: dict[str, dict[str, float]] = {}
    pred_qids = predictions_df["query_id"].astype(str).tolist()
    pred_tids = predictions_df["trace_id"].astype(str).tolist()
    pred_scores = predictions_df["score"].astype(float).tolist()
    for qid, tid, score in zip(pred_qids, pred_tids, pred_scores):
        run_dict.setdefault(qid, {})[tid] = score
    run = Run(run_dict)

    # Graded qrels with exponential gain: 2^r - 1
    graded_dict: dict[str, dict[str, int]] = {}
    qrel_qids = qrels_df["query_id"].astype(str).tolist()
    qrel_tids = qrels_df["trace_id"].astype(str).tolist()
    qrel_rels = qrels_df["relevance"].astype(int).tolist()
    for qid, tid, rel in zip(qrel_qids, qrel_tids, qrel_rels):
        graded_dict.setdefault(qid, {})[tid] = (1 << rel) - 1
    graded_qrels = Qrels(graded_dict)

    # Binary qrels (label==max -> 1, else 0), restricted to queries with exact match
    max_rel = NUM_LABELS - 1
    qids_with_exact = {qid for qid, rel in zip(qrel_qids, qrel_rels) if rel == max_rel}
    binary_dict: dict[str, dict[str, int]] = {}
    for qid, tid, rel in zip(qrel_qids, qrel_tids, qrel_rels):
        if qid not in qids_with_exact:
            continue
        binary_dict.setdefault(qid, {})[tid] = 1 if rel == max_rel else 0
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=".*unsafe cast from uint64 to int64.*"
        )
        graded_results = ranx_evaluate(graded_qrels, run, GRADED_METRICS)
        if not isinstance(graded_results, dict):
            graded_results = {GRADED_METRICS[0]: graded_results}

        if binary_dict:
            binary_qrels = Qrels(binary_dict)
            binary_run_dict = {
                qid: scores for qid, scores in run_dict.items() if qid in binary_dict
            }
            binary_run = Run(binary_run_dict)
            binary_results = ranx_evaluate(binary_qrels, binary_run, BINARY_METRICS)
            if not isinstance(binary_results, dict):
                binary_results = {BINARY_METRICS[0]: binary_results}
        else:
            binary_results = {m: float("nan") for m in BINARY_METRICS}

    return {
        **graded_results,
        **binary_results,
        "_n_binary_queries": len(binary_dict),
    }
