import hashlib
import warnings
from typing import Callable, NamedTuple

import datasets as hf_datasets
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from baselines.trace_encoder.data.dataset import TraceBatch, TraceDataset
from baselines.trace_encoder.data.language import pad_batch


# =============================================================================
# Batch types
# =============================================================================


class TRBatch(NamedTuple):
    """Collated batch for trace retrieval (one query-trace pair per row).

    Used by both :class:`PointWiseCollator` and :class:`ListWiseCollator`.
    In the listwise case each query appears K times (once per trace in its slate)
    and padded positions have ``mask == False``.
    """

    query_batch: dict[str, torch.Tensor]  # {input_ids, attention_mask}: (N, seq_q)
    trace_batch: TraceBatch               # encoder-specific (see TraceBatch alias)
    labels: torch.Tensor                   # (N,) relevance scores
    mask: torch.Tensor                     # (N,) bool - False for padded positions
    query_ids: list[str]                   # length N
    trace_ids: list[str]                   # length N
    taxonomies: list[str]                  # length N


class TRPairWiseBatch(NamedTuple):
    """Collated batch for pairwise margin ranking (one triplet per row).

    Each row is a (query, trace_pos, trace_neg) triplet where the positive
    trace has strictly higher relevance than the negative.
    """

    query_batch: dict[str, torch.Tensor]  # {input_ids, attention_mask}: (N, seq_q)
    trace_pos_batch: TraceBatch           # encoder-specific (see TraceBatch alias)
    trace_neg_batch: TraceBatch           # encoder-specific (see TraceBatch alias)
    query_ids: list[str]                   # length N
    trace_pos_ids: list[str]               # length N
    trace_neg_ids: list[str]               # length N
    taxonomies: list[str]                  # length N


# =============================================================================
# Collators
# =============================================================================


class PointWiseCollator:
    """Picklable collate fn for PointWiseDataset. Returns TRBatch."""

    def __init__(self, trace_collate: Callable, query_pad_id: int):
        self._trace_collate = trace_collate
        self._query_pad_id = query_pad_id

    def __call__(self, batch: list[tuple]) -> TRBatch:
        query_tokens, trace_tokens, labels, query_ids, trace_ids, taxonomies = zip(*batch)
        n = len(labels)
        return TRBatch(
            query_batch=pad_batch(query_tokens, self._query_pad_id),
            trace_batch=self._trace_collate(trace_tokens),
            labels=torch.tensor(labels, dtype=torch.float32),
            mask=torch.ones(n, dtype=torch.bool),
            query_ids=list(query_ids),
            trace_ids=list(trace_ids),
            taxonomies=list(taxonomies),
        )


class PairWiseCollator:
    """Picklable collate fn for PairWiseDataset. Returns TRPairWiseBatch."""

    def __init__(self, trace_collate: Callable, query_pad_id: int):
        self._trace_collate = trace_collate
        self._query_pad_id = query_pad_id

    def __call__(self, batch: list[tuple]) -> TRPairWiseBatch:
        query_tokens, trace_pos_tokens, trace_neg_tokens, query_ids, trace_pos_ids, trace_neg_ids, taxonomies = zip(*batch)
        return TRPairWiseBatch(
            query_batch=pad_batch(query_tokens, self._query_pad_id),
            trace_pos_batch=self._trace_collate(trace_pos_tokens),
            trace_neg_batch=self._trace_collate(trace_neg_tokens),
            query_ids=list(query_ids),
            trace_pos_ids=list(trace_pos_ids),
            trace_neg_ids=list(trace_neg_ids),
            taxonomies=list(taxonomies),
        )


class ListWiseCollator:
    """Picklable collate fn for ListWiseDataset.

    Flattens the query-level output into a standard :class:`TRBatch`
    (one row per query-trace pair).  Each query's tokens are repeated K
    times so the model's forward pass needs no changes.  Padded positions
    have ``mask == False``.
    """

    def __init__(self, trace_collate: Callable, query_pad_id: int):
        self._trace_collate = trace_collate
        self._query_pad_id = query_pad_id

    def __call__(self, batch: list[tuple]) -> TRBatch:
        queries, trace_lists, rels_lists, qids, tid_lists, taxos = zip(*batch)

        # Flatten: repeat each query K times, flatten traces/labels/ids
        flat_queries = []
        flat_traces = []
        flat_labels: list[float] = []
        flat_qids: list[str] = []
        flat_tids: list[str] = []
        flat_taxos: list[str] = []

        for qi, traces, rels, qid, tids, taxo in zip(
            queries, trace_lists, rels_lists, qids, tid_lists, taxos,
        ):
            for t, r, tid in zip(traces, rels, tids):
                flat_queries.append(qi)
                flat_traces.append(t)
                flat_labels.append(r)
                flat_qids.append(qid)
                flat_tids.append(tid)
                flat_taxos.append(taxo)

        mask = torch.tensor([r >= 0.0 for r in flat_labels], dtype=torch.bool)
        return TRBatch(
            query_batch=pad_batch(tuple(flat_queries), self._query_pad_id),
            trace_batch=self._trace_collate(tuple(flat_traces)),
            labels=torch.tensor(flat_labels, dtype=torch.float32),
            mask=mask,
            query_ids=flat_qids,
            trace_ids=flat_tids,
            taxonomies=flat_taxos,
        )


# =============================================================================
# Datasets
# =============================================================================


class _BaseTRDataset(Dataset):
    """Common task structure for all TR dataset variants.

    Pure task structure: it holds the qrels + query tokens and pulls trace features by id from
    a composed :class:`~baselines.trace_encoder.data.dataset.TraceDataset` (``get_by_id`` / ``empty``).
    All trace-read complexity lives in the TraceDataset, not here.
    """

    def __init__(
        self,
        qrels_df: pd.DataFrame,
        query_ds: hf_datasets.Dataset,
        query_id_to_idx: dict[str, int],
        trace_dataset: TraceDataset,
        taxonomy_map: dict[str, str] | None = None,
        augment: bool = False,
        *,
        max_chunks_per_trace: int | None = None,
        chunk_selection_seed: int | None = None,
        dataset_name: str = "TRDataset",
    ):
        self.qrels_df = _validate_qrels(qrels_df, query_id_to_idx, trace_dataset, dataset_name)
        self._query_ds = query_ds
        self._query_id_to_idx = query_id_to_idx
        self._trace_dataset = trace_dataset
        self._taxonomy_map = taxonomy_map or {}
        self._augment = augment  # train-only per-access augmentation (graph SignFlip)
        self._max_chunks_per_trace = max_chunks_per_trace
        self._chunk_selection_seed = chunk_selection_seed

    def _fetch_query(self, query_id: str) -> dict:
        q_row = self._query_ds[self._query_id_to_idx[query_id]]
        return {"input_ids": q_row["input_ids"], "attention_mask": q_row["attention_mask"]}

    def _fetch_trace(self, trace_id: str):
        sample = self._trace_dataset.get_by_id(trace_id, augment=self._augment)
        if (
            self._max_chunks_per_trace is not None
            and len(sample) > self._max_chunks_per_trace
        ):
            rng = self._chunk_selection_rng(trace_id)
            indices = np.sort(rng.choice(
                len(sample),
                size=self._max_chunks_per_trace,
                replace=False,
            ))
            sample = [sample[index] for index in indices]
        return sample

    def _chunk_selection_rng(self, trace_id: str):
        if self._chunk_selection_seed is None:
            return np.random
        digest = hashlib.sha256(
            f"{self._chunk_selection_seed}:{trace_id}".encode()
        ).digest()
        return np.random.default_rng(int.from_bytes(digest[:8], "little"))

    def _dummy_trace(self):
        return self._trace_dataset.empty()


class PointWiseDataset(_BaseTRDataset):
    """Pointwise dataset: each item is a single (query, trace, relevance) triple.

    Used for MSE loss training and for exhaustive val/predict scoring.
    """

    def __init__(
        self,
        qrels_df: pd.DataFrame,
        query_ds: hf_datasets.Dataset,
        query_id_to_idx: dict[str, int],
        trace_dataset: TraceDataset,
        taxonomy_map: dict[str, str] | None = None,
        augment: bool = False,
        max_chunks_per_trace: int | None = None,
        chunk_selection_seed: int | None = None,
    ):
        super().__init__(
            qrels_df, query_ds, query_id_to_idx, trace_dataset,
            taxonomy_map, augment, max_chunks_per_trace=max_chunks_per_trace,
            chunk_selection_seed=chunk_selection_seed,
            dataset_name="PointWiseDataset",
        )
        self._query_ids = self.qrels_df["query_id"].values
        self._trace_ids = self.qrels_df["trace_id"].values
        self._relevances = self.qrels_df["relevance"].values.astype(np.float32)

    def __len__(self) -> int:
        return len(self.qrels_df)

    def __getitem__(self, idx: int) -> tuple:
        qid = str(self._query_ids[idx])
        qi = self._fetch_query(qid)
        ti = self._fetch_trace(str(self._trace_ids[idx]))
        return qi, ti, float(self._relevances[idx]), qid, str(self._trace_ids[idx]), self._taxonomy_map.get(qid, "")


class PairWiseDataset(_BaseTRDataset):
    """Pairwise dataset: each item is a (query, trace_pos, trace_neg) triplet.

    All comparable pairs (i, j) where label_i > label_j within each query are
    pre-mined at init time. When ``max_pairs_per_query`` is set, a random
    subset of pairs is kept per query to control dataset size.

    Used for margin ranking loss training.
    """

    def __init__(
        self,
        qrels_df: pd.DataFrame,
        query_ds: hf_datasets.Dataset,
        query_id_to_idx: dict[str, int],
        trace_dataset: TraceDataset,
        taxonomy_map: dict[str, str] | None = None,
        max_pairs_per_query: int | None = None,
        seed: int = 42,
        augment: bool = False,
        max_chunks_per_trace: int | None = None,
        chunk_selection_seed: int | None = None,
    ):
        super().__init__(
            qrels_df, query_ds, query_id_to_idx, trace_dataset,
            taxonomy_map, augment, max_chunks_per_trace=max_chunks_per_trace,
            chunk_selection_seed=chunk_selection_seed,
            dataset_name="PairWiseDataset",
        )
        self._query_ids_arr = self.qrels_df["query_id"].values
        self._trace_ids_arr = self.qrels_df["trace_id"].values
        self._relevances = self.qrels_df["relevance"].values.astype(np.float32)

        # Pre-mine all (query_id, pos_row_idx, neg_row_idx) triplets
        rng = np.random.default_rng(seed)
        self._triplets: list[tuple[str, int, int]] = []
        for qid, grp in self.qrels_df.groupby("query_id"):
            indices = grp.index.tolist()
            rels = self._relevances[indices]
            query_pairs = []
            for i_local, i_global in enumerate(indices):
                for j_local, j_global in enumerate(indices):
                    if rels[i_local] > rels[j_local]:
                        query_pairs.append((str(qid), i_global, j_global))
            if max_pairs_per_query is not None and len(query_pairs) > max_pairs_per_query:
                sel = rng.choice(len(query_pairs), max_pairs_per_query, replace=False)
                query_pairs = [query_pairs[i] for i in sel]
            self._triplets.extend(query_pairs)

        if not self._triplets:
            raise ValueError("PairWiseDataset: no triplets mined - all queries may have uniform relevance")

    def __len__(self) -> int:
        return len(self._triplets)

    def __getitem__(self, idx: int) -> tuple:
        qid, pos_idx, neg_idx = self._triplets[idx]
        qi = self._fetch_query(qid)
        pos_tid = str(self._trace_ids_arr[pos_idx])
        neg_tid = str(self._trace_ids_arr[neg_idx])
        return qi, self._fetch_trace(pos_tid), self._fetch_trace(neg_tid), qid, pos_tid, neg_tid, self._taxonomy_map.get(qid, "")


class ListWiseDataset(_BaseTRDataset):
    """Query-level dataset: each item is one query with up to K judged traces.

    Queries with more than ``slate_length`` traces are randomly subsampled.
    Queries with fewer traces are padded (``label == -1``, empty trace_id);
    the loss ignores these positions.
    """

    def __init__(
        self,
        qrels_df: pd.DataFrame,
        query_ds: hf_datasets.Dataset,
        query_id_to_idx: dict[str, int],
        trace_dataset: TraceDataset,
        slate_length: int | None = 200,
        taxonomy_map: dict[str, str] | None = None,
        seed: int = 42,
        augment: bool = False,
        max_chunks_per_trace: int | None = None,
        chunk_selection_seed: int | None = None,
    ):
        super().__init__(
            qrels_df, query_ds, query_id_to_idx, trace_dataset,
            taxonomy_map, augment, max_chunks_per_trace=max_chunks_per_trace,
            chunk_selection_seed=chunk_selection_seed,
            dataset_name="ListWiseDataset",
        )
        self._slate_length = slate_length
        self._seed = seed

        # Group by query: list of (query_id, trace_ids, relevances)
        self._groups: list[tuple[str, list[str], np.ndarray]] = []
        for qid, grp in self.qrels_df.groupby("query_id"):
            self._groups.append((
                str(qid),
                grp["trace_id"].tolist(),
                grp["relevance"].values.astype(np.float32),
            ))

    def __len__(self) -> int:
        return len(self._groups)

    def __getitem__(self, idx: int) -> tuple:
        qid, trace_ids, relevances = self._groups[idx]
        qi = self._fetch_query(qid)

        # Subsample if slate_length is set and query has more traces.
        n = len(trace_ids)
        if self._slate_length is not None and n > self._slate_length:
            rng = np.random.default_rng(self._seed + idx)
            sel = rng.choice(n, self._slate_length, replace=False)
            sel_tids = [trace_ids[i] for i in sel]
            sel_rels = relevances[sel]
        else:
            sel_tids = trace_ids
            sel_rels = relevances

        out_traces = []
        out_tids: list[str] = []
        out_rels: list[float] = []
        for tid, rel in zip(sel_tids, sel_rels):
            out_traces.append(self._fetch_trace(str(tid)))
            out_tids.append(str(tid))
            out_rels.append(float(rel))

        # Pad to slate_length
        if self._slate_length is not None:
            for _ in range(self._slate_length - len(out_traces)):
                out_traces.append(self._dummy_trace())
                out_tids.append("")
                out_rels.append(-1.0)

        return qi, out_traces, out_rels, qid, out_tids, self._taxonomy_map.get(qid, "")


# =============================================================================
# Helpers
# =============================================================================

def _validate_qrels(
    qrels_df: pd.DataFrame,
    query_id_to_idx: dict[str, int],
    trace_dataset: TraceDataset,
    dataset_name: str,
) -> pd.DataFrame:
    """Filter qrels to rows whose IDs exist in the query Arrow + the trace dataset, warn/raise
    on large drops."""
    valid_mask = (
        qrels_df["query_id"].isin(query_id_to_idx)
        & qrels_df["trace_id"].isin(trace_dataset.id_to_idx)
    )
    n_dropped = int((~valid_mask).sum())
    if n_dropped > 0:
        pct = 100 * n_dropped / len(qrels_df)
        msg = (
            f"{dataset_name}: dropped {n_dropped}/{len(qrels_df)} rows "
            f"({pct:.1f}%) with missing query/trace IDs"
        )
        if pct > 50:
            raise ValueError(msg + " - this likely indicates a cache/data mismatch")
        warnings.warn(msg)

    df = qrels_df[valid_mask].reset_index(drop=True)
    if len(df) == 0:
        raise ValueError(f"{dataset_name} is empty after filtering - check cache and data_fraction")
    return df
