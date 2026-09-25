import hashlib
import logging
import os
import shutil
import warnings
from collections import Counter
from pathlib import Path

from iditarod.io import data_root_key
from iditarod.config import DEFAULT_DATA_ROOT
from typing import Literal

import datasets as hf_datasets
import lightning as L
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from baselines.run_utils import resolve_model
from baselines.trace_encoder.data.dataset import TraceDataset
from baselines.trace_encoder.models.language_encoder.embeddinggemma import EMBEDDINGGEMMA_REVISIONS
from baselines.tr.dataset import (
    ListWiseCollator,
    ListWiseDataset,
    PairWiseCollator,
    PairWiseDataset,
    PointWiseCollator,
    PointWiseDataset,
)
from iditarod.tr.data import load_tr_data

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

logger = logging.getLogger(__name__)

CACHE_ROOT = Path("data/cache")
CANONICAL_MAX_PAIRS_PER_QUERY = 200


class TRDataModule(L.LightningDataModule):
    """Self-contained DataModule for Trace Retrieval.

    Inputs are cached as Arrow files on disk and memory-mapped,
    so DDP ranks share the same physical pages (no per-rank duplication).

    ``dataset_mode`` controls the train dataset type:

    - ``"pointwise"`` - :class:`PointWiseDataset` (one row = one query-trace pair).
    - ``"pairwise"`` - :class:`PairWiseDataset` (one row = one (query, trace+, trace-) triplet).
    - ``"listwise"`` - :class:`ListWiseDataset` (one item = one query with up
      to ``slate_length`` traces, flattened by the collator into a TRBatch).

    Val normally uses two :class:`PointWiseDataset` loaders (val split + train split)
    for metric monitoring. Projection-only stage 2 keeps only the val split. Predict
    always uses :class:`PointWiseDataset`.
    """

    def __init__(
        self,
        B: int,
        trace_dataset: TraceDataset,
        query_model_name: str | None = None,
        version: str | None = None,
        batch_size: int = 32,
        dataloader_num_workers: int = 0,
        val_ratio: float = 0.15,
        seed: int = 42,
        data_fraction: float = 1.0,
        test_data_fraction: float = 1.0,
        force_rebuild_cache: bool = False,
        dataset_mode: Literal["pointwise", "pairwise", "listwise"] = "pointwise",
        slate_length: int | None = 200,
        max_pairs_per_query: int | None = None,
        max_train_chunks_per_trace: int | None = None,
        data_root: str | Path | None = None,
        download: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.B = B
        self.version = version
        self.data_root = Path(data_root or DEFAULT_DATA_ROOT).expanduser().resolve()
        self.download = download
        self.trace_dataset = trace_dataset
        self.batch_size = batch_size
        self.dataloader_num_workers = dataloader_num_workers
        self.val_ratio = val_ratio
        self.seed = seed
        self.data_fraction = data_fraction
        self.test_data_fraction = test_data_fraction
        self.force_rebuild_cache = force_rebuild_cache
        self.dataset_mode = dataset_mode
        self.slate_length = slate_length
        self.max_pairs_per_query = max_pairs_per_query
        self.max_train_chunks_per_trace = max_train_chunks_per_trace

        # Keep the ORIGINAL repo_id for cache keys; resolve only for tokenizer loading.
        self._query_model_name = query_model_name  # caller resolves the "same as trace encoder" default
        query_model_resolved = resolve_model(self._query_model_name)
        logger.info("Loading query tokenizer: %s", self._query_model_name)
        tokenizer_kwargs = {}
        if not Path(query_model_resolved).is_dir() and query_model_resolved in EMBEDDINGGEMMA_REVISIONS:
            tokenizer_kwargs["revision"] = EMBEDDINGGEMMA_REVISIONS[query_model_resolved]
        self._query_tokenizer = AutoTokenizer.from_pretrained(query_model_resolved, **tokenizer_kwargs)
        if self._query_tokenizer.pad_token is None:
            self._query_tokenizer.pad_token = self._query_tokenizer.eos_token
        self._query_pad_id = self._query_tokenizer.pad_token_id or 0

        self.train_dataset: PointWiseDataset | PairWiseDataset | ListWiseDataset | None = None
        self.val_dataset: PointWiseDataset | None = None
        self.train_pointwise_dataset: PointWiseDataset | None = None
        self.predict_dataset: PointWiseDataset | None = None
        self._include_train_monitor = True
        self._eval_max_chunks_per_trace: int | None = None
        self._chunk_selection_seed: int | None = None

        self._data: dict[str, pd.DataFrame] | None = None
        self._query_ds: hf_datasets.Dataset | None = None
        self._query_id_to_idx: dict[str, int] | None = None

    # ------------------------------------------------------------------
    # Properties for external access (DualEncoder val metrics, train.py eval)
    # ------------------------------------------------------------------

    @property
    def queries_df(self) -> pd.DataFrame:
        if self._data is None:
            raise RuntimeError("setup() must be called before accessing queries_df")
        return self._data["queries"]

    @property
    def val_qrels_df(self) -> pd.DataFrame | None:
        if self.val_dataset is not None:
            return self.val_dataset.qrels_df
        return None

    @property
    def test_qrels_df(self) -> pd.DataFrame | None:
        if self.predict_dataset is not None:
            return self.predict_dataset.qrels_df
        return None

    # ------------------------------------------------------------------
    # Public hooks
    # ------------------------------------------------------------------

    def prepare_data(self) -> None:
        """Build the local TRDataModule cache (rank 0 only, Lightning barrier)."""
        if self.force_rebuild_cache:
            cache_dir = self._local_cache_dir()
            if cache_dir.exists():
                logger.info("force_rebuild_cache=True - removing %s", cache_dir)
                shutil.rmtree(cache_dir)

        if self._cache_ready():
            logger.info("TRDataModule cache ready: %s", self._local_cache_dir())
            return

        self._build_cache()

    def configure_projection_only_stage(
        self,
        max_pairs_per_query: int = CANONICAL_MAX_PAIRS_PER_QUERY,
        max_chunks_per_trace: int | None = None,
    ) -> None:
        """Rebuild stage 2 with one consistent trace representation across all splits."""
        self.max_pairs_per_query = max_pairs_per_query
        self.max_train_chunks_per_trace = max_chunks_per_trace
        self._eval_max_chunks_per_trace = max_chunks_per_trace
        self._chunk_selection_seed = self.seed if max_chunks_per_trace is not None else None
        self._include_train_monitor = False

        # The first Trainer already materialized a capped stage-1 dataset. Force
        # setup() to rebuild it before the projection-only Trainer starts.
        self.train_dataset = None
        self.val_dataset = None
        self.train_pointwise_dataset = None
        self.predict_dataset = None

    def setup(self, stage: str | None = None) -> None:
        if not self._cache_ready():
            raise RuntimeError(
                f"TRDataModule cache not found at {self._local_cache_dir()}. "
                "prepare_data() must run before setup() - this is automatic "
                "with trainer.fit() but must be called explicitly otherwise."
            )

        if self._query_ds is None:
            cache_dir = self._local_cache_dir()
            # The trace dataset opens its own store (graph SQLite / vector-language Arrow), loads
            # fitted state, and builds the trace_id -> row map.
            self.trace_dataset.attach(cache_dir)
            self._query_ds = hf_datasets.load_from_disk(str(cache_dir / "queries"))
            self._query_id_to_idx = {
                qid: i for i, qid in enumerate(self._query_ds["query_id"])
            }
            if not self.trace_dataset.cache_is_valid(cache_dir):
                raise RuntimeError(
                    f"Trace cache {cache_dir} fails manifest validation (schema drift vs current "
                    "code) - rebuild with force_rebuild_cache=True."
                )
            logger.info(
                "Loaded TRDataModule cache (mmap'd): %d traces, %d queries",
                len(self.trace_dataset), len(self._query_ds),
            )

        if self._data is None:
            cache_dir = self._local_cache_dir()
            self._data = {
                "queries": pd.read_parquet(str(cache_dir / "queries_meta.parquet")),
                "train_qrels": pd.read_parquet(str(cache_dir / "train_qrels.parquet")),
                "test_qrels": pd.read_parquet(str(cache_dir / "test_qrels.parquet")),
            }

        taxonomy_map = dict(zip(
            self._data["queries"]["query_id"], self._data["queries"]["taxonomy"],
        ))

        if stage in ("fit", "validate", None) and self.train_dataset is None:
            fit_train_qrels, fit_val_qrels = self._split_train_val()
            common = dict(
                query_ds=self._query_ds,
                query_id_to_idx=self._query_id_to_idx,
                trace_dataset=self.trace_dataset,
                taxonomy_map=taxonomy_map,
            )
            train_common = dict(
                common,
                max_chunks_per_trace=self.max_train_chunks_per_trace,
                chunk_selection_seed=self._chunk_selection_seed,
            )
            eval_common = dict(
                common,
                max_chunks_per_trace=self._eval_max_chunks_per_trace,
                chunk_selection_seed=self._chunk_selection_seed,
            )
            # augment=True wires the train-only per-access augmentation (graph SignFlip when
            # lap_eig_k > 0) - never on val/monitoring. The TraceDataset owns the transform and
            # no-ops for types/configs without one.
            self.val_dataset = PointWiseDataset(fit_val_qrels, **eval_common)
            self.train_pointwise_dataset = PointWiseDataset(fit_train_qrels, **eval_common)

            if self.dataset_mode == "pairwise":
                self.train_dataset = PairWiseDataset(
                    fit_train_qrels, **train_common, max_pairs_per_query=self.max_pairs_per_query,
                    seed=self.seed, augment=True,
                )
                logger.info(
                    "Fit stage: train=%d triplets, val=%d pairs, train_monitor=%d pairs",
                    len(self.train_dataset), len(self.val_dataset), len(self.train_pointwise_dataset),
                )
            elif self.dataset_mode == "listwise":
                self.train_dataset = ListWiseDataset(
                    fit_train_qrels, **train_common, slate_length=self.slate_length,
                    seed=self.seed, augment=True,
                )
                logger.info(
                    "Fit stage: train=%d queries (slate_length=%s), val=%d pairs, train_monitor=%d pairs",
                    len(self.train_dataset), self.slate_length, len(self.val_dataset),
                    len(self.train_pointwise_dataset),
                )
            else:
                self.train_dataset = PointWiseDataset(
                    fit_train_qrels,
                    **train_common,
                    augment=True,
                )
                logger.info(
                    "Fit stage: train=%d pairs, val=%d pairs, train_monitor=%d pairs",
                    len(self.train_dataset), len(self.val_dataset), len(self.train_pointwise_dataset),
                )

        if stage in ("predict", None) and self.predict_dataset is None:
            self.predict_dataset = PointWiseDataset(
                self._data["test_qrels"], self._query_ds, self._query_id_to_idx,
                self.trace_dataset, taxonomy_map=taxonomy_map,
                max_chunks_per_trace=self._eval_max_chunks_per_trace,
                chunk_selection_seed=self._chunk_selection_seed,
            )
            logger.info("Predict stage: %d test pairs", len(self.predict_dataset))

    def train_dataloader(self) -> DataLoader:
        return self._make_loader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> list[DataLoader]:
        loaders = [self._make_loader(self.val_dataset, shuffle=False)]
        if self._include_train_monitor:
            loaders.append(self._make_loader(self.train_pointwise_dataset, shuffle=False))
        return loaders

    def predict_dataloader(self) -> DataLoader:
        return self._make_loader(self.predict_dataset, shuffle=False)

    # ------------------------------------------------------------------
    # Private - cache management
    # ------------------------------------------------------------------

    def _cache_hash(self) -> str:
        # `version` and `B` are scoped via the path (see _scope_prefix), not the hash. The trace
        # dataset owns its value-affecting config via cache_fingerprint() (e.g. graph omits the GNN
        # architecture, so caches are shared across archs with identical features); the datamodule
        # contributes only its own task-level fields. encoder_type keeps the types disjoint.
        ds = self.trace_dataset
        key = (
            f"{ds.encoder_type}:"
            f"{self._query_model_name}:"
            f"{self.data_fraction}:"
            f"{self.test_data_fraction}"
            f"{ds.cache_fingerprint()}"
        )
        return hashlib.sha256(key.encode()).hexdigest()[:12]

    def _cache_label(self) -> str:
        return self.trace_dataset.cache_label

    def _scope_prefix(self) -> Path:
        """Local cache root for this (task, version, B). Shared by TRDataModule and embeddings."""
        return CACHE_ROOT / "tr" / f"v{self.version}" / data_root_key(self.data_root) / f"B{self.B}"


    def _local_cache_dir(self) -> Path:
        return self._scope_prefix() / "TRDataModule" / self._cache_label() / self._cache_hash()


    def _embedding_cache_root(self) -> Path:
        """Where LanguageEncoder embedding caches live for this (task, version, B)."""
        return self._scope_prefix() / "embeddings"


    def _cache_ready(self) -> bool:
        d = self._local_cache_dir()
        return (d / "_COMPLETE").exists()


    def _build_cache(self) -> None:
        cache_dir = self._local_cache_dir()
        logger.info("Building TRDataModule cache -> %s", cache_dir)

        data = load_tr_data(self.B, version=self.version, data_root=self.data_root, download=self.download)
        train_qrels = data["train_qrels"]
        test_qrels = data["test_qrels"]
        queries = data["queries"]
        if self.data_fraction < 1.0:
            train_qrels = train_qrels.iloc[:int(len(train_qrels) * self.data_fraction)].reset_index(drop=True)
        if self.test_data_fraction < 1.0:
            test_qrels = test_qrels.iloc[:int(len(test_qrels) * self.test_data_fraction)].reset_index(drop=True)
        if self.data_fraction < 1.0 or self.test_data_fraction < 1.0:
            all_qids = set(train_qrels["query_id"]) | set(test_qrels["query_id"])
            queries = queries[queries["query_id"].isin(all_qids)].reset_index(drop=True)

        # --- traces ---
        all_trace_ids = set(train_qrels["trace_id"]) | set(test_qrels["trace_id"])
        relevant_spans = data["traces"][data["traces"]["trace_id"].isin(all_trace_ids)]

        cache_dir.mkdir(parents=True, exist_ok=True)

        # TODO: split train/val before this fit (move split into prepare_data) - it currently fits on all train incl. val (mild val-only leak).
        # The TraceDataset owns the whole build: fit (no-op for language) -> save fitted state ->
        # build + persist (its store + the "traces" Arrow id-map) -> manifest.
        train_trace_ids = set(train_qrels["trace_id"])
        self.trace_dataset.fit(relevant_spans, train_trace_ids)
        self.trace_dataset.save_state(cache_dir)
        self.trace_dataset.persist(self.trace_dataset.build(relevant_spans), cache_dir)
        del relevant_spans
        self.trace_dataset.write_manifest(cache_dir)

        # --- queries ---
        query_inputs = self._tokenize_queries(queries)
        query_ids = list(query_inputs.keys())
        query_ds = hf_datasets.Dataset.from_dict({
            "query_id": query_ids,
            "input_ids": [query_inputs[qid]["input_ids"] for qid in query_ids],
            "attention_mask": [query_inputs[qid]["attention_mask"] for qid in query_ids],
        })
        query_ds.save_to_disk(str(cache_dir / "queries"))
        logger.info("Saved %d queries to TRDataModule cache", len(query_ds))
        del query_ds, query_inputs

        # --- metadata (persisted so setup() does no source I/O) ---
        queries.to_parquet(str(cache_dir / "queries_meta.parquet"))
        train_qrels.to_parquet(str(cache_dir / "train_qrels.parquet"))
        test_qrels.to_parquet(str(cache_dir / "test_qrels.parquet"))

        (cache_dir / "_COMPLETE").touch()

    # ------------------------------------------------------------------
    # Private - train/val split
    # ------------------------------------------------------------------

    def _split_train_val(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Split train qrels into train/val, stratified by taxonomy at query level."""
        train_qrels_df = self._data["train_qrels"]
        queries_df = self._data["queries"]
        query_taxonomy = dict(zip(queries_df["query_id"], queries_df["taxonomy"]))
        qrel_qids = train_qrels_df["query_id"].unique()
        valid_qids = sorted([qid for qid in qrel_qids if qid in query_taxonomy])
        taxonomies = [query_taxonomy[qid] for qid in valid_qids]

        counts = Counter(taxonomies)
        min_count = max(2, int(1 / self.val_ratio) + 1)
        rare = {cat for cat, n in counts.items() if n < min_count}
        if rare:
            warnings.warn(f"Merging rare taxonomy categories for stratification: {rare}")
            taxonomies = [t if t not in rare else "_other" for t in taxonomies]

        train_qids, val_qids = train_test_split(
            valid_qids,
            test_size=self.val_ratio,
            stratify=taxonomies,
            random_state=self.seed,
        )

        train_qid_set = set(train_qids)
        val_qid_set = set(val_qids)

        return (
            train_qrels_df[train_qrels_df["query_id"].isin(train_qid_set)].reset_index(drop=True),
            train_qrels_df[train_qrels_df["query_id"].isin(val_qid_set)].reset_index(drop=True),
        )

    # ------------------------------------------------------------------
    # Private - query tokenization
    # ------------------------------------------------------------------

    def _tokenize_queries(self, queries_df: pd.DataFrame) -> dict[str, dict]:
        texts = dict(zip(queries_df["query_id"], queries_df["nlq"]))
        ids = list(texts.keys())
        raw_texts = list(texts.values())
        logger.info("Tokenizing %d queries...", len(raw_texts))
        max_length = getattr(self._query_tokenizer, "model_max_length", 512)
        if max_length > 100_000:
            max_length = 512
        encoded = self._query_tokenizer(
            raw_texts, truncation=True, max_length=max_length, padding=False, return_attention_mask=True,
        )
        return {
            qid: {"input_ids": encoded["input_ids"][i], "attention_mask": encoded["attention_mask"][i]}
            for i, qid in enumerate(ids)
        }

    # ------------------------------------------------------------------
    # Private - DataLoader factories
    # ------------------------------------------------------------------

    def _make_loader(self, dataset: Dataset, *, shuffle: bool) -> DataLoader:
        if isinstance(dataset, PairWiseDataset):
            collator = PairWiseCollator(trace_collate=self.trace_dataset.collate, query_pad_id=self._query_pad_id)
        elif isinstance(dataset, ListWiseDataset):
            collator = ListWiseCollator(trace_collate=self.trace_dataset.collate, query_pad_id=self._query_pad_id)
        else:
            collator = PointWiseCollator(trace_collate=self.trace_dataset.collate, query_pad_id=self._query_pad_id)
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.dataloader_num_workers,
            persistent_workers=self.dataloader_num_workers > 0,
            collate_fn=collator,
        )
