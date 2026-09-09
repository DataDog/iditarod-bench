import hashlib
import json
import logging
import math
import shutil
import time
from pathlib import Path

from iditarod.io import data_root_key
from iditarod.config import DEFAULT_DATA_ROOT
from typing import Callable

import lightning as L
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from torch.utils.data import DataLoader

from baselines.intrinsic.dataset import IntrinsicCollator, IntrinsicDataset
from baselines.trace_encoder.data.batching import DistributedLoadBalancedSampler
from baselines.trace_encoder.data.factory import build_trace_dataset
from baselines.trace_encoder.data.language import LanguageTraceDataset
from baselines.trace_encoder.models.factory import encoder_dense_struct
from iditarod.config import ROOT_PARENT

CACHE_ROOT = Path("data/cache")
VALIDATION_SPLIT_SEED = 42
GROUP_VALIDATION_CANDIDATES = 256

logger = logging.getLogger(__name__)


def intrinsic_train_val_split(
    train_labels: pd.DataFrame,
    val_ratio: float,
    seed: int = VALIDATION_SPLIT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically split public train labels, stratified only by class."""
    train, val = train_test_split(
        train_labels,
        test_size=val_ratio,
        random_state=seed,
        stratify=train_labels["label"],
    )
    return train.reset_index(drop=True), val.reset_index(drop=True)


def intrinsic_root_service_train_val_split(
    train_labels: pd.DataFrame,
    traces: pd.DataFrame,
    val_ratio: float,
    min_val_services: int = 1,
    seed: int = VALIDATION_SPLIT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split public train labels into disjoint root-service groups."""
    roots = traces.loc[
        traces["parent_id"].eq(ROOT_PARENT),
        ["trace_id", "service"],
    ].rename(columns={"service": "root_service"})
    if roots["trace_id"].duplicated().any():
        raise ValueError("Expected exactly one root span per trace")
    assignments = train_labels[["trace_id", "label"]].merge(
        roots,
        on="trace_id",
        how="left",
        validate="one_to_one",
    )
    if assignments["root_service"].isna().any():
        raise ValueError("Training labels contain traces without a root service")
    service_count = assignments["root_service"].nunique()
    if service_count < 2:
        raise ValueError("Root-service validation needs at least two services")
    if min_val_services < 1:
        raise ValueError("min_val_services must be at least 1")
    val_service_count = min(
        max(math.ceil(val_ratio * service_count), min_val_services),
        service_count - 1,
    )

    splitter = GroupShuffleSplit(
        n_splits=GROUP_VALIDATION_CANDIDATES,
        test_size=val_service_count,
        random_state=seed,
    )
    best = None
    for train_indices, val_indices in splitter.split(
        assignments,
        assignments["label"],
        assignments["root_service"],
    ):
        train = assignments.iloc[train_indices]
        val = assignments.iloc[val_indices]
        if set(train["label"]) != set(assignments["label"]) or set(val["label"]) != set(
            assignments["label"]
        ):
            continue
        quality = _group_split_quality(assignments, train, val, val_ratio)
        candidate = (quality, train_indices, val_indices)
        if best is None or quality < best[0]:
            best = candidate
    if best is None:
        raise ValueError(
            "Unable to make a root-service-disjoint validation split with all labels"
        )
    _, train_indices, val_indices = best
    train_services = set(assignments.iloc[train_indices]["root_service"])
    val_services = set(assignments.iloc[val_indices]["root_service"])
    logger.info(
        "Intrinsic root-service validation split: traces train=%d val=%d; "
        "services train=%d val=%d overlap=%d",
        len(train_indices),
        len(val_indices),
        len(train_services),
        len(val_services),
        len(train_services & val_services),
    )
    columns = ["trace_id", "label"]
    return (
        assignments.iloc[train_indices][columns].reset_index(drop=True),
        assignments.iloc[val_indices][columns].reset_index(drop=True),
    )


def _group_split_quality(
    assignments: pd.DataFrame,
    train: pd.DataFrame,
    val: pd.DataFrame,
    val_ratio: float,
) -> tuple:
    overall_label_shares = assignments["label"].value_counts(normalize=True)
    label_error = sum(
        (split["label"].value_counts(normalize=True) - overall_label_shares).abs().sum()
        for split in (train, val)
    )
    size_error = abs(len(val) / len(assignments) - val_ratio)
    val_services = tuple(sorted(str(value) for value in val["root_service"].unique()))
    return float(label_error + size_error), float(label_error), val_services


class IntrinsicDataModule(L.LightningDataModule):
    """Build and serve cached trace representations for one intrinsic task."""

    def __init__(
        self,
        task: str,
        classes: tuple[str, ...],
        data_loader: Callable,
        trace_encoder_cfg,
        seed: int = 0,
        version: str | None = None,
        train_source: str | None = None,
        test_sources: list[str] | tuple[str, ...] | None = None,
        batch_size: int = 32,
        val_ratio: float = 0.15,
        intrinsic_val_split: str = "trace_stratified",
        min_root_service_val_services: int = 1,
        data_fraction: float = 1.0,
        test_data_fraction: float = 1.0,
        dataloader_num_workers: int = 0,
        force_rebuild_cache: bool = False,
        data_root: str | Path | None = None,
        download: bool = True,
        **kwargs,
    ) -> None:
        super().__init__()
        if len(classes) < 2 or len(set(classes)) != len(classes):
            raise ValueError("classes must contain at least two unique labels")
        self.task = task
        self.classes = tuple(classes)
        self._data_loader = data_loader
        self.trace_encoder_cfg = trace_encoder_cfg
        self.seed = seed
        self.version = version
        self.data_root = Path(data_root or DEFAULT_DATA_ROOT).expanduser().resolve()
        self.download = download
        self.train_source = train_source
        self.test_sources = tuple(test_sources or ())
        self.batch_size = batch_size
        self.val_ratio = val_ratio
        self.intrinsic_val_split = intrinsic_val_split
        self.min_root_service_val_services = min_root_service_val_services
        self.data_fraction = data_fraction
        self.test_data_fraction = test_data_fraction
        self.dataloader_num_workers = dataloader_num_workers
        self.force_rebuild_cache = force_rebuild_cache

        self.class_to_index = {label: index for index, label in enumerate(self.classes)}
        self.trace_dataset = None
        self.train_set: IntrinsicDataset | None = None
        self.val_set: IntrinsicDataset | None = None
        self.test_set: IntrinsicDataset | None = None
        self.val_labels_df: pd.DataFrame | None = None
        self.test_labels_df: pd.DataFrame | None = None
        self.class_weights: list[float] | None = None

    @property
    def cache_dir(self) -> Path:
        """Resolved local feature-cache directory, available before cache creation."""
        trace_dataset = build_trace_dataset(self.trace_encoder_cfg)
        payload = {
            "trace_encoder": trace_dataset.cache_fingerprint(),
            "state_is_split_dependent": trace_dataset.state_is_split_dependent,
            "train_source": self.train_source,
            "test_sources": self.test_sources,
            "val_ratio": self.val_ratio,
            "intrinsic_val_split": self.intrinsic_val_split,
            "min_root_service_val_services": self.min_root_service_val_services,
            "split_seed": VALIDATION_SPLIT_SEED,
            "data_fraction": self.data_fraction,
            "test_data_fraction": self.test_data_fraction,
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode()
        ).hexdigest()[:16]
        return (
            self._cache_scope()
            / "IntrinsicDataModule"
            / trace_dataset.cache_label
            / digest
        )

    def prepare_data(self) -> None:
        """Build or reuse a complete local cache of released task data."""
        started = time.perf_counter()
        cache_dir = self.cache_dir
        if self.force_rebuild_cache and cache_dir.exists():
            logger.info("force_rebuild_cache=True - removing %s", cache_dir)
            shutil.rmtree(cache_dir)
        if self._cache_ready():
            logger.info("Intrinsic cache ready: %s", cache_dir)
            self._log_cache_timing("local_hit", started)
            return
        self._build_cache()

    def setup(self, stage: str | None = None) -> None:
        """Attach the feature store and materialize the requested label datasets."""
        if not self._cache_ready():
            raise RuntimeError(
                f"Intrinsic cache not found at {self.cache_dir}; prepare_data() must run first."
            )
        if self.trace_dataset is None:
            self.trace_dataset = build_trace_dataset(self.trace_encoder_cfg)
            self.trace_dataset.attach(self.cache_dir)
            if not self.trace_dataset.cache_is_valid(self.cache_dir):
                raise RuntimeError(
                    f"Trace cache {self.cache_dir} fails manifest validation; rebuild it."
                )

        if stage in ("fit", "validate", None) and self.train_set is None:
            train_labels = pd.read_parquet(self.cache_dir / "train_labels.parquet")
            val_labels = pd.read_parquet(self.cache_dir / "val_labels.parquet")
            self.train_set = IntrinsicDataset(
                train_labels,
                self.trace_dataset,
                self.class_to_index,
                augment=True,
                max_chunks_per_trace=self.trace_encoder_cfg.max_train_chunks_per_trace,
            )
            self.val_set = IntrinsicDataset(
                val_labels,
                self.trace_dataset,
                self.class_to_index,
            )
            self.val_labels_df = self.val_set.labels_df
            self.class_weights = _balanced_class_weights(
                train_labels,
                self.classes,
            )
            logger.info(
                "%s fit data: %s train / %s val traces",
                self.task,
                f"{len(self.train_set):,}",
                f"{len(self.val_set):,}",
            )

        if stage in ("predict", "test", None) and self.test_set is None:
            test_labels = pd.read_parquet(self.cache_dir / "test_labels.parquet")
            self.test_set = IntrinsicDataset(
                test_labels,
                self.trace_dataset,
                self.class_to_index,
            )
            label_columns = ["trace_id", "label"]
            if "source" in test_labels.columns:
                label_columns.append("source")
            self.test_labels_df = test_labels[label_columns].reset_index(drop=True)
            if "source" in self.test_labels_df.columns:
                counts = self.test_labels_df["source"].value_counts(sort=False)
                details = ", ".join(
                    f"{source}={count:,}" for source, count in counts.items()
                )
                logger.info(
                    "%s test data: %s (%s)",
                    self.task,
                    f"{len(self.test_set):,}",
                    details,
                )
            else:
                logger.info(
                    "%s test data: %s traces", self.task, f"{len(self.test_set):,}"
                )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_set, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_set, shuffle=False)

    def predict_dataloader(self) -> DataLoader:
        return self._loader(self.test_set, shuffle=False)

    def _build_cache(self) -> None:
        started = time.perf_counter()
        cache_dir = self.cache_dir
        logger.info("Building %s intrinsic cache -> %s", self.task, cache_dir)
        if cache_dir.exists():
            shutil.rmtree(cache_dir)

        data_load_started = time.perf_counter()
        data = self._data_loader(
            self.task,
            version=self.version,
            data_root=self.data_root,
            download=self.download,
            train_source=self.train_source,
            test_sources=self.test_sources,
        )
        data_load_seconds = time.perf_counter() - data_load_started

        prepare_started = time.perf_counter()
        if self.intrinsic_val_split == "root_service_disjoint":
            train_labels, val_labels = intrinsic_root_service_train_val_split(
                data["train_labels"],
                data["traces"],
                self.val_ratio,
                self.min_root_service_val_services,
            )
        elif self.intrinsic_val_split == "trace_stratified":
            train_labels, val_labels = intrinsic_train_val_split(
                data["train_labels"],
                self.val_ratio,
            )
        else:
            raise ValueError(
                f"Unknown intrinsic validation split: {self.intrinsic_val_split}"
            )
        test_labels = data["test_labels"]
        train_labels = _stratified_fraction(train_labels, self.data_fraction)
        val_labels = _stratified_fraction(val_labels, self.data_fraction)
        test_labels = _stratified_fraction(test_labels, self.test_data_fraction)

        relevant_ids = (
            set(train_labels["trace_id"])
            | set(val_labels["trace_id"])
            | set(test_labels["trace_id"])
        )
        traces = data["traces"]
        available_ids = set(traces["trace_id"].unique())
        if relevant_ids == available_ids:
            relevant_traces = traces
        else:
            relevant_traces = traces.loc[
                traces["trace_id"].isin(relevant_ids)
            ].reset_index(drop=True)
        del data, traces
        if relevant_traces["trace_id"].nunique() != len(relevant_ids):
            missing = relevant_ids - available_ids
            raise RuntimeError(
                f"Released traces are missing {len(missing)} labelled trace ids"
            )
        prepare_seconds = time.perf_counter() - prepare_started

        feature_build_started = time.perf_counter()
        cache_dir.mkdir(parents=True, exist_ok=True)
        trace_dataset = build_trace_dataset(self.trace_encoder_cfg)
        trace_dataset.fit(relevant_traces, set(train_labels["trace_id"]))
        trace_dataset.save_state(cache_dir)
        trace_dataset.persist(trace_dataset.build(relevant_traces), cache_dir)
        trace_dataset.write_manifest(cache_dir)
        train_labels.to_parquet(cache_dir / "train_labels.parquet", index=False)
        val_labels.to_parquet(cache_dir / "val_labels.parquet", index=False)
        test_labels.to_parquet(cache_dir / "test_labels.parquet", index=False)
        (cache_dir / "_COMPLETE").touch()
        feature_build_seconds = time.perf_counter() - feature_build_started

        logger.info("Intrinsic cache complete: %s traces", f"{len(relevant_ids):,}")
        self._log_cache_timing(
            "build",
            started,
            data_load_s=data_load_seconds,
            prepare_s=prepare_seconds,
            feature_build_s=feature_build_seconds,
        )

    def _loader(self, dataset: IntrinsicDataset | None, *, shuffle: bool) -> DataLoader:
        if dataset is None or self.trace_dataset is None:
            raise RuntimeError("setup() must run before requesting a dataloader")
        collator = IntrinsicCollator(
            self.trace_dataset,
            encoder_dense_struct(self.trace_encoder_cfg),
        )
        sampler = None
        if shuffle and self.trace_encoder_cfg.batching_strategy == "chunk_balanced":
            sampler = self._chunk_balanced_sampler(dataset)
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle and sampler is None,
            sampler=sampler,
            num_workers=self.dataloader_num_workers,
            persistent_workers=self.dataloader_num_workers > 0,
            collate_fn=collator,
        )

    def _chunk_balanced_sampler(
        self,
        dataset: IntrinsicDataset,
    ) -> DistributedLoadBalancedSampler:
        if not isinstance(self.trace_dataset, LanguageTraceDataset):
            raise TypeError("chunk_balanced batching requires LanguageTraceDataset")

        trace_ids = dataset.labels_df["trace_id"].astype(str).tolist()
        chunk_counts = self.trace_dataset.chunk_counts(trace_ids)
        trainer = self.trainer
        num_replicas = trainer.world_size if trainer is not None else 1
        rank = trainer.global_rank if trainer is not None else 0
        if rank == 0:
            logger.info(
                "Chunk-balanced train sampler: samples=%s chunks[min/mean/max]=%d/%.1f/%d "
                "replicas=%d batch_size=%d",
                f"{len(chunk_counts):,}",
                min(chunk_counts),
                float(np.mean(chunk_counts)),
                max(chunk_counts),
                num_replicas,
                self.batch_size,
            )
        return DistributedLoadBalancedSampler(
            dataset,
            chunk_counts,
            self.batch_size,
            num_replicas=num_replicas,
            rank=rank,
            shuffle=True,
            seed=self.seed,
        )

    def _cache_ready(self) -> bool:
        return (self.cache_dir / "_COMPLETE").exists()


    def _log_cache_timing(
        self,
        mode: str,
        started: float,
        **stages: float | int,
    ) -> None:
        details = " ".join(f"{name}={value:.3f}" for name, value in stages.items())
        logger.info(
            "INTRINSIC_CACHE_TIMING task=%s mode=%s total_s=%.3f%s",
            self.task,
            mode,
            time.perf_counter() - started,
            f" {details}" if details else "",
        )


    def _cache_scope(self) -> Path:
        """Local cache scope shared by intrinsic data and frozen embeddings."""
        return CACHE_ROOT / self.task / f"v{self.version}" / data_root_key(self.data_root)

    def _embedding_cache_root(self, precision: str) -> Path:
        """Frozen embedding cache isolated by task, data version, and precision."""
        return self._cache_scope() / "embeddings" / precision


def _stratified_fraction(labels: pd.DataFrame, fraction: float) -> pd.DataFrame:
    if fraction >= 1.0:
        return labels.reset_index(drop=True)
    parts = []
    group_columns: str | list[str] = "label"
    if "source" in labels.columns:
        group_columns = ["source", "label"]
    for _, group in labels.groupby(group_columns, sort=False):
        count = max(1, int(len(group) * fraction))
        parts.append(group.iloc[:count])
    return pd.concat(parts).sort_index().reset_index(drop=True)


def _balanced_class_weights(
    labels: pd.DataFrame,
    classes: tuple[str, ...],
) -> list[float]:
    counts = (
        labels["label"]
        .value_counts()
        .reindex(classes, fill_value=0)
        .to_numpy(dtype=float)
    )
    if (counts == 0).any():
        raise ValueError("Every class must be present in the training split")
    return (len(labels) / (len(classes) * counts)).tolist()
