import os
from dataclasses import dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Union

import yaml

from iditarod.config import (
    EP_VERSION,
    FD_SUBTASKS,
    FD_VERSION,
    LB_VERSION,
    TR_VERSION,
)

_TASK_VERSIONS = {
    "tr": TR_VERSION,
    "fd": FD_VERSION,
    "ep": EP_VERSION,
    "lb": LB_VERSION,
}
_INTRINSIC_SOURCES = {"datadog", "uber"}

RESULTS_DIR = "results"


# =============================================================================
# Config dataclasses
# =============================================================================


@dataclass
class TrainerConfig:
    # Training
    max_epochs: int = field(default=10, metadata={"help": "Maximum training epochs"})
    projection_only_after_epochs: int | None = field(default=None, metadata={"help": "TR: fine-tune for this many epochs, then freeze towers and restart projection optimization"})
    projection_only_max_pairs_per_query: int | None = field(default=None, metadata={"help": "TR stage-2 pair cap (None = 200)"})
    projection_only_max_chunks_per_trace: int | None = field(default=None, metadata={"help": "TR stage-2 deterministic trace chunk cap across all splits (None = all chunks)"})
    enable_validation: bool = field(default=True, metadata={"help": "Run validation during training"})
    run_initial_validation: bool = field(default=True, metadata={"help": "Validate before the first training epoch"})
    lr: float = field(default=1e-5, metadata={"help": "Learning rate"})
    batch_size: int = field(default=32, metadata={"help": "Training batch size"})
    precision: str = field(default="32-true", metadata={"help": "Training precision (32-true, 16-mixed, bf16-mixed)"})
    accumulate_grad_batches: int = field(default=1, metadata={"help": "Gradient accumulation steps"})
    gradient_clip_val: float | None = field(default=None, metadata={"help": "Max gradient norm for clipping"})
    # Optimizer
    optimizer: Literal["adam", "adamw"] = field(default="adamw", metadata={"help": "Optimizer algorithm"})
    weight_decay: float = field(default=0.01, metadata={"help": "Weight decay (AdamW only)"})
    beta1: float = field(default=0.9, metadata={"help": "Adam beta1"})
    beta2: float = field(default=0.999, metadata={"help": "Adam beta2"})
    # Scheduler
    scheduler: Literal[
        "none", "cosine", "linear", "linear_warmup_cosine", "linear_warmup_linear", "reduce_on_plateau",
    ] = field(default="none", metadata={"help": "LR scheduler type"})
    warmup_steps: int = field(default=0, metadata={"help": "Linear warmup steps (linear_warmup_* schedulers)"})
    min_lr: float = field(default=0.0, metadata={"help": "Minimum LR for cosine/linear decay"})
    factor: float = field(default=0.1, metadata={"help": "LR reduction factor (reduce_on_plateau)"})
    plateau_patience: int = field(default=10, metadata={"help": "Epochs before reducing LR (reduce_on_plateau)"})
    # GPU (Lightning — int for count, list for specific device ids)
    devices: int | list[int] = field(default=1, metadata={"help": "GPU count (int) or specific device IDs (list)"})
    strategy: str = field(default="ddp", metadata={"help": "Multi-GPU strategy: ddp, fsdp, auto"})
    sync_batchnorm: bool = field(default=False, metadata={"help": "Convert BatchNorm layers to SyncBatchNorm under DDP"})
    dist_timeout_s: int = field(default=7200, metadata={"help": "Native DDP/FSDP collective timeout in seconds"})
    # Checkpoint
    save_top_k: int = field(default=1, metadata={"help": "Number of best checkpoints to keep"})
    monitor: str = field(default="val/all/ndcg_10", metadata={"help": "Metric to monitor for checkpointing and early stopping"})
    monitor_mode: str = field(default="max", metadata={"help": "Monitor direction: max or min"})
    checkpoint_every_n_steps: int | None = field(default=None, metadata={"help": "Checkpoint frequency in training steps (None = end of epoch)"})
    log_every_n_steps: int = field(default=50, metadata={"help": "Lightning logging frequency in steps (lower for small datasets so step-level logs aren't starved)"})
    # Early stopping (patience >> max_epochs effectively disables it)
    patience: int = field(default=999, metadata={"help": "Early stopping patience — epochs without improvement"})
    min_delta: float = field(default=0.0, metadata={"help": "Minimum improvement for early stopping"})


@dataclass
class DataConfig:
    data_root: str | None = field(default=None, metadata={"help": "Local public dataset tree (None = cwd-relative data directory)"})
    download: bool = field(default=True, metadata={"help": "Allow anonymous public reads (FD reads directly, other tasks download, False = local files only)"})
    version: str | None = field(default=None, metadata={"help": "Dataset version (None = latest)"})
    train_source: Literal["datadog", "uber"] | None = field(default=None, metadata={"help": "Intrinsic-task training source"})
    test_sources: list[Literal["datadog", "uber"]] = field(default_factory=list, metadata={"help": "Intrinsic-task evaluation sources"})
    val_ratio: float = field(default=0.15, metadata={"help": "Fraction of training data used for validation"})
    intrinsic_val_split: Literal["trace_stratified", "root_service_disjoint"] = field(
        default="trace_stratified",
        metadata={"help": "Intrinsic train/val split: label-stratified traces or disjoint root services"},
    )
    min_root_service_val_services: int = field(
        default=1,
        metadata={"help": "Minimum validation root services for a root-service-disjoint intrinsic split"},
    )
    data_fraction: float = field(default=1.0, metadata={"help": "Fraction of train/val data to use (0.0-1.0)"})
    test_data_fraction: float = field(default=1.0, metadata={"help": "Fraction of test data to use (0.0-1.0), typically only reduced in debug mode"})
    dataloader_num_workers: int = field(default=0, metadata={"help": "DataLoader worker processes"})
    force_rebuild_cache: bool = field(default=False, metadata={"help": "Force rebuild the tokenized Arrow cache (ignore existing)"})
    # TR
    slate_length: int | None = field(default=200, metadata={"help": "Max traces per query in listwise dataset (None = no limit)"})
    max_pairs_per_query: int | None = field(default=None, metadata={"help": "Max pairwise triplets per query in pairwise dataset (None = all pairs)"})
    # FD — time-series-cell windowing
    n_pre: int | None = field(default=None, metadata={"help": "FD: cap the pre-deploy window to its last N time-series buckets (None = full W_pre)"})
    channels: str = field(default="all", metadata={"help": "FD time series: channel subset fed to the encoder — all | hits_errors | error_rate"})
    scalars: list[str] = field(default_factory=list, metadata={"help": "FD time series: scalar engineered features concatenated at the head — version_error_delta | pre_error_rate"})
    # FD — trace-modality sampling
    traces_per_cell: int | None = field(default=None, metadata={"help": "FD traces: cap traces sampled per version-contrast cell (None = all; only set if cost requires it)"})
    build_workers: int = field(default=0, metadata={"help": "Parallel processes for the cache build"})
    # FD — train/val split strategy (test split is fixed on disk; this only affects the train->val cut)
    val_split: str = field(default="temporal", metadata={"help": "FD train/val split: temporal (CANONICAL default: last val_temporal_weeks of the train window, matches the test-set drift) | service_disjoint (the released split)"})
    val_temporal_weeks: float = field(default=2.0, metadata={"help": "FD temporal val: number of trailing weeks of the train window used as val (val_split=temporal only)"})
    val_downsample_neg_rate: float | None = field(default=0.15, metadata={"help": "FD temporal val: downsample val negatives to this faulty fraction (canonical 0.15; None = keep all; val_split=temporal only)"})

    def __post_init__(self) -> None:
        # version default is resolved task-aware in Config.__post_init__ (DataConfig
        # does not know the task); left as None here.
        if self.train_source is None and self.test_sources:
            raise ValueError("test_sources requires train_source")
        if self.train_source is not None and self.train_source not in _INTRINSIC_SOURCES:
            raise ValueError(f"Unknown train_source: {self.train_source}")
        if self.train_source is not None and not self.test_sources:
            self.test_sources = [self.train_source]
        unknown_test_sources = set(self.test_sources) - _INTRINSIC_SOURCES
        if unknown_test_sources:
            raise ValueError(f"Unknown test_sources: {sorted(unknown_test_sources)}")
        if len(set(self.test_sources)) != len(self.test_sources):
            raise ValueError("test_sources must not contain duplicates")
        if self.intrinsic_val_split not in ("trace_stratified", "root_service_disjoint"):
            raise ValueError(f"Unknown intrinsic_val_split: {self.intrinsic_val_split}")
        if self.min_root_service_val_services < 1:
            raise ValueError(
                "min_root_service_val_services must be at least 1, got "
                f"{self.min_root_service_val_services}"
            )
        if not (0.0 < self.data_fraction <= 1.0):
            raise ValueError(f"data_fraction must be in (0.0, 1.0], got {self.data_fraction}")
        if not (0.0 < self.test_data_fraction <= 1.0):
            raise ValueError(f"test_data_fraction must be in (0.0, 1.0], got {self.test_data_fraction}")


@dataclass
class TraceEncoderConfig:
    encoder_type: Literal["language", "vector", "graph", "set"] = field(
        default="language", metadata={"help": "Encoding strategy (dispatch key for transform + encoder)"},
    )
    model_name: str = field(default="sentence-transformers/all-MiniLM-L6-v2", metadata={"help": "Pretrained model name or path"})
    freeze: bool = field(default=False, metadata={"help": "Freeze trace encoder weights"})
    use_lora: bool = field(default=False, metadata={"help": "Train the language encoder with default LoRA adapters"})
    max_length: int | None = field(default=None, metadata={"help": "Max token length (None = auto from model)"})
    chunking: bool = field(default=False, metadata={"help": "Enable sliding-window chunking for long texts"})
    chunk_size: int | None = field(default=None, metadata={"help": "Chunk size in tokens (None = max_length)"})
    overlap: int = field(default=0, metadata={"help": "Token overlap between chunks"})
    tokenizer_batch_size: int = field(
        default=64,
        metadata={"help": "Maximum trace texts tokenized per CPU call while building the cache"},
    )
    token_pool: Literal["cls", "mean", "first", "last"] = field(
        default="mean", metadata={"help": "Token-to-embedding pooling"},
    )
    doc_pool: Literal["weighted_mean", "mean", "first", "last"] = field(
        default="weighted_mean", metadata={"help": "Chunk-to-document pooling (when chunking=True)"},
    )
    batching_strategy: Literal["default", "chunk_balanced"] = field(
        default="default",
        metadata={
            "help": "Batch assignment strategy; chunk_balanced equalizes language chunks across DDP ranks"
        },
    )
    max_forward_batch: int = field(default=64, metadata={"help": "Max sequences per encoder forward call (caps peak VRAM)"})
    max_train_chunks_per_trace: int | None = field(
        default=None,
        metadata={"help": "Random train-only chunk cap per trace (None = use every chunk)"},
    )
    gradient_checkpointing: bool = field(
        default=False,
        metadata={"help": "Recompute transformer activations during backward to reduce training VRAM"},
    )
    attn_implementation: str | None = field(default=None, metadata={"help": "Attention backend (None=auto, 'flash_attention_2', 'sdpa', 'eager')"})
    stv_normalize: Literal["zscore", "log1p"] = field(
        default="zscore", metadata={"help": "STV normalization: zscore (per-dim, paper default) or log1p"},
    )
    sparse_storage: bool = field(
        default=False,
        metadata={"help": "Store STV/SCPV vectors sparsely (densified on read) for very wide vocabs (FD ~199k dims)"},
    )
    feature_set: str = field(
        default="soedge18",
        metadata={"help": "Handcrafted featuriser column set (model_name='handcrafted' only)"},
    )
    noise_dim: int = field(
        default=25,
        metadata={"help": "Width of the random per-trace vector (model_name='noise' only), the null encoder"},
    )
    zero_dim: int = field(
        default=25,
        metadata={"help": "Width of the zero per-trace vector (model_name='zero' only), the zero encoder control"},
    )
    use_embedding_cache: bool = field(default=True, metadata={"help": "Cache frozen encoder embeddings to disk (no effect when freeze=False)"})
    force_rebuild_embedding_cache: bool = field(default=False, metadata={"help": "Delete existing embedding cache on init and rebuild from scratch"})
    embedding_cache_residency: Literal["mmap", "memory"] = field(
        default="mmap",
        metadata={
            "help": (
                "Frozen embedding-cache read mode: mmap reads vectorized Arrow batches on demand; "
                "memory keeps the complete embedding matrix in CPU RAM"
            )
        },
    )

    # ------------------------------------------------------------------
    # Graph encoder fields
    # ------------------------------------------------------------------
    gnn_hidden_dim: int = field(default=128, metadata={"help": "Graph encoder hidden dimension"})
    gnn_output_dim: int = field(default=256, metadata={"help": "Trace embedding dimension before the task projection head"})
    gnn_num_layers: int = field(default=4, metadata={"help": "Number of graph encoder layers"})
    gnn_dropout: float = field(default=0.1, metadata={"help": "Graph encoder dropout probability"})
    gnn_extra_args: Dict[str, Any] = field(default_factory=dict, metadata={"help": "Model-specific graph encoder kwargs"})
    lap_eig_k: int = field(default=0, metadata={"help": "Builder-side: precompute top-K Laplacian eigenvectors per graph as positional encoding (0 disables; used by Graph Transformer)"})
    compute_topo_depth: bool = field(default=False, metadata={"help": "Builder-side: precompute per-node forward/reverse topological depth per graph (0/False disables; required by DAGNN)"})
    compute_pace_struct: bool = field(default=False, metadata={"help": "Builder-side: precompute PACE structure per graph — virtual super-sink node, canonical node index, and ancestor reachability mask (required by PACE)"})
    compute_dag_struct: bool = field(default=False, metadata={"help": "Builder-side: precompute DAGformer structure per graph — bidirectional reachability edge set (DAGRA) + per-node longest-path depth (DAGPE) (required by DAGformer)"})
    make_undirected: bool = field(default=False, metadata={"help": "Add reverse edges to make the span tree undirected"})
    use_vn: bool = field(default=True, metadata={"help": "Add a virtual node connected to all spans for global mixing"})
    pooling: Literal["sum", "mean", "attention", "vn", "jk_sum", "gated"] = field(
        default="vn", metadata={"help": "Graph readout: sum/mean/attention pool over real nodes, vn (virtual node state), jk_sum (Jumping Knowledge — per-layer sum-pool concatenated, GIN paper readout), or gated (GGNN-style sigmoid gate * transform, Li et al. 2016). 'vn' requires use_vn=True"},
    )

    # ------------------------------------------------------------------
    # Set encoder fields
    # ------------------------------------------------------------------
    hidden_dim: int = field(default=128, metadata={"help": "Set encoder hidden dimension"})
    output_dim: int = field(default=128, metadata={"help": "Set encoder trace embedding dimension"})
    dropout: float = field(default=0.1, metadata={"help": "Set encoder dropout probability"})
    phi_num_layers: int = field(default=4, metadata={"help": "DeepSet span MLP depth"})
    rho_num_layers: int = field(default=4, metadata={"help": "DeepSet trace MLP depth"})
    aggregation: Literal["sum", "mean", "max"] = field(
        default="sum", metadata={"help": "DeepSet permutation-invariant aggregation"},
    )
    num_isab_layers: int = field(default=4, metadata={"help": "SetTransformer ISAB block count"})
    num_heads: int = field(default=8, metadata={"help": "SetTransformer attention head count"})
    num_inducing_points: int = field(default=32, metadata={"help": "SetTransformer inducing point count"})
    layer_norm: bool = field(default=True, metadata={"help": "Use SetTransformer layer normalization"})

    # ------------------------------------------------------------------
    # Shared graph/set span feature fields
    # ------------------------------------------------------------------
    embed_features: List[str] = field(
        default_factory=lambda: ["service", "operation_name", "resource_name"],
        metadata={"help": "Span columns encoded as learned embeddings (large-vocab categoricals)"},
    )
    embed_dim: int = field(default=32, metadata={"help": "Embedding dimension shared by all embed_features"})
    onehot_features: List[str] = field(
        default_factory=lambda: ["status", "span_kind", "type", "language"],
        metadata={"help": "Span columns encoded as one-hot vectors (small-vocab categoricals)"},
    )
    numerical_features: List[str] = field(
        default_factory=lambda: ["duration", "start_time"],
        metadata={"help": "Span columns encoded as scalar numerical features"},
    )
    numerical_normalization: Union[str, List[str]] = field(
        default_factory=lambda: ["log1p", "graph_minmax"],
        metadata={
            "help": (
                "Normalization per numerical feature. Single str → applied to all. "
                "List → one entry per feature (must match numerical_features length). "
                "Options: none | log1p | zscore | minmax | graph_zscore | graph_minmax"
            )
        },
    )

    def __post_init__(self) -> None:
        if self.overlap < 0:
            raise ValueError(f"overlap must be >= 0, got {self.overlap}")
        if self.tokenizer_batch_size < 1:
            raise ValueError(
                f"tokenizer_batch_size must be >= 1, got {self.tokenizer_batch_size}"
            )
        if self.chunking and self.chunk_size is not None and self.overlap >= self.chunk_size:
            raise ValueError(f"overlap ({self.overlap}) must be < chunk_size ({self.chunk_size})")
        if self.max_train_chunks_per_trace is not None and self.max_train_chunks_per_trace < 1:
            raise ValueError(
                "max_train_chunks_per_trace must be >= 1 or None, got "
                f"{self.max_train_chunks_per_trace}"
            )
        if self.max_train_chunks_per_trace is not None:
            if self.encoder_type != "language" or not self.chunking:
                raise ValueError(
                    "max_train_chunks_per_trace requires a chunked language encoder"
                )
        if self.use_lora:
            if self.encoder_type != "language":
                raise ValueError("use_lora=True requires encoder_type='language'")
            if self.freeze:
                raise ValueError("use_lora=True requires freeze=False")
            if self.use_embedding_cache:
                raise ValueError("use_lora=True requires use_embedding_cache=False")
        if self.batching_strategy == "chunk_balanced":
            if self.encoder_type != "language":
                raise ValueError("batching_strategy='chunk_balanced' requires encoder_type='language'")
            if not self.chunking:
                raise ValueError("batching_strategy='chunk_balanced' requires chunking=True")
        if self.encoder_type == "graph":
            if self.pooling == "vn" and not self.use_vn:
                raise ValueError("pooling='vn' requires use_vn=True")
            if self.model_name == "dagnn":
                # DAGNN's forward param-free-sum identity needs directed in-degree <= 1, and its
                # order-respecting sweep needs the precomputed topological depths. Neither is
                # visible to the encoder (the factory passes neither make_undirected nor
                # compute_topo_depth), so enforce both here.
                if self.make_undirected:
                    raise ValueError(
                        "model_name='dagnn' requires make_undirected=False "
                        "(DAGNN needs directed parent->child edges)"
                    )
                if not self.compute_topo_depth:
                    raise ValueError(
                        "model_name='dagnn' requires compute_topo_depth=True "
                        "(builder-side per-node topological depth)"
                    )
            if self.model_name == "pace":
                # PACE needs directed edges + its build-time struct; compute_topo_depth is DAGNN-only (exclusive).
                if self.make_undirected:
                    raise ValueError(
                        "model_name='pace' requires make_undirected=False "
                        "(PACE needs directed parent->child edges)"
                    )
                if not self.compute_pace_struct:
                    raise ValueError(
                        "model_name='pace' requires compute_pace_struct=True "
                        "(builder-side virtual super-sink + canonical index + reachability)"
                    )
                if self.compute_topo_depth:
                    raise ValueError(
                        "model_name='pace' is incompatible with compute_topo_depth=True "
                        "(DAGNN-specific; PACE uses compute_pace_struct instead)"
                    )
            if self.model_name == "dagformer":
                # DAGformer reads the directed DAG; needs compute_dag_struct; exclusive with topo/pace.
                if self.make_undirected:
                    raise ValueError(
                        "model_name='dagformer' requires make_undirected=False "
                        "(DAGformer needs directed parent->child edges)"
                    )
                if not self.compute_dag_struct:
                    raise ValueError(
                        "model_name='dagformer' requires compute_dag_struct=True "
                        "(builder-side bidirectional reachability + per-node depth)"
                    )
                if self.compute_topo_depth or self.compute_pace_struct:
                    raise ValueError(
                        "model_name='dagformer' is incompatible with compute_topo_depth / "
                        "compute_pace_struct (those belong to DAGNN / PACE)"
                    )
                if self.lap_eig_k > 0:
                    raise ValueError(
                        "model_name='dagformer' ignores lap_eig_k (no LapEig in its pipeline); set lap_eig_k=0"
                    )
        if self.encoder_type == "set":
            if self.model_name not in {"deepset", "set_transformer"}:
                raise ValueError(
                    "encoder_type='set' requires model_name='deepset' or 'set_transformer', "
                    f"got {self.model_name!r}"
                )
            if self.hidden_dim < 1 or self.output_dim < 1:
                raise ValueError("set hidden_dim and output_dim must both be positive")
            if not 0.0 <= self.dropout < 1.0:
                raise ValueError("set dropout must be in [0, 1)")
            if self.model_name == "deepset":
                if self.phi_num_layers < 1 or self.rho_num_layers < 1:
                    raise ValueError(
                        "DeepSet phi_num_layers and rho_num_layers must both be positive"
                    )
            if self.model_name == "set_transformer":
                if self.num_isab_layers < 1:
                    raise ValueError("SetTransformer num_isab_layers must be positive")
                if self.num_heads < 1 or self.hidden_dim % self.num_heads != 0:
                    raise ValueError(
                        "SetTransformer hidden_dim must be a positive multiple of num_heads"
                    )
                if self.num_inducing_points < 1:
                    raise ValueError("SetTransformer num_inducing_points must be positive")
            enabled_struct = [
                name
                for name, enabled in (
                    ("make_undirected", self.make_undirected),
                    ("lap_eig_k", self.lap_eig_k > 0),
                    ("compute_topo_depth", self.compute_topo_depth),
                    ("compute_pace_struct", self.compute_pace_struct),
                    ("compute_dag_struct", self.compute_dag_struct),
                )
                if enabled
            ]
            if enabled_struct:
                raise ValueError(
                    "encoder_type='set' does not accept graph structure options: "
                    + ", ".join(enabled_struct)
                )
        if self.encoder_type in {"graph", "set"}:
            num_norms = (
                self.numerical_normalization
                if isinstance(self.numerical_normalization, list)
                else [self.numerical_normalization] * len(self.numerical_features)
            )
            if len(num_norms) != len(self.numerical_features):
                raise ValueError(
                    f"numerical_normalization has {len(num_norms)} entries "
                    f"but numerical_features has {len(self.numerical_features)} — lengths must match"
                )


@dataclass
class ModelConfig:
    architecture: Literal[
        "random", "bm25", "dual_encoder",
        "majority", "prior_random", "version_error_delta", "pre_error_rate", "lightgbm", "logreg", "time_series_mlp", "traces", "trace_time_series",
        "stratified_random", "max_duration", "num_spans", "num_errors", "trace_classifier",
    ] = field(
        default="dual_encoder", metadata={"help": "Model architecture or baseline"},
    )
    shared_weights: bool = field(default=False, metadata={"help": "Share weights between query and trace encoder"})
    query_model_name: str | None = field(default=None, metadata={"help": "Query encoder model (None = same as trace_encoder)"})
    query_freeze: bool = field(default=False, metadata={"help": "Freeze query encoder weights"})
    similarity: Literal["cosine", "dot", "l2"] = field(
        default="cosine", metadata={"help": "Similarity measure: cosine (normalize+dot), dot, l2 (-distance)"},
    )
    loss: Literal[
        "mse", "margin_ranking", "bce", "weighted_bce",
        "cross_entropy", "weighted_cross_entropy",
    ] = field(default="mse", metadata={"help": "Training loss function"})
    margin: float = field(default=1.0, metadata={"help": "Margin for margin_ranking loss"})
    args: Dict[str, Any] = field(default_factory=dict, metadata={"help": "Extra model kwargs (projection head, etc.)"})


@dataclass
class Config:
    task: str = field(default="tr", metadata={"help": "Task (tr, fd, ep, or lb)"})
    B: int = field(default=1, metadata={"help": "TR: budget multiplier (task axis)"})
    subtask: str = field(default="FD-5m", metadata={"help": f"FD: subtask / post-deploy window (task axis); one of {sorted(FD_SUBTASKS)}"})
    seed: int = field(default=42, metadata={"help": "Random seed"})
    debug: bool = field(default=False, metadata={"help": "Debug mode — fast iteration with reduced data"})
    output_dir: str | None = field(default=None, metadata={"help": "Exact local run directory (default: results/task/experiment/run)"})
    experiment_name: str = field(default="default", metadata={"help": "Local experiment group name"})
    run_name_prefix: str = field(default="", metadata={"help": "Prefix for auto-generated run name"})
    run_name_suffix: str = field(default="", metadata={"help": "Suffix for auto-generated run name (inserted before datetime)"})
    run_name: str | None = field(default=None, metadata={"help": "Override auto-generated run name"})
    trace_encoder: TraceEncoderConfig = field(default_factory=TraceEncoderConfig, metadata={"help": "Trace encoder configuration"})
    model: ModelConfig = field(default_factory=ModelConfig, metadata={"help": "Model configuration"})
    trainer: TrainerConfig = field(default_factory=TrainerConfig, metadata={"help": "Trainer configuration"})
    data: DataConfig = field(default_factory=DataConfig, metadata={"help": "Data configuration"})

    # Baselines that run without a Lightning trainer (a direct predict function).
    _NAIVE_ARCHITECTURES = (
        "random", "bm25", "majority", "prior_random", "stratified_random", "max_duration", "num_spans", "num_errors",
        "version_error_delta", "lightgbm", "logreg",
    )

    @property
    def is_naive(self) -> bool:
        return self.model.architecture in self._NAIVE_ARCHITECTURES

    @property
    def run_name_was_explicit(self) -> bool:
        return getattr(self, "_run_name_was_explicit", False)

    def __post_init__(self) -> None:
        """Validate sub-configs and compute derived fields. Idempotent — safe to call after mutations."""
        self.trace_encoder.__post_init__()
        self.data.__post_init__()
        if self.task not in _TASK_VERSIONS:
            raise ValueError(f"Unknown task {self.task!r}; expected one of {sorted(_TASK_VERSIONS)}")
        if self.task == "fd" and self.subtask not in FD_SUBTASKS:
            raise ValueError(f"Unknown FD subtask {self.subtask!r}; expected one of {sorted(FD_SUBTASKS)}")
        if self.data.version is None:
            self.data.version = _TASK_VERSIONS[self.task]
        projection_stage = self.trainer.projection_only_after_epochs
        if projection_stage is not None:
            if self.task != "tr" or self.model.architecture != "dual_encoder":
                raise ValueError("projection_only_after_epochs requires a TR dual encoder")
            if self.trace_encoder.encoder_type != "language" or self.trace_encoder.freeze:
                raise ValueError("projection_only_after_epochs requires an unfrozen language trace encoder")
            if not 0 < projection_stage < self.trainer.max_epochs:
                raise ValueError("projection_only_after_epochs must be between 1 and max_epochs - 1")
            if not self.trainer.enable_validation:
                raise ValueError("Two-stage TR requires enable_validation=True for best-projection selection")
            if not (self.model.args.get("hidden_dims") or self.model.args.get("hidden_reduction_factors")):
                raise ValueError("Two-stage TR requires trainable projection heads")
            if self.trainer.scheduler == "reduce_on_plateau":
                raise ValueError("Two-stage TR cannot monitor a plateau during stage 1 without validation")
        for name in ("projection_only_max_pairs_per_query", "projection_only_max_chunks_per_trace"):
            cap = getattr(self.trainer, name)
            if cap is not None:
                if projection_stage is None or cap < 1:
                    raise ValueError(f"{name} requires two-stage TR and a positive cap")
        if self.trainer.projection_only_max_chunks_per_trace is not None and not self.trace_encoder.chunking:
            raise ValueError("projection_only_max_chunks_per_trace requires chunked language input")
        if self.model.shared_weights:
            if self.trace_encoder.encoder_type != "language":
                raise ValueError("shared_weights=True requires trace_encoder.encoder_type='language'")
            if self.model.query_model_name is not None and self.model.query_model_name != self.trace_encoder.model_name:
                raise ValueError(
                    f"shared_weights=True but query_model_name={self.model.query_model_name!r} "
                    f"differs from trace_encoder.model_name={self.trace_encoder.model_name!r}"
                )
            if self.trace_encoder.freeze != self.model.query_freeze:
                raise ValueError(
                    f"shared_weights=True but freeze mismatch: "
                    f"trace_encoder.freeze={self.trace_encoder.freeze}, query_freeze={self.model.query_freeze}"
                )
        if not hasattr(self, "_run_name_was_explicit"):
            self._run_name_was_explicit = self.run_name is not None
        if self.run_name is None:
            # Only a re-executed DDP child inherits the parent's generated name.
            # A new Config in the same process must not reuse the previous run.
            inherited = os.environ.get("IDITAROD_RUN_PID") != str(os.getpid())
            env_run_name = os.environ.get("IDITAROD_RUN_NAME") if inherited else None
            self.run_name = env_run_name if env_run_name else self.auto_run_name()

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        """Reconstruct a Config from a plain dict (YAML).

        Filters unknown metadata keys so saved configs
        can be loaded without errors.
        """
        trace_encoder_keys = {f.name for f in fields(TraceEncoderConfig)}
        model_keys = {f.name for f in fields(ModelConfig)}
        trainer_keys = {f.name for f in fields(TrainerConfig)}
        data_keys = {f.name for f in fields(DataConfig)}
        config_keys = {f.name for f in fields(cls)}

        trace_encoder = TraceEncoderConfig(**{k: v for k, v in d.get("trace_encoder", {}).items() if k in trace_encoder_keys})
        model = ModelConfig(**{k: v for k, v in d.get("model", {}).items() if k in model_keys})
        trainer = TrainerConfig(**{k: v for k, v in d.get("trainer", {}).items() if k in trainer_keys})
        data = DataConfig(**{k: v for k, v in d.get("data", {}).items() if k in data_keys})
        nested = {"trace_encoder", "model", "trainer", "data"}
        rest = {k: v for k, v in d.items() if k not in nested and k in config_keys}
        return cls(**rest, trace_encoder=trace_encoder, model=model, trainer=trainer, data=data)

    def auto_run_name(self) -> str:
        auto = self._auto_run_name()
        return f"{self.run_name_prefix}_{auto}" if self.run_name_prefix else auto

    def _auto_run_name(self) -> str:
        if self.task == "fd":
            return self._auto_run_name_fd()
        parts = []
        if self.task == "tr":
            parts.append(f"B{self.B}")
        parts.append(self.model.architecture)
        if not self.is_naive:
            model_name = self.trace_encoder.model_name
            short_model = model_name.rsplit("/", 1)[-1]
            parts.append(f"trace_{short_model}")
            if self.trace_encoder.encoder_type == "language":
                parts.append("chunked" if self.trace_encoder.chunking else "truncated")
            elif self.trace_encoder.encoder_type == "graph":
                if self.trace_encoder.use_vn:
                    parts.append("vn")
                parts.append(f"pool-{self.trace_encoder.pooling}")
            if self.trainer.max_epochs > 0:
                parts.append(f"lr{self.trainer.lr}")
                if self.trainer.scheduler != "none":
                    parts.append(self.trainer.scheduler)
                parts.append(f"ep{self.trainer.max_epochs}")
            else:
                parts.append("zeroshot")
        if self.task in {"ep", "lb"} and self.data.train_source is not None:
            parts.append(f"train-{self.data.train_source}")
        if self.run_name_suffix:
            parts.append(self.run_name_suffix)
        parts.append(datetime.now().strftime("%Y%m%d_%Hh%M"))
        return "_".join(parts)

    def _auto_run_name_fd(self) -> str:
        """``{subtask}_{arch}_{block...}_{timestamp}``, one token per ``_``, ``-`` inside a token. Names
        every knob that changes the SHAPE of the computation, always its effective value so that a
        changed default cannot silently reuse a name. Fixed-shape widths stay in config.yaml."""
        arch = self.model.architecture
        parts = [self.subtask, arch]
        if arch in ("trace_time_series", "traces"):
            parts += self._fd_trace_parts()
        if self.run_name_suffix:
            parts.append(self.run_name_suffix)
        parts.append(datetime.now().strftime("%Y%m%d_%Hh%M"))
        return "_".join(parts)


    def _fd_trace_parts(self) -> list[str]:
        """Per-trace encoder, bag cap, then the two stages that turn bags into one vector."""
        args, te = self.model.args, self.trace_encoder
        enc = [te.encoder_type, te.model_name.rsplit("/", 1)[-1]]
        if te.model_name == "handcrafted":
            enc.append(te.feature_set)   # the column set IS the encoder here
        if te.model_name == "noise":
            enc.append(f"d{te.noise_dim}")   # the width IS the encoder here
        if te.model_name == "zero":
            enc.append(f"d{te.zero_dim}")   # the width IS the encoder here
        parts = ["-".join(enc)]
        if te.encoder_type != "vector":   # vector featurisers are parameter-free, nothing to freeze
            parts.append("frozen" if te.freeze else "ft")
        cap = self.data.traces_per_cell
        parts.append(f"cap{cap}" if cap else "capfull")
        if args.get("trace_proj_dim"):
            parts.append(f"proj{args['trace_proj_dim']}")
        parts.append("-".join(self._fd_pool_parts()))
        reference = args.get("set_pool_reference")
        if reference:   # its own token: it replaces the pool on the reference cell only
            parts.append(f"ref-{reference.replace('_', '-')}")
        parts.append("-".join(self._fd_cross_cell_parts()))
        return parts

    def _fd_pool_parts(self) -> list[str]:
        """Bag-to-vector operator, with the knobs that change what it retains."""
        args = self.model.args
        pool = args.get("set_pool", "deepset")
        parts = ["pool", pool.replace("_", "-")]
        if pool == "sort":
            # top_k None is resolved at build time from the largest train bag, hence "auto" not a number.
            top_k = args.get("set_pool_top_k")
            parts += [f"k{top_k}" if top_k else "kauto", args.get("set_pool_side", "upper")]
        return parts

    def _fd_cross_cell_parts(self) -> list[str]:
        """Cell-to-instance operator, with the knobs that move the statistic it computes."""
        args = self.model.args
        cross_cell = args.get("trace_cross_cell", "concat")
        parts = ["xc", cross_cell.replace("_", "-")]
        if cross_cell == "tail_exceedance":
            q = args.get("tail_exceedance_q")
            # Several levels join with "-": the run name also becomes a local directory, so a
            # list repr would put brackets and a space in both.
            qs = [q] if isinstance(q, (int, float)) else list(q)
            side = args.get("tail_exceedance_side")
            sides = [side] * len(qs) if isinstance(side, str) else list(side or [">"] * len(qs))
            # "lt"/"gt" rather than the symbols: this token also becomes a path.
            parts.append("q" + "-".join(
                f"{float(x):g}{'lt' if s == '<' else ''}" for x, s in zip(qs, sides)))
            # Only meaningful with several levels, so it stays out of the single-level name.
            if len(qs) > 1:
                parts.append(f"agg-{args.get('tail_exceedance_level_agg', 'concat')}")
            parts.append(f"tau{args.get('tail_exceedance_tau', 0.0)}")
        return parts


# =============================================================================
# Helpers
# =============================================================================

def local_results_dir(config: Config) -> Path:
    """Build the local results directory path for a given config."""
    return Path(config.output_dir).expanduser() if config.output_dir else Path(RESULTS_DIR) / _results_suffix(config)


def _results_suffix(config: Config) -> str:
    """Shared suffix: {task}[/B{B}]/{experiment_name}/{run_name}."""
    run_name = config.run_name or "default"
    parts = [config.task]
    if config.task == "tr":
        parts.append(f"B{config.B}")
    elif config.task == "fd":
        parts.append(config.subtask)
    parts.extend([config.experiment_name, run_name])
    return "/".join(parts)

def load_config(yaml_path: str) -> Config:
    """Load Config from a YAML file."""
    with open(yaml_path) as f:
        raw = yaml.safe_load(f) or {}
    return Config.from_dict(raw)
