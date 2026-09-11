import copy
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Batch

from baselines.base_module import BaseLightningModule
from baselines.tr.dataset import TRBatch, TRPairWiseBatch
from baselines.trace_encoder.data.graph import GraphTraceDataset
from baselines.trace_encoder.data.set import SetTraceDataset
from baselines.trace_encoder.data.vector.dataset import VectorTraceDataset
from baselines.trace_encoder.models.graph_encoders.factory import build_graph_encoder
from baselines.trace_encoder.models.language_encoder.language import build_language_encoder
from baselines.trace_encoder.models.set_encoders.factory import build_set_encoder
from baselines.trace_encoder.models.utils import IdentityTraceEncoder
from iditarod.tr.eval import ALL_METRICS, evaluate

_VAL_PREFIXES = {0: "val", 1: "train"}


class TRDualEncoder(BaseLightningModule):
    """Two-tower dual encoder for trace retrieval.

    Both query and trace are encoded independently, then scored via a
    configurable similarity measure (cosine, dot, l2).

    Inherits optimizer/scheduler/DDP logic from BaseLightningModule.
    """

    def __init__(
        self,
        # Trace encoder
        encoder_type: str = "language",
        trace_encoder_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        token_pool: str = "mean",
        freeze: bool = False,
        use_lora: bool = False,
        max_forward_batch: int = 64,
        gradient_checkpointing: bool = False,
        attn_implementation: str | None = None,
        use_embedding_cache: bool = True,
        force_rebuild_embedding_cache: bool = False,
        use_prediction_trace_cache: bool = True,
        # Chunking (passed through for cache key differentiation)
        chunking: bool = False,
        chunk_size: int | None = None,
        overlap: int = 0,
        dm_cache_dir: str | None = None,
        embedding_cache_root: str | None = None,
        # Query encoder
        shared_weights: bool = False,
        query_model_name: str | None = None,
        query_freeze: bool = False,
        # Architecture
        similarity: str = "cosine",
        doc_pool: str = "mean",
        loss: str = "mse",
        margin: float = 1.0,
        # Projection head
        hidden_dims: list[int] | None = None,
        hidden_reduction_factors: list[int] | None = None,
        projection_activation: str = "relu",
        projection_dropout: float = 0.0,
        # Graph encoder (deferred to configure_model)
        gnn_hidden_dim: int = 128,
        gnn_output_dim: int = 256,
        gnn_num_layers: int = 4,
        gnn_dropout: float = 0.1,
        gnn_extra_args: dict | None = None,
        use_vn: bool = True,
        pooling: str = "vn",
        # Set encoder (deferred to configure_model)
        set_hidden_dim: int = 128,
        set_output_dim: int = 128,
        set_dropout: float = 0.1,
        phi_num_layers: int = 4,
        rho_num_layers: int = 4,
        aggregation: str = "sum",
        num_isab_layers: int = 4,
        num_heads: int = 8,
        num_inducing_points: int = 32,
        layer_norm: bool = True,
        # Batch size (for logging)
        batch_size: int = 32,
        # Optimizer / scheduler (forwarded to BaseLightningModule)
        optimizer: str = "adamw",
        lr: float = 1e-5,
        weight_decay: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.999,
        scheduler: str = "none",
        warmup_steps: int = 0,
        min_lr: float = 0.0,
        max_epochs: int = 10,
        factor: float = 0.1,
        plateau_patience: int = 10,
        monitor: str = "val/loss",
        monitor_mode: str = "min",
        # Remaining trainer fields absorbed here
        **kwargs,
    ):
        super().__init__(
            optimizer=optimizer,
            lr=lr,
            weight_decay=weight_decay,
            beta1=beta1,
            beta2=beta2,
            scheduler=scheduler,
            warmup_steps=warmup_steps,
            min_lr=min_lr,
            max_epochs=max_epochs,
            factor=factor,
            plateau_patience=plateau_patience,
            monitor=monitor,
            monitor_mode=monitor_mode,
            **kwargs,
        )
        self.save_hyperparameters(logger=False)
        self._val_accumulators: dict[int, dict[str, list]] = {}
        self._caches_flushed = False
        self._prediction_trace_cache: dict[str, torch.Tensor] = {}
        self._projection_only_training = False
        self.prediction_metadata: dict | None = None

        if encoder_type in ("vector", "graph", "set"):
            # Deferred: trace_encoder + trace_projection built in configure_model()
            # (vector_dim / graph vocab sizes are only known after prepare_data)
            self.trace_encoder = None
            self.trace_projection = None
        else:
            cache_key_extra = f"chunking={chunking}:chunk_size={chunk_size}:overlap={overlap}"
            self.trace_encoder = build_language_encoder(
                trace_encoder_model_name,
                use_lora=use_lora,
                token_pool=token_pool, doc_pool=doc_pool, freeze=freeze,
                max_forward_batch=max_forward_batch,
                gradient_checkpointing=gradient_checkpointing,
                attn_implementation=attn_implementation,
                use_cache=use_embedding_cache,
                force_rebuild_cache=force_rebuild_embedding_cache,
                cache_key_extra=cache_key_extra,
                cache_root=embedding_cache_root,
            )
            self.trace_projection = self._build_projection(self.trace_encoder.output_dim)

        if shared_weights:
            self.query_encoder = self.trace_encoder
            self.query_projection = self.trace_projection
        else:
            self.query_encoder = build_language_encoder(
                query_model_name or trace_encoder_model_name,
                token_pool=token_pool, freeze=query_freeze,
                max_forward_batch=max_forward_batch,
                attn_implementation=attn_implementation,
                use_cache=use_embedding_cache,
                force_rebuild_cache=force_rebuild_embedding_cache,
                cache_key_extra=f"chunking={chunking}:chunk_size={chunk_size}:overlap={overlap}",
                cache_root=embedding_cache_root,
            )
            self.query_projection = self._build_projection(self.query_encoder.output_dim)

        if freeze and self.trace_encoder is not None:
            self.trace_encoder.eval()
        if query_freeze:
            self.query_encoder.eval()

    # ------------------------------------------------------------------
    # Overrides
    # ------------------------------------------------------------------

    def configure_model(self) -> None:
        """Deferred init for vector/graph/set trace encoder (needs vocab from prepare_data)."""
        if self.trace_encoder is not None:
            return
        encoder_type = self.hparams.encoder_type
        if encoder_type not in ("vector", "graph", "set"):
            raise ValueError(
                f"configure_model called with encoder_type={encoder_type!r}, "
                "expected 'vector', 'graph', or 'set' (language encoders are built in __init__)"
            )

        if encoder_type == "vector":
            vocab_path = Path(self.hparams.dm_cache_dir) / "vocab.json"
            spec = VectorTraceDataset.load(vocab_path).model_input_spec()
            self.trace_encoder = IdentityTraceEncoder(input_dim=spec["input_dim"])
            self.trace_projection = self._build_projection(spec["input_dim"])
        elif encoder_type == "graph":
            graph_vocab_path = Path(self.hparams.dm_cache_dir) / "graph_vocab.json"
            spec = GraphTraceDataset.load(graph_vocab_path).model_input_spec()
            self.trace_encoder = build_graph_encoder(
                model_name=self.hparams.trace_encoder_model_name,
                embed_vocab_sizes=spec["embed_vocab_sizes"],
                embed_dim=spec["embed_dim"],
                onehot_total_dim=spec["onehot_total_dim"],
                n_numerical=spec["n_numerical"],
                hidden_dim=self.hparams.gnn_hidden_dim,
                output_dim=self.hparams.gnn_output_dim,
                num_layers=self.hparams.gnn_num_layers,
                dropout=self.hparams.gnn_dropout,
                use_vn=self.hparams.use_vn,
                pooling=self.hparams.pooling,
                freeze=self.hparams.freeze,
                extra_args=self.hparams.gnn_extra_args or {},
            )
            self.trace_projection = self._build_projection(self.hparams.gnn_output_dim)
        else:  # set
            set_vocab_path = Path(self.hparams.dm_cache_dir) / "set_vocab.json"
            spec = SetTraceDataset.load(set_vocab_path).model_input_spec()
            self.trace_encoder = build_set_encoder(
                model_name=self.hparams.trace_encoder_model_name,
                embed_vocab_sizes=spec["embed_vocab_sizes"],
                embed_dim=spec["embed_dim"],
                onehot_total_dim=spec["onehot_total_dim"],
                n_numerical=spec["n_numerical"],
                hidden_dim=self.hparams.set_hidden_dim,
                output_dim=self.hparams.set_output_dim,
                dropout=self.hparams.set_dropout,
                phi_num_layers=self.hparams.phi_num_layers,
                rho_num_layers=self.hparams.rho_num_layers,
                aggregation=self.hparams.aggregation,
                num_isab_layers=self.hparams.num_isab_layers,
                num_heads=self.hparams.num_heads,
                num_inducing_points=self.hparams.num_inducing_points,
                layer_norm=self.hparams.layer_norm,
                freeze=self.hparams.freeze,
            )
            self.trace_projection = self._build_projection(self.hparams.set_output_dim)

    def train(self, mode=True):
        super().train(mode)
        if mode:
            if self.hparams.freeze and self.trace_encoder is not None:
                self.trace_encoder.eval()
            if self.hparams.query_freeze:
                self.query_encoder.eval()
        return self

    def log(self, name, value, batch_size=None, **kwargs):
        if batch_size is None:
            batch_size = self.hparams.batch_size
        super().log(name, value, batch_size=batch_size, **kwargs)

    def _get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]

    def start_projection_only_training(self, trace_cache_root: Path | str) -> None:
        """Freeze both towers and cache post-finetuning trace embeddings locally."""
        freeze_with_cache = getattr(self.trace_encoder, "freeze_with_run_local_cache", None)
        if freeze_with_cache is not None:
            freeze_with_cache(Path(trace_cache_root) / "trace")
        else:
            self._freeze_encoder(self.trace_encoder)

        if self.query_encoder is not self.trace_encoder:
            self._freeze_encoder(self.query_encoder)

        self.hparams.freeze = True
        self.hparams.query_freeze = True
        self._projection_only_training = True
        self._caches_flushed = False

    def clear_projection_only_cache(self) -> None:
        """Release the post-finetuning trace cache at the end of the run."""
        clear_cache = getattr(self.trace_encoder, "clear_run_local_cache", None)
        if clear_cache is not None:
            clear_cache()

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        if self.prediction_metadata is not None:
            checkpoint["tr_prediction"] = self.prediction_metadata

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        metadata = checkpoint.get("tr_prediction")
        same_frozen_stage = (
            self._projection_only_training and metadata is not None
            and self.prediction_metadata is not None
            and metadata.get("cache_id") == self.prediction_metadata.get("cache_id")
            and metadata.get("stage") == "projection"
        )
        self.prediction_metadata = metadata
        self._prediction_trace_cache.clear()
        # Only projections vary within this stage. A fresh load must never reuse
        # a constructor's pretrained/global cache for the learned backbone.
        if metadata is not None and not same_frozen_stage:
            for encoder in (self.trace_encoder, self.query_encoder):
                disable_cache = getattr(encoder, "disable_embedding_cache", None)
                if disable_cache is not None:
                    disable_cache()
        self._caches_flushed = False

    @staticmethod
    def _freeze_encoder(encoder: nn.Module | None) -> None:
        if encoder is None:
            return
        for parameter in encoder.parameters():
            parameter.requires_grad = False
        encoder.eval()

    def _build_projection(self, input_dim: int) -> nn.Module:
        if self.hparams.hidden_dims is not None:
            dims = self.hparams.hidden_dims
        elif self.hparams.hidden_reduction_factors is not None:
            dims = [input_dim // f for f in self.hparams.hidden_reduction_factors]
        else:
            return nn.Identity()
        act_cls = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh, "none": nn.Identity}[self.hparams.projection_activation]
        layers: list[nn.Module] = []
        prev = input_dim
        for i, d in enumerate(dims):
            layers.append(nn.Linear(prev, d))
            # No activation/dropout on the final layer
            if i < len(dims) - 1:
                layers.append(act_cls())
                if self.hparams.projection_dropout > 0:
                    layers.append(nn.Dropout(self.hparams.projection_dropout))
            prev = d
        return nn.Sequential(*layers)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    @staticmethod
    def _prefix_ids(ids: list[str] | None, prefix: str) -> list[str] | None:
        return [f"{prefix}{id_}" for id_ in ids] if ids else None

    def forward(
        self,
        query_batch: dict[str, torch.Tensor],
        trace_batch: dict[str, torch.Tensor],
        query_ids: list[str] | None = None,
        trace_ids: list[str] | None = None,
    ) -> torch.Tensor:
        q_emb = self.query_projection(self.query_encoder(query_batch, ids=self._prefix_ids(query_ids, "q:")))
        t_emb = self.trace_projection(self.trace_encoder(trace_batch, ids=self._prefix_ids(trace_ids, "t:")))
        return self._score(q_emb, t_emb)

    def _score(self, q_emb: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        sim = self.hparams.similarity
        if sim == "cosine":
            q_emb = F.normalize(q_emb, p=2, dim=-1)
            t_emb = F.normalize(t_emb, p=2, dim=-1)
            return (q_emb * t_emb).sum(dim=-1)
        if sim == "dot":
            return (q_emb * t_emb).sum(dim=-1)
        if sim == "l2":
            return -(q_emb - t_emb).pow(2).sum(dim=-1)
        raise ValueError(f"Unknown similarity: {sim!r}")

    # ------------------------------------------------------------------
    # Training / validation / predict
    # ------------------------------------------------------------------

    def training_step(self, batch: TRBatch | TRPairWiseBatch, batch_idx: int) -> torch.Tensor:
        if isinstance(batch, TRPairWiseBatch):
            return self._pairwise_training_step(batch)
        scores = self.forward(batch.query_batch, batch.trace_batch,
                              query_ids=batch.query_ids, trace_ids=batch.trace_ids)
        loss = self._compute_loss(scores, batch.labels.to(self.device), batch.mask.to(self.device))
        self.log("train/loss", loss, prog_bar=True, on_epoch=True, on_step=True, sync_dist=True)
        return loss

    def _pairwise_training_step(self, batch: TRPairWiseBatch) -> torch.Tensor:
        q_emb = self.query_projection(self.query_encoder(batch.query_batch, ids=self._prefix_ids(batch.query_ids, "q:")))
        t_pos_emb = self.trace_projection(self.trace_encoder(batch.trace_pos_batch, ids=self._prefix_ids(batch.trace_pos_ids, "t:")))
        t_neg_emb = self.trace_projection(self.trace_encoder(batch.trace_neg_batch, ids=self._prefix_ids(batch.trace_neg_ids, "t:")))
        s_pos = self._score(q_emb, t_pos_emb)
        s_neg = self._score(q_emb, t_neg_emb)
        target = torch.ones_like(s_pos)
        loss = F.margin_ranking_loss(s_pos, s_neg, target, margin=self.hparams.margin)
        self.log("train/loss", loss, prog_bar=True, on_epoch=True, on_step=True, sync_dist=True)
        return loss

    def validation_step(self, batch: TRBatch, batch_idx: int, dataloader_idx: int = 0) -> None:
        scores = self.forward(batch.query_batch, batch.trace_batch,
                              query_ids=batch.query_ids, trace_ids=batch.trace_ids)
        accum = self._get_val_accum(dataloader_idx)
        accum["scores"].extend(scores.detach().cpu().tolist())
        accum["relevances"].extend(batch.labels.cpu().tolist())
        accum["query_ids"].extend(batch.query_ids)
        accum["trace_ids"].extend(batch.trace_ids)
        accum["taxonomies"].extend(batch.taxonomies)

    def on_validation_epoch_end(self) -> None:
        if not self._val_accumulators:
            return

        val_dataloaders = self.trainer.val_dataloaders
        if not isinstance(val_dataloaders, (list, tuple)):
            val_dataloaders = [val_dataloaders]

        for dl_idx, accum in sorted(self._val_accumulators.items()):
            if not accum["scores"]:
                continue

            prefix = _VAL_PREFIXES.get(dl_idx, f"dl{dl_idx}")
            n_real = len(val_dataloaders[dl_idx].dataset)

            if len(accum["scores"]) < n_real and self.trainer.sanity_checking:
                continue

            scores = self._gather_and_trim(
                torch.tensor(accum["scores"], device=self.device), n_real,
            ).cpu().tolist()
            relevances = self._gather_and_trim(
                torch.tensor(accum["relevances"], device=self.device), n_real,
            ).cpu().tolist()
            query_ids, trace_ids, taxonomies = self._gather_and_trim_strings(
                accum["query_ids"], accum["trace_ids"], accum["taxonomies"], n_real,
            )

            predictions_df = pd.DataFrame({
                "query_id": query_ids, "trace_id": trace_ids, "score": scores,
            })
            qrels_df = pd.DataFrame({
                "query_id": query_ids, "trace_id": trace_ids, "relevance": relevances,
            })
            queries_df = pd.DataFrame({
                "query_id": query_ids, "taxonomy": taxonomies,
            }).drop_duplicates("query_id")

            # Val loss (only on the real val split, not train monitor)
            if dl_idx == 0:
                scores_t = torch.tensor(scores, device=self.device)
                labels_t = torch.tensor(relevances, device=self.device)
                val_loss = self._compute_val_loss(scores_t, labels_t, query_ids)
                self.log("val/loss", val_loss, prog_bar=False, sync_dist=True, batch_size=1)

            results_df = evaluate(predictions_df, qrels_df, queries_df)
            for _, row in results_df.iterrows():
                group = str(row["taxonomy"]).lower().replace(" ", "_")
                for metric in ALL_METRICS:
                    if metric in row:
                        log_name = f"{prefix}/{group}/{metric.replace('@', '_')}"
                        self.log(
                            log_name,
                            torch.tensor(float(row[metric]), device=self.device),
                            prog_bar=(prefix == "val" and group == "all" and metric == "ndcg@10"),
                            sync_dist=True,
                            batch_size=1,
                        )

        self._val_accumulators.clear()

    def on_train_epoch_end(self) -> None:
        super().on_train_epoch_end()
        self._flush_embedding_caches()

    def on_predict_start(self) -> None:
        self._prediction_trace_cache.clear()

    def predict_step(self, batch: TRBatch, batch_idx: int) -> torch.Tensor:
        if not self.hparams.use_prediction_trace_cache:
            return self.forward(batch.query_batch, batch.trace_batch,
                                query_ids=batch.query_ids, trace_ids=batch.trace_ids)

        q_emb = self.query_projection(
            self.query_encoder(batch.query_batch, ids=self._prefix_ids(batch.query_ids, "q:"))
        )
        t_emb = self._cached_prediction_trace_embeddings(batch.trace_batch, batch.trace_ids)
        return self._score(q_emb, t_emb)

    def on_predict_epoch_end(self) -> None:
        # Reset flag so predict-phase cache entries (unseen during training) get flushed
        self._caches_flushed = False
        self._flush_embedding_caches()

    def on_predict_end(self) -> None:
        self._prediction_trace_cache.clear()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _cached_prediction_trace_embeddings(
        self,
        trace_batch: dict[str, torch.Tensor] | torch.Tensor | Batch,
        trace_ids: list[str],
    ) -> torch.Tensor:
        """Encode each trace at most once during this rank's predict loop."""
        missing_indices: list[int] = []
        scheduled_ids: set[str] = set()
        for index, trace_id in enumerate(trace_ids):
            if trace_id not in self._prediction_trace_cache and trace_id not in scheduled_ids:
                missing_indices.append(index)
                scheduled_ids.add(trace_id)

        new_embeddings: dict[str, torch.Tensor] = {}
        if missing_indices:
            missing_batch = self._prediction_batch_subset(trace_batch, missing_indices)
            missing_ids = [trace_ids[index] for index in missing_indices]
            embeddings = self.trace_projection(
                self.trace_encoder(missing_batch, ids=self._prefix_ids(missing_ids, "t:"))
            )
            for trace_id, embedding in zip(missing_ids, embeddings):
                cached = embedding.detach().cpu()
                self._prediction_trace_cache[trace_id] = cached
                new_embeddings[trace_id] = embedding

        ordered_embeddings = [
            new_embeddings[trace_id]
            if trace_id in new_embeddings
            else self._prediction_trace_cache[trace_id].to(self.device)
            for trace_id in trace_ids
        ]
        return torch.stack(ordered_embeddings)

    @staticmethod
    def _prediction_batch_subset(
        batch: dict[str, torch.Tensor] | torch.Tensor | Batch,
        indices: list[int],
    ) -> dict[str, torch.Tensor] | torch.Tensor | Batch:
        if isinstance(batch, dict):
            return TRDualEncoder._prediction_language_batch_subset(batch, indices)
        if isinstance(batch, Batch):
            return TRDualEncoder._prediction_graph_batch_subset(batch, indices)
        index = torch.tensor(indices, device=batch.device)
        return batch.index_select(0, index)

    @staticmethod
    def _prediction_language_batch_subset(
        batch: dict[str, torch.Tensor],
        indices: list[int],
    ) -> dict[str, torch.Tensor]:
        if "chunks_per_doc" not in batch:
            index = torch.tensor(indices, device=batch["input_ids"].device)
            return {key: value.index_select(0, index) for key, value in batch.items()}

        chunks_per_doc = batch["chunks_per_doc"]
        offsets = [0]
        for chunk_count in chunks_per_doc:
            offsets.append(offsets[-1] + chunk_count)
        chunk_indices = [
            chunk_index
            for doc_index in indices
            for chunk_index in range(offsets[doc_index], offsets[doc_index + 1])
        ]
        index = torch.tensor(chunk_indices, device=batch["input_ids"].device)
        subset = {
            key: value.index_select(0, index)
            for key, value in batch.items()
            if key != "chunks_per_doc"
        }
        subset["chunks_per_doc"] = [chunks_per_doc[doc_index] for doc_index in indices]
        return subset

    @staticmethod
    def _prediction_graph_batch_subset(batch: Batch, indices: list[int]) -> Batch:
        # GraphTraceDataset densifies these attributes after PyG collation, so PyG's
        # normal get_example path cannot slice them using its original flat metadata.
        source = copy.copy(batch)
        dense_attributes = {}
        for key in ("spatial_pos", "pace_reach"):
            value = getattr(source, key, None)
            if value is not None and value.ndim == 3:
                dense_attributes[key] = value
                delattr(source, key)

        selected = Batch.from_data_list(source.index_select(indices))
        if dense_attributes:
            index = torch.tensor(indices, device=batch.batch.device)
            # The selected graphs can have a smaller maximum size than the source batch.
            max_nodes = int((selected.ptr[1:] - selected.ptr[:-1]).max())
            for key, value in dense_attributes.items():
                setattr(selected, key, value.index_select(0, index)[:, :max_nodes, :max_nodes])
        return selected

    def _flush_embedding_caches(self) -> None:
        """Persist embedding caches to disk after the first training epoch."""
        if self._caches_flushed:
            return
        # Stable tower order on every rank, deduplicated by object identity.
        encoders = [self.trace_encoder]
        if self.query_encoder is not self.trace_encoder:
            encoders.append(self.query_encoder)
        for encoder in encoders:
            if not hasattr(encoder, "has_pending_cache"):
                continue
            pending = torch.tensor(int(encoder.has_pending_cache()), device=self.device)
            if self.trainer.world_size > 1:
                dist.all_reduce(pending, op=dist.ReduceOp.MAX)
            if not pending.item():
                continue
            self._caches_flushed = True
            cache_dir = encoder.cache_path()
            shard_dir = cache_dir / "_shards"
            encoder.save_cache_shard(shard_dir / f"rank_{self.trainer.global_rank}")
            if self.trainer.world_size > 1:
                self.trainer.strategy.barrier("embedding_cache_shards")
            if self.trainer.is_global_zero:
                encoder.merge_cache_shards(shard_dir, self.trainer.world_size)
            if self.trainer.world_size > 1:
                self.trainer.strategy.barrier("embedding_cache_merged")
            encoder.load_cache_from_disk(cache_dir / "embeddings")

    def _get_val_accum(self, dataloader_idx: int) -> dict[str, list]:
        if dataloader_idx not in self._val_accumulators:
            self._val_accumulators[dataloader_idx] = {
                "scores": [], "relevances": [], "query_ids": [],
                "trace_ids": [], "taxonomies": [],
            }
        return self._val_accumulators[dataloader_idx]

    def _gather_and_trim_strings(
        self,
        query_ids: list[str],
        trace_ids: list[str],
        taxonomies: list[str],
        n_real: int,
    ) -> tuple[list[str], list[str], list[str]]:
        """All-gather string lists across DDP ranks and trim padding."""
        if self.trainer.world_size <= 1:
            return query_ids[:n_real], trace_ids[:n_real], taxonomies[:n_real]

        world = self.trainer.world_size
        gathered = []
        for local in (query_ids, trace_ids, taxonomies):
            parts = [None] * world
            dist.all_gather_object(parts, local)
            gathered.append(parts)

        # Interleave in round-robin order to match DistributedSampler assignment
        results: list[list[str]] = [[] for _ in range(3)]
        max_len = max(len(g) for g in gathered[0])
        for i in range(max_len):
            for r in range(world):
                if i < len(gathered[0][r]):
                    for k in range(3):
                        results[k].append(gathered[k][r][i])

        return results[0][:n_real], results[1][:n_real], results[2][:n_real]

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def _compute_loss(
        self,
        scores: torch.Tensor,
        labels: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.hparams.loss == "mse":
            return F.mse_loss(scores[mask], labels[mask])
        raise ValueError(f"Unknown loss: {self.hparams.loss!r}")

    @torch.no_grad()
    def _compute_val_loss(
        self,
        scores: torch.Tensor,
        labels: torch.Tensor,
        query_ids: list[str],
    ) -> torch.Tensor:
        """Compute validation loss from accumulated scores/labels (CPU, no grad)."""
        if self.hparams.loss == "mse":
            return F.mse_loss(scores, labels)
        if self.hparams.loss == "margin_ranking":
            qid_to_indices: dict[str, list[int]] = defaultdict(list)
            for i, qid in enumerate(query_ids):
                qid_to_indices[qid].append(i)
            all_si: list[torch.Tensor] = []
            all_sj: list[torch.Tensor] = []
            for qid, idxs in qid_to_indices.items():
                if len(idxs) < 2:
                    continue
                idx_t = torch.tensor(idxs, device=scores.device)
                q_scores = scores[idx_t]
                q_labels = labels[idx_t]
                diff = q_labels.unsqueeze(1) - q_labels.unsqueeze(0)
                i_idx, j_idx = (diff > 0).nonzero(as_tuple=True)
                if len(i_idx) == 0:
                    continue
                all_si.append(q_scores[i_idx])
                all_sj.append(q_scores[j_idx])
            if not all_si:
                return torch.tensor(0.0, device=scores.device)
            n_pairs = sum(s.size(0) for s in all_si)
            target = torch.ones(n_pairs, device=scores.device)
            return F.margin_ranking_loss(
                torch.cat(all_si), torch.cat(all_sj), target, margin=self.hparams.margin,
            )
        raise ValueError(f"Unknown loss: {self.hparams.loss!r}")
