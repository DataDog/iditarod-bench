import hashlib
import logging
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from baselines.config import TraceEncoderConfig
from baselines.fd.models.cross_cell.factory import build_trace_cross_cell
from baselines.fd.models.set_pool.factory import build_set_pool
from baselines.trace_encoder.data.factory import build_trace_dataset
from baselines.trace_encoder.models.factory import build_trace_encoder

logger = logging.getLogger(__name__)

# The stages the grad-norm breakdown reports, so a run without a trace module still logs the same
# three series (all zero) as one with it.
TRACE_GRAD_GROUPS = ("trace_encoder", "trace_proj", "set_pool")


class FDTraceModule(nn.Module):
    """Trace branch of the classifier: per-trace ``encoder``, ``set_pool`` over each cell's bag, then
    ``cross_cell`` into one vector per instance. Layers are built by ``build()``, not here, because
    their widths come from a fitted spec that exists only once the datamodule has written the cache.
    """

    def __init__(self, hparams, cells: tuple[str, ...]) -> None:
        super().__init__()
        # The run's resolved hyperparameters, SHARED with the owning classifier: resolve_top_k writes
        # back into them, and that write is what makes the budget survive checkpointing.
        self.hparams = hparams
        self.cells = tuple(cells)
        self._te_cfg = TraceEncoderConfig(**hparams.trace_encoder)
        self.freeze = self._te_cfg.freeze
        self.trace_chunk_size = hparams.trace_chunk_size
        # Recompute each chunk's collate->encode->phi in backward, so activations are O(traces x hidden)
        # not O(traces x D). Only pays for wide-D encoders (vector 199k, graphormer N^2), and uncapped.
        self.chunk_checkpointing = hparams.chunk_checkpointing
        self.encoder = None
        self.trace_proj = None
        self.cross_cell = None
        self.set_pool = None
        self.trace_norm = None
        self.trace_dim = 0
        self.output_dim = 0
        self._reference_cell = None
        self._sentinel_cells: frozenset[str] = frozenset()
        # This rank's read-only handle on the fitted trace cache, attached in attach_store().
        self.ds = None
        self._dense_keep: frozenset[str] = frozenset()
        # Per-forward wall-clock of the trace path, so a slow epoch can be attributed to a stage.
        # Read (and reset) by the classifier, which owns the logging.
        self.stage_s: dict[str, float] = {"read": 0.0, "collate": 0.0, "encode": 0.0,
                                          "cross_cell": 0.0, "traces": 0}
        # Zero-size buffer so ``device`` tracks .to() / DDP placement even when the encoder is
        # parameter-free. Non-persistent, so it stays out of the checkpoint.
        self.register_buffer("_device_probe", torch.zeros(0), persistent=False)

    @property
    def device(self) -> torch.device:
        """Where this branch lives. A plain nn.Module has no Lightning ``device``, so read the probe."""
        return self._device_probe.device

    def attach_store(self) -> None:
        """Attach this rank's read-only feature store: load_state + traces id-map + db path."""
        ds = build_trace_dataset(self._te_cfg)
        ds.attach(Path(self.hparams.cache_dir))
        self.ds = ds

    def resolve_top_k(self, dm) -> None:
        """Turn ``set_pool_top_k: None`` into the largest TRAIN bag, which makes the pool lossless there.
        Anchored on the observed bags, not on ``traces_per_cell``, which is itself allowed to be None.
        Val and test are only REPORTED, so the budget stays a train-time choice."""
        if self.hparams.set_pool != "sort" or self.hparams.set_pool_top_k is not None:
            return
        trace_dm = getattr(dm, "trace_dm", dm)
        sizes = {name: _max_bag_size(getattr(trace_dm, f"{name}_set", None))
                 for name in ("train", "val", "test")}
        if sizes["train"] is None:
            raise ValueError(
                "set_pool_top_k is None and no train split is available to derive it from. Set it "
                "explicitly, or build the datamodule before the model."
            )
        self.hparams.set_pool_top_k = sizes["train"]
        over = [n for n in ("val", "test") if sizes[n] is not None and sizes[n] > sizes["train"]]
        logger.info("set_pool_top_k derived from the largest train bag: %d (val=%s, test=%s)",
                    sizes["train"], sizes["val"], sizes["test"])
        if over:
            logger.warning(
                "set_pool_top_k=%d comes from train, but %s hold larger bags (%s). Those counts are "
                "capped at the budget, so tail_exceedance will warn if any of them actually saturates.",
                sizes["train"], " and ".join(over), {n: sizes[n] for n in over},
            )

    def build(
        self, spec: dict,
        embedding_cache_root: str | None = None,
    ) -> None:
        """Construct encoder -> projector -> cross-cell -> set pool -> output norm from the fitted
        ``spec``. The embedding-cache paths are language-only, None = the encoder's local-only default."""
        self.encoder = build_trace_encoder(
            self._te_cfg, spec,
            embedding_cache_root=embedding_cache_root,
        )
        # The dense (B, Nmax, Nmax) structs this encoder actually consumes. Everything else is dropped
        # in collate, so a GIN chunk never builds the spatial_pos it never reads (frozenset = drop all).
        self._dense_keep = getattr(self.encoder, "uses_dense_struct", frozenset())
        # The projector runs PER TRACE, so everything downstream is sized on the projected width.
        # Pooling first would scramble a pool whose output is a structured layout, not an opaque vector.
        pdim = self.hparams.trace_proj_dim
        self.trace_proj = nn.Linear(self.encoder.output_dim, pdim) if pdim else None
        self.trace_dim = pdim or self.encoder.output_dim
        self.cross_cell = build_trace_cross_cell(
            self.hparams.trace_cross_cell, self.cells, in_dim=self.trace_dim,
            q=self.hparams.tail_exceedance_q, tau=self.hparams.tail_exceedance_tau,
            level_agg=self.hparams.tail_exceedance_level_agg,
            level_side=self.hparams.tail_exceedance_side,
            top_k=self.hparams.set_pool_top_k, side=self.hparams.set_pool_side,
            reference_pool=self.hparams.set_pool_reference or self.hparams.set_pool,
        )
        ref_cell = getattr(self.cross_cell, "reference_cell", None)
        self._reference_cell = ref_cell
        sentinel_cells = set(getattr(self.cross_cell, "sentinel_cells", ()))
        if ref_cell is not None:
            sentinel_cells.add(ref_cell)
        self._sentinel_cells = frozenset(sentinel_cells)
        ref_name = self.hparams.set_pool_reference or self.hparams.set_pool
        if self.hparams.set_pool_reference and ref_cell is None:
            raise ValueError(
                f"set_pool_reference={self.hparams.set_pool_reference!r} needs a cross-cell with a "
                f"reference role, but trace_cross_cell={self.hparams.trace_cross_cell!r} has none."
            )
        self.set_pool = nn.ModuleDict({
            c: self._build_pool(ref_name if c == ref_cell else self.hparams.set_pool) for c in self.cells
        })
        if any(p.requires_full_set for p in self.set_pool.values()):
            # A full-set pool holds a whole cell's embeddings at once, so traces_per_cell is what
            # bounds memory here and chunk_checkpointing cannot help.
            logger.warning(
                "%s pool holds a cell's whole trace set at once -> cap data.traces_per_cell to bound memory%s",
                ", ".join(sorted({type(p).__name__ for p in self.set_pool.values()})),
                " (chunk_checkpointing is inert for full-set pools)" if self.chunk_checkpointing else "",
            )
        if getattr(self.cross_cell, "tau", None) == 0.0:
            # A hard indicator (tau = 0) severs the gradient, so NOTHING upstream of it can learn, and it
            # does so silently: the grad stays populated (DDP is happy) but exactly zero, so only decay moves.
            live = [f"{owner}.{n}"
                    for owner, mod in (("trace_encoder", self.encoder), ("trace_proj", self.trace_proj))
                    if mod is not None
                    for n, p in mod.named_parameters() if p.requires_grad]
            if live:
                raise ValueError(
                    f"trace_cross_cell={self.hparams.trace_cross_cell!r} with tail_exceedance_tau=0 severs "
                    f"gradients, so every module in front of it must be parameter-free or frozen, but "
                    f"{len(live)} params require grad (e.g. {live[:3]}). Either set tail_exceedance_tau > 0 to "
                    f"route a straight-through gradient, or set trace_encoder.freeze=true / drop "
                    f"trace_proj_dim."
                )
        self.output_dim = self.cross_cell.output_dim(self.per_cell_dims)
        # Optional norm on the (projected) pooled trace embedding (concat over cells) before the head.
        tn = self.hparams.trace_norm
        self.trace_norm = (
            nn.BatchNorm1d(self.output_dim) if tn == "batchnorm"
            else nn.LayerNorm(self.output_dim) if tn == "layernorm"
            else nn.Identity()
        )

    def forward(self, batch: dict) -> torch.Tensor:
        """The batch's trace cells to one ``(n, output_dim)`` block."""
        cells = batch["trace_cells"] if "trace_cells" in batch else batch["cells"]
        n = len(batch["labels"])
        embs = self.encode_cells_for_cross(cells, n)
        t0 = time.perf_counter()
        block = self.cross_cell(embs, n, self.device)
        if getattr(self.hparams, "trace_block_noise", False):
            block = self._fixed_noise(batch, block)
        out = self.trace_norm(block)
        self.stage_s["cross_cell"] += time.perf_counter() - t0
        return out

    @staticmethod
    def _fixed_noise(batch: dict, like: torch.Tensor) -> torch.Tensor:
        """Replace each instance block with stable Gaussian noise of the same shape and dtype."""
        out = torch.empty_like(like)
        for i, instance_id in enumerate(batch["instance_ids"]):
            digest = hashlib.blake2b(str(instance_id).encode(), digest_size=8).digest()
            seed = int.from_bytes(digest, "big") % (2**63 - 1)
            generator = torch.Generator().manual_seed(seed)
            out[i] = torch.randn(like.shape[1], generator=generator).to(like.device, like.dtype)
        return out

    @property
    def per_cell_dims(self) -> dict[str, int]:
        """What each cell's pool emits, since the reference may be pooled differently."""
        return {c: self.set_pool[c].output_dim for c in self.cells}

    def encode_cells_for_cross(self, cells: dict, n: int) -> dict:
        """Per-cell input for the cross-cell aggregation: present-masked pooled vectors."""
        return self._encode_cells(cells, n)

    def uncalled_params(self) -> list[nn.Parameter]:
        """The params of the stages a rank whose cells are all empty never runs, for the DDP guard.
        The cross-cell and the output norm are excluded: they run on the zero vectors regardless."""
        params = [p for p in self.encoder.parameters() if p.requires_grad] if self.encoder is not None else []
        if self.set_pool is not None:
            params += [p for pool in self.set_pool.values() for p in pool.parameters() if p.requires_grad]
        # The projector runs per trace, so on a rank where every cell is empty it is never called
        # either. Without this it would miss the all-reduce.
        if self.trace_proj is not None:
            params += [p for p in self.trace_proj.parameters() if p.requires_grad]
        return params

    def grad_norms(self) -> dict[str, float]:
        """Per-stage gradient L2, which is what separates a live straight-through gradient from a dead
        one: the loss can keep moving on the time-series branch while this branch receives exactly nothing."""
        return {"trace_encoder": group_grad_norm(self.encoder),
                "trace_proj": group_grad_norm(self.trace_proj),
                "set_pool": sum(group_grad_norm(p) for p in self.set_pool.values())}

    def flush_embedding_caches(self, lm) -> None:
        """Persist a frozen language encoder's embedding cache: each rank writes a shard, rank 0 merges
        and all reload. No-op when the encoder has no cache. ``lm`` owns the collectives."""
        # The proceed decision must be COLLECTIVE: a reuse job gets partial cache hits across ranks, so a
        # per-rank early return desyncs the barriers into a deadlock. Any rank pending -> every rank runs.
        enc = self.encoder
        has_local = hasattr(enc, "has_pending_cache") and enc.has_pending_cache()
        if lm.trainer.world_size > 1:
            flags = lm.all_gather(torch.tensor(float(has_local), device=lm.device))
            if float(flags.sum()) == 0.0:
                return
        elif not has_local:
            return
        cache_dir = enc.cache_path()
        shard_dir = cache_dir / "_shards"
        enc.save_cache_shard(shard_dir / f"rank_{lm.trainer.global_rank}")  # no-op if this rank has none
        if lm.trainer.world_size > 1:
            lm.trainer.strategy.barrier("fd_embedding_cache_shards")
        if lm.trainer.is_global_zero:
            enc.merge_cache_shards(shard_dir, lm.trainer.world_size)
        if lm.trainer.world_size > 1:
            lm.trainer.strategy.barrier("fd_embedding_cache_merged")
        enc.load_cache_from_disk(cache_dir / "embeddings")

    def _encode_cells(self, cells: dict, n: int) -> dict[str, torch.Tensor]:
        """Encode each cell's traces in ``trace_chunk_size`` chunks and pool, so peak memory is bounded
        by the chunk rather than the uncapped trace count. Returns present-masked vectors per cell."""
        if self.ds is None:
            raise RuntimeError(
                "FDTraceModule.ds is not set - call attach_store() (and re-attach it after "
                "load_from_checkpoint)."
            )
        embs: dict[str, torch.Tensor] = {}
        for name in self.cells:
            c = cells[name]
            pool = self.set_pool[name]
            ids, segment = c["ids"], c["segment"]
            if not ids:
                z = torch.zeros(n, pool.output_dim, device=self.device)
            elif pool.requires_full_set:
                # Attention pools need the whole set at once, so collect the chunk embeddings then pool
                # once. chunk_checkpointing cannot apply, so memory is bounded by traces_per_cell alone.
                h_parts = [
                    self._encode_chunk(ids[lo:lo + self.trace_chunk_size])
                    for lo in range(0, len(ids), self.trace_chunk_size)
                ]
                z = pool(self._project(torch.cat(h_parts, dim=0)), segment.to(self.device), n)
            else:
                state = pool.begin(n, self.device)
                for lo in range(0, len(ids), self.trace_chunk_size):
                    chunk_ids = ids[lo:lo + self.trace_chunk_size]
                    seg = segment[lo:lo + self.trace_chunk_size].to(self.device)
                    if self.chunk_checkpointing and torch.is_grad_enabled():
                        # `seg` is a CUDA anchor arg, its value unused inside: it makes the checkpoint
                        # stash the CUDA RNG, so the dropout replayed in backward matches the forward.
                        x = checkpoint(self._encode_phi_chunk, chunk_ids, seg, name, use_reentrant=False)
                        state = pool.scatter_x(state, x, seg, n)
                    else:
                        h = self._encode_chunk(chunk_ids)
                        # Projected per chunk, as streaming forces. A Linear's GEMM is not row-wise exact,
                        # so this differs from the full-set path's whole-cell projection at float epsilon,
                        # enough for a strict downstream threshold to flip a trace on the chunk size.
                        state = pool.update(state, self._project(h), seg, n)
                z = pool.finish(state)
            embs[name] = self._mask_absent_cell(name, z, c["present"].to(self.device))
        return embs

    def _mask_absent_cell(self, name: str, pooled: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        """Keep reference absence distinct from the real all-zero vector the statistic can consume."""
        mask = present.bool().unsqueeze(1)
        if name in self._sentinel_cells:
            return torch.where(mask, pooled, torch.full_like(pooled, float("nan")))
        # rho(0-vector) != 0 (bias), so zeroing absent non-reference cells is load-bearing.
        return pooled * mask

    def _build_pool(self, name: str):
        """One set pool, reading only the knobs it consumes from the resolved config."""
        return build_set_pool(
            name, in_dim=self.trace_dim, hidden_dim=self.hparams.set_pool_hidden,
            out_dim=self.hparams.set_pool_out, dropout=self.hparams.set_pool_dropout,
            agg=self.hparams.set_pool_agg, num_heads=self.hparams.set_pool_heads,
            num_inducing=self.hparams.set_pool_num_inducing, num_layers=self.hparams.set_pool_num_layers,
            layer_norm=self.hparams.set_pool_layer_norm, top_k=self.hparams.set_pool_top_k,
            side=self.hparams.set_pool_side, q=self.hparams.tail_exceedance_q,
        )

    def _project(self, H: torch.Tensor) -> torch.Tensor:
        """Per-trace projection, applied before pooling so it shrinks the pool rather than the head."""
        return H if self.trace_proj is None else self.trace_proj(H)

    def _encode_chunk(self, chunk_ids: list[str]) -> torch.Tensor:
        """Encode one trace chunk, duplicating a lone trace to size 2 then slicing back."""
        cached = self._cached_chunk_embeddings(chunk_ids)
        if cached is not None:
            return cached
        # A size-1 chunk makes BatchNorm encoders raise "Expected more than 1 value per channel". The
        # duplicate only satisfies that check (var=0 is harmless via eps) and non-BN encoders ignore it.
        if self.training and len(chunk_ids) == 1:
            dup = chunk_ids * 2
            return self._encode(self._collate_chunk(dup), dup)[:1]
        return self._encode(self._collate_chunk(chunk_ids), chunk_ids)

    def _encode_phi_chunk(self, chunk_ids: list[str], _rng_anchor: torch.Tensor, cell: str) -> torch.Tensor:
        """Chunk-checkpointing unit: collate -> encoder (direct) -> phi, returning ``(chunk, hidden)``.
        Recomputed in backward, so the wide batch and encoder output are never retained."""
        # Slice to 1 BEFORE phi so phi-dropout RNG consumption matches the non-checkpointed path, and
        # `_rng_anchor` exists only so the checkpoint stashes the CUDA RNG for that dropout replay.
        cached = self._cached_chunk_embeddings(chunk_ids)
        if cached is not None:
            h = cached
        elif self.training and len(chunk_ids) == 1:
            dup = chunk_ids * 2
            h = self._encode_direct(self._collate_chunk(dup), dup)[:1]
        else:
            h = self._encode_direct(self._collate_chunk(chunk_ids), chunk_ids)
        return self.set_pool[cell].phi_of(self._project(h))

    def _cached_chunk_embeddings(self, ids: list[str]) -> torch.Tensor | None:
        """Fast FD path: full embedding-cache hits never read or collate token payloads."""
        lookup = getattr(self.encoder, "cached_embeddings", None)
        if not self.freeze or lookup is None:
            return None
        t0 = time.perf_counter()
        cached = lookup(ids, device=self.device)
        self.stage_s["encode"] += time.perf_counter() - t0
        if cached is not None:
            self.stage_s["traces"] += len(ids)
        return cached

    def _collate_chunk(self, ids: list[str]):
        """Built here, not by the loader, so Lightning's batch transfer does not apply. ``augment``
        follows ``self.training``, so train augments and val/predict do not."""
        t0 = time.perf_counter()
        samples = self.ds.get_many(ids, augment=self.training)
        t1 = time.perf_counter()
        out = _batch_to_device(self.ds.collate(samples, dense_keep=self._dense_keep), self.device)
        self.stage_s["read"] += t1 - t0
        self.stage_s["collate"] += time.perf_counter() - t1
        self.stage_s["traces"] += len(ids)
        return out

    def _encode(self, batch, ids: list[str]) -> torch.Tensor:
        """Honours the frozen no-grad path. When training, gradient-checkpoints the encoder so a
        step's activation memory is bounded by ONE chunk (recomputed in backward), not all traces."""
        t0 = time.perf_counter()
        try:
            return self._encode_inner(batch, ids)
        finally:
            self.stage_s["encode"] += time.perf_counter() - t0

    def _encode_inner(self, batch, ids: list[str]) -> torch.Tensor:
        if self.freeze:
            with torch.no_grad():
                return self.encoder(batch, ids=ids)
        if torch.is_grad_enabled():
            # use_reentrant=False tolerates the non-tensor `ids` and inputs that do not require grad.
            # preserve_rng_state (default) makes the recompute replay the encoder's dropout mask.
            return checkpoint(lambda b: self.encoder(b, ids=ids), batch, use_reentrant=False)
        return self.encoder(batch, ids=ids)

    def _encode_direct(self, batch, ids: list[str]) -> torch.Tensor:
        """Encoder call WITHOUT the per-encoder checkpoint - used inside ``_encode_phi_chunk`` where the
        outer chunk-checkpoint already recomputes it (nesting would be redundant). Keeps the frozen
        no-grad path."""
        if self.freeze:
            with torch.no_grad():
                return self.encoder(batch, ids=ids)
        return self.encoder(batch, ids=ids)


def group_grad_norm(mod: nn.Module | None) -> float:
    """L2 over one submodule's populated gradients. 0.0 means no signal reached it, frozen or not."""
    if mod is None:
        return 0.0
    sq = [p.grad.detach().pow(2).sum() for p in mod.parameters() if p.grad is not None]
    return float(torch.stack(sq).sum().sqrt()) if sq else 0.0


def _batch_to_device(batch, device):
    """Move an encoder batch to ``device``, robust to the per-type collate output:
    graph/set -> PyG ``Batch`` (``.to``), vector -> Tensor (``.to``), language -> dict of tensors."""
    if hasattr(batch, "to"):
        return batch.to(device)
    if isinstance(batch, dict):
        return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}
    return batch


def _max_bag_size(split) -> int | None:
    """Largest per-cell bag in a split, or None when that split is not loaded."""
    if split is None or not getattr(split, "cell_tids", None):
        return None
    return max((len(t) for inst in split.cell_tids for t in inst.values()), default=0)
