import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines.base_module import BaseLightningModule
from baselines.fd.data.datamodule import MODALITIES
from baselines.fd.data.splits import CELLS
from baselines.fd.models.gather_eval import FDGatherEvalMixin
from baselines.fd.models.time_series_module import FDTimeSeriesModule
from baselines.fd.models.trace_module import TRACE_GRAD_GROUPS, FDTraceModule, group_grad_norm


class FDClassifier(FDGatherEvalMixin, BaseLightningModule):
    """Fuses the trace and time-series modules into one MLP head. A modality
    that is not asked for simply has no module, which is how the single-modality ablations run.
    Owns the Lightning lifecycle: deferred build, steps, DDP-correct gather.
    """

    def __init__(
        self,
        trace_encoder: dict,
        cache_dir: str,
        modality: str = "trace_time_series",
        feature_dim: int = 0,
        n_scalars: int = 0,
        input_norm: bool = True,
        trace_branch_l1: float = 0.0,   # proximal L1 over the trace branch: the head's trace columns AND the
                                        # branch weight matrices, at one strength. Head-only regrows between
                                        # optimizer steps once the encoder still feeds it, so both or neither.
        trace_branch_l2: float = 0.0,   # explicit lambda/2 * ||W||^2 over the exact same trace weights as L1.
        trace_block_noise: bool = False,  # replace the emitted trace block with fixed per-instance noise
        time_series_norm: str | None = None,   # None -> batchnorm if input_norm else none, else "standard"|"layernorm"|"batchnorm"|"none". "standard" = fixed train StandardScaler, batch-independent, so mini-batch runs avoid noisy BN stats.
        trace_norm: str = "none",         # norm on the pooled trace embedding before the head: "none"|"batchnorm"|"layernorm".
        trace_proj_dim: int | None = None,  # if set, a SHARED Linear(encoder.output_dim -> trace_proj_dim) applied PER TRACE, before pooling. Rebalances trace-dim (e.g. STV 3x256=768) vs the small time-series block, and shrinks the pool rather than the head. None = no projector.
        trace_chunk_size: int = 4096,
        chunk_checkpointing: bool = False,
        set_pool: str = "deepset",
        set_pool_hidden: int = 256,
        set_pool_out: int = 256,
        set_pool_dropout: float = 0.1,
        set_pool_agg: str = "mean",
        set_pool_heads: int = 4,
        set_pool_num_inducing: int = 32,
        set_pool_num_layers: int = 2,
        set_pool_layer_norm: bool = True,
        set_pool_top_k: int | None = None,
        set_pool_side: str = "upper",
        set_pool_reference: str | None = None,  # override the pool for the reference cell only. None = same as set_pool.
        log_grad_norms: bool = False,
        trace_cross_cell: str = "concat",
        tail_exceedance_q: float | list | None = None,   # one level, or several
        tail_exceedance_tau: float = 0.0,
        tail_exceedance_level_agg: str = "concat",   # concat | mean | max over several levels
        tail_exceedance_side: str | list | None = None,   # per level, ">" or "<". None = all ">"
        cells: tuple[str, ...] = CELLS,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.1,
        loss: str = "bce",
        pos_weight: float | None = None,
        batch_size: int = 32,
        optimizer: str = "adamw",
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.999,
        scheduler: str = "none",
        warmup_steps: int = 0,
        min_lr: float = 0.0,
        max_epochs: int = 50,
        factor: float = 0.1,
        plateau_patience: int = 10,
        monitor: str = "val/auprc",
        monitor_mode: str = "max",
        **kwargs,
    ):
        super().__init__(
            optimizer=optimizer, lr=lr, weight_decay=weight_decay, beta1=beta1, beta2=beta2,
            scheduler=scheduler, warmup_steps=warmup_steps, min_lr=min_lr, max_epochs=max_epochs,
            factor=factor, plateau_patience=plateau_patience, monitor=monitor, monitor_mode=monitor_mode,
            **kwargs,
        )
        self.save_hyperparameters(logger=False)
        if modality not in MODALITIES:
            raise ValueError(f"Unknown modality {modality!r}; expected one of {MODALITIES}")
        self._validate_trace_branch_penalties(modality)
        self.cells = tuple(cells)
        self._pos_weight = pos_weight
        # The modules exist from here but empty: layers and head are built in configure_model(), because
        # the widths and pos_weight need prepare_data's fitted cache (rank 0 + barrier, so no race).
        self.trace = None if modality == "time_series" else FDTraceModule(self.hparams, self.cells)
        self.time_series = None if modality == "trace" else FDTimeSeriesModule(self.hparams, self.cells)
        self.head = None
        self._val_accum: dict[str, list] = {}
        self._predict_accum: dict[str, list] = {}
        # Per-predict gathered and deduped predictions, the full set on every rank. Read by the launcher
        # right after each trainer.predict(). None until the first predict epoch ends.
        self._last_predict_df: pd.DataFrame | None = None

    def _validate_trace_branch_penalties(self, modality: str) -> None:
        l1 = float(self.hparams.trace_branch_l1)
        l2 = float(self.hparams.trace_branch_l2)
        if l1 < 0.0 or l2 < 0.0:
            raise ValueError(f"trace branch penalties must be non-negative, got l1={l1}, l2={l2}")
        if l1 > 0.0 and l2 > 0.0:
            raise ValueError("trace_branch_l1 and trace_branch_l2 cannot both be positive")
        if l2 > 0.0 and modality == "time_series":
            raise ValueError("trace_branch_l2 requires a trace modality")

    def configure_model(self) -> None:
        """Deferred build (Lightning calls this after prepare_data + setup, on every rank): resolve
        from the datamodule what only it knows, then build the modules and the head. Build-once
        (idempotent across fit/validate/predict and checkpoint restore)."""
        if self.head is not None:
            return
        dm = self.trainer.datamodule if self._trainer is not None else None
        if dm is not None:
            if getattr(dm, "feature_dim", None) is not None:
                self.hparams.feature_dim = dm.feature_dim
            if getattr(dm, "n_scalars", None) is not None:
                self.hparams.n_scalars = dm.n_scalars
        pos_weight = self._pos_weight
        if dm is not None and getattr(dm, "pos_weight", None) is not None:
            pos_weight = dm.pos_weight  # train-class imbalance (computed in dm.setup)
        spec: dict = {}
        emb_root = None
        if self.trace is not None:
            self.trace.attach_store()
            spec = self.trace.ds.model_input_spec()
            # FD-global embedding-cache paths for a frozen language encoder: embed once, persist locally,
            # share across subtasks with the same source. Ignored by graph/set/vector.
            if dm is not None and hasattr(dm, "_embedding_cache_root"):
                emb_root = str(dm._embedding_cache_root())
            self.trace.resolve_top_k(dm)
            # Persist the resolved (dm-computed) pos_weight into hparams so it survives checkpointing -
            # a standalone load_from_checkpoint (no trainer/datamodule) then rebuilds the loss correctly.
            self.hparams.pos_weight = pos_weight
        self._build_layers(spec, pos_weight, emb_root)
        # Fixed StandardScaler for the time-series block, fit on dm.time_series_dm.train_set. Skipped
        # when resuming, because the checkpoint restored the buffers.
        if self.time_series is not None and dm is not None and self.time_series.needs_scaler_fit():
            self.time_series.fit_scaler(dm.time_series_dm.train_set)

    def on_before_zero_grad(self, optimizer) -> None:
        """Proximal soft-threshold, which is what makes an L1 give EXACT zeros rather than small weights.

        Reaches the head's trace columns and the branch's weight matrices at one strength. Biases and
        1-D norm gains are spared, as in any standard lasso. The time-series columns are never touched,
        so at a large strength the fused model nests the time-series baseline instead of degrading past it.
        """
        super().on_before_zero_grad(optimizer)
        lam = float(getattr(self.hparams, "trace_branch_l1", 0.0) or 0.0)
        if lam <= 0.0 or self.trace is None or self.head is None:
            return
        thresh = optimizer.param_groups[0]["lr"] * lam
        soft = lambda d: d.copy_(torch.sign(d) * (d.abs() - thresh).clamp_min(0.0))
        # .data throughout: an in-place write on a parameter bumps its version counter and breaks any
        # backward still holding it under gradient accumulation.
        soft(self.head[0].weight.data[:, : self.trace.output_dim])
        for prm in self.trace.parameters():
            if prm.requires_grad and prm.dim() >= 2:
                soft(prm.data)

    def on_train_epoch_start(self) -> None:
        """Per-epoch state of the two blocks. Logged HERE, not inside the proximal step, where the
        sparsity is 1.0 by construction and says nothing about what the weights do between steps."""
        super().on_train_epoch_start()
        if self.head is None or self.trace is None:
            return
        w = self.head[0].weight.detach()
        n_t = self.trace.output_dim
        self.log("w/trace_norm", w[:, :n_t].norm(), on_epoch=True, on_step=False, batch_size=1)
        self.log("w/time_series_norm", w[:, n_t:].norm(), on_epoch=True, on_step=False, batch_size=1)
        self.log("w/trace_zero_frac", (w[:, :n_t] == 0.0).float().mean(),
                 on_epoch=True, on_step=False, batch_size=1)

    def forward(self, batch: dict) -> torch.Tensor:
        """Concatenate whichever modality blocks this run has, then one MLP head to a single logit."""
        parts = [module(batch) for module in (self.trace, self.time_series) if module is not None]
        out = self.head(torch.cat(parts, dim=1)).squeeze(-1)
        self._log_stage_times()
        return self._add_fup_term(out)

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        logits = self.forward(batch)
        data_loss = self._loss(logits, batch["labels"].to(logits.dtype))
        penalty = self._trace_branch_l2_penalty()
        objective = data_loss + penalty
        self._accumulate_train(logits, batch)  # train-set metrics (overfitting diagnostic)
        batch_size = self._bs(batch)
        self.log("train/loss", data_loss, prog_bar=True, on_epoch=True, on_step=True, batch_size=batch_size)
        if float(self.hparams.trace_branch_l2) > 0.0:
            self.log("train/trace_l2_penalty", penalty, on_epoch=True, on_step=True, batch_size=batch_size)
            self.log("train/objective", objective, on_epoch=True, on_step=True, batch_size=batch_size)
        return objective

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        logits = self.forward(batch)
        loss = self._loss(logits, batch["labels"].to(logits.dtype))
        self.log("val/loss", loss, on_epoch=True, on_step=False, sync_dist=True, batch_size=self._bs(batch))
        self._val_accum["scores"].extend(torch.sigmoid(logits).detach().cpu().tolist())
        self._val_accum["labels"].extend(batch["labels"].cpu().tolist())
        self._val_accum["instance_ids"].extend(batch["instance_ids"])

    def predict_step(self, batch: dict, batch_idx: int) -> None:
        # Accumulate (rather than return) so the shared mixin's on_predict_epoch_end can all-gather
        # across ranks inside the predict loop (process group alive), not a launcher-side gather.
        scores = torch.sigmoid(self.forward(batch))
        self._predict_accum["instance_ids"].extend(batch["instance_ids"])
        self._predict_accum["scores"].extend(scores.detach().cpu().tolist())

    def on_train_epoch_end(self) -> None:
        super().on_train_epoch_end()  # base logs epoch_idx - don't drop it
        # Persist a frozen language encoder's embedding cache once its train and val traces are embedded
        # (this hook fires after the epoch's validation). No-op once cached, or for encoders with none.
        self._flush_embedding_caches()

    def on_before_optimizer_step(self, optimizer) -> None:
        """The global norm, plus a per-stage breakdown when asked for."""
        super().on_before_optimizer_step(optimizer)
        if not self.hparams.log_grad_norms:
            return
        norms = self.trace.grad_norms() if self.trace is not None else dict.fromkeys(TRACE_GRAD_GROUPS, 0.0)
        norms["head"] = group_grad_norm(self.head)
        for name, value in norms.items():
            self.log(f"grad_norm/{name}", value, on_step=True, on_epoch=True, sync_dist=True)

    def _build_layers(
        self, spec: dict, pos_weight: float | None,
        embedding_cache_root: str | None = None,
    ) -> None:
        """Build the modality's modules from the fitted ``spec``, then a head over their concatenated
        widths. Split out of configure_model so it is unit-testable without a trainer or a cache."""
        self._pos_weight = pos_weight
        dim = 0
        if self.trace is not None:
            self.trace.build(spec, embedding_cache_root)
            dim += self.trace.output_dim
        if self.time_series is not None:
            self.time_series.build()
            dim += self.time_series.output_dim
        self.head = self._build_head(dim)

    def _trace_branch_l2_penalty(self) -> torch.Tensor:
        """Return explicit L2 regularization over the same matrices targeted by proximal L1."""
        lam = float(self.hparams.trace_branch_l2)
        if lam <= 0.0 or self.trace is None or self.head is None:
            return next(self.parameters()).new_zeros(())

        squared_norm = self.head[0].weight[:, : self.trace.output_dim].square().sum()
        squared_norm = squared_norm + sum(
            parameter.square().sum()
            for parameter in self.trace.parameters()
            if parameter.requires_grad and parameter.dim() >= 2
        )
        return 0.5 * lam * squared_norm

    def _add_fup_term(self, out: torch.Tensor) -> torch.Tensor:
        """DDP guard: a rank whose cells are all empty never calls the encoder/projector/set pool, so
        their params get no gradient and the all-reduce hangs. A 0-valued term keeps them in the graph."""
        if self.training and self.trace is not None:
            params = self.trace.uncalled_params()
            if params:
                out = out + 0.0 * sum(p.sum() for p in params).to(out.dtype)
        return out

    def _flush_embedding_caches(self) -> None:
        """Overrides the mixin's no-op: the trace module owns the encoder, this owns the collectives."""
        if self.trace is not None:
            self.trace.flush_embedding_caches(self)

    def _log_stage_times(self) -> None:
        """Per-forward breakdown of the trace path, so a slow epoch is attributable rather than guessed."""
        if self.trace is None:
            return
        s = self.trace.stage_s
        total = s["read"] + s["collate"] + s["encode"] + s["cross_cell"]
        s["n"] = s.get("n", 0) + 1
        # Periodically even when fast: a purely duration-gated line goes silent exactly when the path
        # gets cheap, which is when you most want to confirm where the time went.
        if total >= 0.5 or s["n"] % 25 == 1:
            print(
                f"trace fwd {total:.1f}s over {int(s['traces'])} traces: read={s['read']:.1f}s "
                f"collate={s['collate']:.1f}s encode={s['encode']:.1f}s cross_cell={s['cross_cell']:.1f}s",
                flush=True,
            )
        s.update({k: 0.0 for k in ("read", "collate", "encode", "cross_cell")})
        s["traces"] = 0

    def _loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        pos_weight = None
        if self.hparams.loss == "weighted_bce" and self._pos_weight is not None:
            pos_weight = torch.tensor(self._pos_weight, device=logits.device)
        elif self.hparams.loss not in ("bce", "weighted_bce"):
            raise ValueError(f"Unknown loss: {self.hparams.loss!r}")
        return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)

    def _build_head(
        self, input_dim: int, hidden_dims: list[int] | None = None, dropout: float | None = None,
    ) -> nn.Module:
        dims = (hidden_dims if hidden_dims is not None else self.hparams.hidden_dims) or []
        p = dropout if dropout is not None else self.hparams.dropout
        layers: list[nn.Module] = []
        prev = input_dim
        for d in dims:
            layers += [nn.Linear(prev, d), nn.ReLU()]
            if p > 0:
                layers.append(nn.Dropout(p))
            prev = d
        layers.append(nn.Linear(prev, 1))
        return nn.Sequential(*layers)

    def _get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]

    @staticmethod
    def _bs(batch: dict) -> int:
        return len(batch["labels"])

    def log(self, name, value, batch_size=None, **kwargs):
        if batch_size is None:
            batch_size = self.hparams.batch_size
        super().log(name, value, batch_size=batch_size, **kwargs)
