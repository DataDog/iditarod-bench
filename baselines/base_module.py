"""Base Lightning module with shared optimizer, scheduler, and DDP utilities.

Task-specific modules (TR, FD) inherit from BaseLightningModule and only need to
implement the model architecture and task-specific training/validation steps.
Subclasses must call ``self.save_hyperparameters()`` in their ``__init__``.
"""

import logging

import lightning as L
import torch
import torch.distributed as dist
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    ReduceLROnPlateau,
    SequentialLR,
)


_logger = logging.getLogger(__name__)


def dedup_records_by_id(parts: list[list[dict] | None], key: str = "instance_id") -> list[dict]:
    """Flatten per-rank record lists, keeping the first occurrence of each ``key`` -> the unique
    global set. DistributedSampler padding repeats real samples, so the dropped duplicates ARE the
    padding (it never fabricates an unseen id), which makes dedup-by-id the exact un-padding."""
    seen: set = set()
    out: list[dict] = []
    for part in parts:
        for r in part or []:
            if r[key] not in seen:
                seen.add(r[key])
                out.append(r)
    return out


class BaseLightningModule(L.LightningModule):
    """Base module for baseline experiments.

    Declares all training-related hyperparameters explicitly so that the
    expected interface is self-documenting.  Values are read from
    ``self.hparams`` (populated by the subclass via ``save_hyperparameters``).

    Provides:

    * ``configure_optimizers`` — builds optimizer + scheduler from hparams.
    * ``_gather_and_trim`` — DDP all-gather with DistributedSampler padding trim.
    * ``_get_trainable_params`` — override to filter frozen params.
    """

    def __init__(
        self,
        # Optimizer
        optimizer: str = "adamw",
        lr: float = 1e-5,
        weight_decay: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.999,
        # Scheduler
        scheduler: str = "none",
        warmup_steps: int = 0,
        min_lr: float = 0.0,
        max_epochs: int = 10,
        factor: float = 0.1,
        plateau_patience: int = 10,
        monitor: str = "val/loss",
        monitor_mode: str = "min",
        **kwargs,
    ):
        # Parameters are declared here so that subclasses can forward them
        # through super().__init__() and then call save_hyperparameters(),
        # making them available via self.hparams for configure_optimizers().
        super().__init__()

    # ------------------------------------------------------------------
    # Optimizer + Scheduler
    # ------------------------------------------------------------------

    def configure_optimizers(self):
        params = list(self._get_trainable_params())
        n_params = sum(p.numel() for p in params if p.requires_grad)
        optimizer = self._build_optimizer(params)

        _logger.info(
            "Optimizer: %s (lr=%.1e, trainable params=%s)",
            self.hparams.optimizer, self.hparams.lr, f"{n_params:,}",
        )

        if self.hparams.scheduler == "none":
            return optimizer

        lr_config = self._build_lr_scheduler(optimizer)
        _logger.info("Scheduler: %s", self.hparams.scheduler)
        return {"optimizer": optimizer, "lr_scheduler": lr_config}

    def _get_trainable_params(self):
        """Return parameters to optimize. Override to filter (e.g., frozen encoders)."""
        return self.parameters()

    def _build_optimizer(self, params) -> torch.optim.Optimizer:
        hp = self.hparams
        betas = (hp.beta1, hp.beta2)

        if hp.optimizer == "adamw":
            return torch.optim.AdamW(params, lr=hp.lr, weight_decay=hp.weight_decay, betas=betas)
        if hp.optimizer == "adam":
            return torch.optim.Adam(params, lr=hp.lr, betas=betas)
        raise ValueError(f"Unknown optimizer: {hp.optimizer!r}")

    def _build_lr_scheduler(self, optimizer: torch.optim.Optimizer) -> dict:
        hp = self.hparams

        if hp.scheduler == "cosine":
            total_steps = self.trainer.estimated_stepping_batches
            sched = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=hp.min_lr)
            return {"scheduler": sched, "interval": "step"}

        if hp.scheduler == "linear":
            total_steps = self.trainer.estimated_stepping_batches
            end_factor = hp.min_lr / hp.lr if hp.lr > 0 else 0.0
            sched = LinearLR(optimizer, start_factor=1.0, end_factor=end_factor, total_iters=total_steps)
            return {"scheduler": sched, "interval": "step"}

        if hp.scheduler == "linear_warmup_cosine":
            total_steps = self.trainer.estimated_stepping_batches
            warmup = LinearLR(optimizer, start_factor=1e-2, total_iters=hp.warmup_steps)
            cosine = CosineAnnealingLR(
                optimizer, T_max=total_steps - hp.warmup_steps, eta_min=hp.min_lr,
            )
            sched = SequentialLR(optimizer, [warmup, cosine], milestones=[hp.warmup_steps])
            return {"scheduler": sched, "interval": "step"}

        if hp.scheduler == "linear_warmup_linear":
            # microsoft/Graphormer convention: polynomial_decay power=1 + linear warmup.
            total_steps = self.trainer.estimated_stepping_batches
            end_factor = hp.min_lr / hp.lr if hp.lr > 0 else 0.0
            warmup = LinearLR(optimizer, start_factor=1e-2, total_iters=hp.warmup_steps)
            decay = LinearLR(
                optimizer, start_factor=1.0, end_factor=end_factor,
                total_iters=total_steps - hp.warmup_steps,
            )
            sched = SequentialLR(optimizer, [warmup, decay], milestones=[hp.warmup_steps])
            return {"scheduler": sched, "interval": "step"}

        if hp.scheduler == "reduce_on_plateau":
            sched = ReduceLROnPlateau(
                optimizer, mode=hp.monitor_mode, factor=hp.factor, patience=hp.plateau_patience,
            )
            return {"scheduler": sched, "monitor": hp.monitor}

        raise ValueError(f"Unknown scheduler: {hp.scheduler!r}")

    # ------------------------------------------------------------------
    # Training hooks
    # ------------------------------------------------------------------

    def on_before_optimizer_step(self, optimizer):
        total_norm = torch.nn.utils.clip_grad_norm_(
            self._get_trainable_params(), max_norm=float("inf"),
        )
        self.log("train/grad_norm", total_norm, on_step=True, on_epoch=True, sync_dist=True)

    def on_train_epoch_end(self):
        self.log("epoch_idx", self.current_epoch, on_step=False, on_epoch=True, sync_dist=True)

    # ------------------------------------------------------------------
    # DDP utilities
    # ------------------------------------------------------------------

    def _gather_and_trim(self, local_tensor: torch.Tensor, expected_n: int) -> torch.Tensor:
        """All-gather across DDP ranks and trim DistributedSampler padding.

        Returns the local tensor unchanged in single-device mode.

        Uses raw ``torch.distributed.all_gather`` with explicit size
        synchronisation instead of Lightning's ``self.all_gather``, which
        deadlocks when ranks have different local counts (common with
        DistributedSampler padding).
        """
        if self.trainer.world_size <= 1:
            return local_tensor

        device = self.device
        local_tensor = local_tensor.to(device)
        world = self.trainer.world_size

        local_n = torch.tensor([local_tensor.shape[0]], device=device)
        all_sizes = [torch.zeros(1, dtype=torch.long, device=device) for _ in range(world)]
        dist.all_gather(all_sizes, local_n)
        max_n = int(max(s.item() for s in all_sizes))

        padded = torch.zeros(max_n, dtype=local_tensor.dtype, device=device)
        padded[: local_tensor.shape[0]] = local_tensor

        gathered = [torch.zeros(max_n, dtype=local_tensor.dtype, device=device) for _ in range(world)]
        dist.all_gather(gathered, padded)

        return torch.stack(gathered).T.reshape(-1)[:expected_n]

    def _gather_records(self, records: list[dict], key: str = "instance_id") -> list[dict]:
        """All-gather per-rank record dicts (via ``all_gather_object``) and dedup by ``key`` -> the
        unique global set; passthrough on a single device. For DDP eval/predict where each sample
        must be scored once. Prefer this over ``_gather_and_trim`` when the records carry a unique id
        (no round-robin/``expected_n`` bookkeeping needed - padding duplicates dedup away)."""
        if self.trainer.world_size <= 1:
            return records
        parts: list[list[dict] | None] = [None] * self.trainer.world_size
        dist.all_gather_object(parts, records)
        return dedup_records_by_id(parts, key)
