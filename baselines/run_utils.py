from __future__ import annotations

import csv
import functools
import logging
import os
from dataclasses import asdict
from datetime import timedelta
from functools import lru_cache
from pathlib import Path

import lightning as L
import pandas as pd
import yaml
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.utilities.rank_zero import rank_zero_only
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy
from transformers import AutoConfig

from baselines.config import Config, local_results_dir
from iditarod.config import DEFAULT_DATA_ROOT
from iditarod.io import atomic_json_write

logger = logging.getLogger(__name__)


@lru_cache(maxsize=32)
def resolve_model(model_name: str) -> str:
    """Pass through local paths/HF IDs, retaining bare sentence-transformer names."""
    path = Path(model_name).expanduser()
    if path.is_dir():
        return str(path.resolve())
    if "://" in model_name:
        raise ValueError(
            "Models must be Hugging Face IDs or local directories, not remote URIs"
        )
    if "/" in model_name:
        return model_name
    # Compatibility with recipes using e.g. all-MiniLM-L6-v2 without its namespace.
    try:
        AutoConfig.from_pretrained(model_name)
        return model_name
    except OSError:
        prefixed = f"sentence-transformers/{model_name}"
        AutoConfig.from_pretrained(prefixed)
        return prefixed


def build_trainer(
    config: Config, callbacks: list[L.Callback], *, enable_checkpointing: bool | None = None,
) -> L.Trainer:
    """Use native local Lightning strategies, without an external trainer logger."""
    timeout = timedelta(seconds=config.trainer.dist_timeout_s)
    devices = config.trainer.devices
    single_device = (
        devices in (1, "1") or isinstance(devices, list) and len(devices) == 1
    )
    if single_device or config.trainer.strategy == "auto":
        strategy = "auto"
    elif config.trainer.strategy == "fsdp":
        strategy = L.pytorch.strategies.FSDPStrategy(
            auto_wrap_policy=functools.partial(
                size_based_auto_wrap_policy, min_num_params=1_000_000
            ),
            timeout=timeout,
        )
    elif config.trainer.strategy == "ddp":
        strategy = L.pytorch.strategies.DDPStrategy(
            find_unused_parameters=False, timeout=timeout
        )
    else:
        raise ValueError(f"Unknown trainer strategy: {config.trainer.strategy!r}")
    return L.Trainer(
        default_root_dir=local_results_dir(config),
        max_epochs=config.trainer.max_epochs,
        precision=config.trainer.precision,
        devices=devices,
        accelerator="auto",
        strategy=strategy,
        callbacks=callbacks + [LocalHistory(local_results_dir(config))],
        accumulate_grad_batches=config.trainer.accumulate_grad_batches,
        gradient_clip_val=config.trainer.gradient_clip_val,
        log_every_n_steps=config.trainer.log_every_n_steps,
        limit_val_batches=1.0 if config.trainer.enable_validation else 0,
        enable_checkpointing=(config.trainer.max_epochs > 0 if enable_checkpointing is None else enable_checkpointing),
        logger=False,
        deterministic="warn",
        sync_batchnorm=config.trainer.sync_batchnorm,
    )


class LocalHistory(L.Callback):
    """Append scalar metrics and optimizer learning rates to a rank-zero CSV."""

    def __init__(self, out_dir: Path):
        self.path = out_dir / "history.csv"
        self.initial_validation = False
        self._started_epoch = False

    def _write(
        self, trainer: L.Trainer, phase: str, *, epoch: int | None = None
    ) -> None:
        if trainer.sanity_checking:
            return
        # Lightning may lazily synchronize epoch metrics on access. Every rank
        # participates even though only rank zero writes the resulting rows.
        metrics = dict(trainer.callback_metrics)
        if not trainer.is_global_zero:
            return
        if epoch is None:
            epoch = -1 if self.initial_validation else trainer.current_epoch
        for i, optimizer in enumerate(trainer.optimizers):
            for j, group in enumerate(optimizer.param_groups):
                metrics[f"lr/{i}/{j}"] = group["lr"]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        needs_header = not self.path.exists() or self.path.stat().st_size == 0
        with self.path.open("a", newline="") as stream:
            writer = csv.writer(stream)
            if needs_header:
                writer.writerow(["phase", "epoch", "step", "metric", "value"])
            for name, value in sorted(metrics.items()):
                if hasattr(value, "numel") and value.numel() != 1:
                    continue
                writer.writerow([phase, epoch, trainer.global_step, name, float(value)])

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if (batch_idx + 1) % trainer.log_every_n_steps == 0:
            self._write(trainer, "train_step")

    def on_train_epoch_start(self, trainer, pl_module):
        # Callback epoch-end hooks precede module.on_train_epoch_end. Record
        # the completed snapshot here so task-computed training metrics are included.
        if self._started_epoch:
            self._write(trainer, "train", epoch=trainer.current_epoch - 1)
        self._started_epoch = True

    def on_train_epoch_end(self, trainer, pl_module):
        # This callback precedes rank-zero progress output and module cache
        # collectives, including epochs without a validation loop.
        _ = trainer.callback_metrics

    def on_train_end(self, trainer, pl_module):
        if self._started_epoch:
            self._write(trainer, "train", epoch=trainer.current_epoch - 1)

    def on_validation_end(self, trainer, pl_module):
        # This hook runs after module epoch metrics and checkpoint callbacks.
        self._write(trainer, "initial" if self.initial_validation else "validation")


def log_initial_metrics(model, datamodule, trainer: L.Trainer) -> None:
    """Measure the untrained validation baseline at epoch=-1, step=0."""
    history = next(c for c in trainer.callbacks if isinstance(c, LocalHistory))
    history.initial_validation = True
    try:
        trainer.validate(model, datamodule=datamodule)
    finally:
        history.initial_validation = False


def init_run(config: Config, is_resumed: bool = False) -> Path:
    """Resolve caller-local paths before DDP launch and save the exact config/seed."""
    out_dir = local_results_dir(config).resolve()
    config.output_dir = str(out_dir)
    config.data.data_root = str(
        Path(config.data.data_root or DEFAULT_DATA_ROOT).expanduser().resolve()
    )
    os.environ["IDITAROD_RUN_NAME"] = config.run_name
    os.environ["IDITAROD_RUN_PID"] = str(os.getpid())
    save_config(config, out_dir, resumed=is_resumed)
    return out_dir


@rank_zero_only
def save_config(config: Config, out_dir: Path, *, resumed: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    data = asdict(config)
    data["resumed"] = resumed
    with (out_dir / "config.yaml").open("w") as stream:
        yaml.safe_dump(data, stream, sort_keys=False)


@rank_zero_only
def save_checkpoint_info(
    trainer: L.Trainer, out_dir: Path, selected: str | None
) -> None:
    """Persist selection before prediction restores checkpoint callback state."""
    if not trainer.is_global_zero:
        return
    checkpoints = []
    for callback in trainer.callbacks:
        if isinstance(callback, ModelCheckpoint):
            score = callback.best_model_score
            checkpoints.append(
                {
                    "monitor": callback.monitor,
                    "mode": callback.mode,
                    "best_model_path": callback.best_model_path,
                    "best_model_score": float(score) if score is not None else None,
                    "last_model_path": callback.last_model_path,
                }
            )
    atomic_json_write(
        out_dir / "checkpoints.json",
        {
            "selected_checkpoint": selected,
            "epoch": trainer.current_epoch,
            "step": trainer.global_step,
            "checkpoints": checkpoints,
        },
    )


@rank_zero_only
def save_predictions(predictions_df: pd.DataFrame, out_dir: Path) -> None:
    predictions_df.to_csv(out_dir / "predictions.csv", index=False)


@rank_zero_only
def save_metrics(
    results_df: pd.DataFrame, out_dir: Path, *, filename: str = "metrics.csv"
) -> None:
    results_df.to_csv(out_dir / filename, index=False)
