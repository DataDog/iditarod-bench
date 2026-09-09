from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines.base_module import BaseLightningModule
from baselines.config import TraceEncoderConfig
from baselines.trace_encoder.data.factory import build_trace_dataset
from baselines.trace_encoder.models.factory import build_trace_encoder
from iditarod.intrinsic.data import probability_columns
from iditarod.intrinsic.eval import (
    ALL_METRICS,
    BINARY_METRICS,
    evaluate,
    evaluate_binary,
)


class IntrinsicClassifier(BaseLightningModule):
    """Encode one trace and classify it with an optional MLP head."""

    def __init__(
        self,
        task: str,
        classes: tuple[str, ...],
        trace_encoder: dict,
        cache_dir: str,
        embedding_cache_root: str | None = None,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.1,
        loss: str = "cross_entropy",
        class_weights: list[float] | None = None,
        metric_names: tuple[str, ...] | None = None,
        positive_label: str | None = None,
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
        monitor: str = "val/auprc_macro",
        monitor_mode: str = "max",
        **kwargs,
    ) -> None:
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
        if len(classes) < 2 or len(set(classes)) != len(classes):
            raise ValueError("classes must contain at least two unique labels")
        self.save_hyperparameters(logger=False)
        self.classes = tuple(classes)
        self.positive_label = positive_label
        if positive_label is not None and positive_label not in self.classes:
            raise ValueError(f"Unknown positive label: {positive_label!r}")
        if positive_label is not None and len(self.classes) != 2:
            raise ValueError("A positive label requires exactly two classes")
        default_metrics = BINARY_METRICS if positive_label else ALL_METRICS
        self.metric_names = tuple(metric_names or default_metrics)
        self._trace_encoder_cfg = TraceEncoderConfig(**trace_encoder)
        self.encoder = None
        self.head = None
        self.register_buffer("_class_weights", torch.empty(0), persistent=True)
        self._val_records: list[dict] = []
        self._predict_records: list[dict] = []
        self._last_predict_df: pd.DataFrame | None = None

    def configure_model(self) -> None:
        """Build the encoder and head once the fitted trace-store state exists."""
        if self.encoder is not None:
            return
        trace_dataset = build_trace_dataset(self._trace_encoder_cfg)
        trace_dataset.attach(Path(self.hparams.cache_dir))
        spec = trace_dataset.model_input_spec()
        self.encoder = build_trace_encoder(
            self._trace_encoder_cfg,
            spec,
            embedding_cache_root=self.hparams.embedding_cache_root,
        )
        self.head = self._build_head(self.encoder.output_dim)

        class_weights = self.hparams.class_weights
        datamodule = self.trainer.datamodule if self._trainer is not None else None
        if (
            datamodule is not None
            and getattr(datamodule, "class_weights", None) is not None
        ):
            class_weights = datamodule.class_weights
            self.hparams.class_weights = class_weights
        if class_weights is not None:
            self._class_weights = torch.tensor(class_weights, dtype=torch.float32)

    def forward(self, batch: dict) -> torch.Tensor:
        embeddings = self.encoder(batch["traces"], ids=batch["trace_ids"])
        return self.head(embeddings)

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        logits = self.forward(batch)
        loss = self._loss(logits, batch["labels"])
        self.log(
            "train/loss",
            loss,
            prog_bar=True,
            on_step=True,
            on_epoch=True,
            batch_size=len(batch["labels"]),
        )
        return loss

    def on_validation_epoch_start(self) -> None:
        self._val_records = []

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        logits = self.forward(batch)
        loss = self._loss(logits, batch["labels"])
        probabilities = torch.softmax(logits, dim=1).detach().cpu().tolist()
        self._val_records.extend(
            {
                "trace_id": trace_id,
                "label": int(label),
                "probabilities": probability,
            }
            for trace_id, label, probability in zip(
                batch["trace_ids"],
                batch["labels"].cpu().tolist(),
                probabilities,
            )
        )
        self.log(
            "val/loss",
            loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=len(batch["labels"]),
        )

    def on_validation_epoch_end(self) -> None:
        if self.trainer.sanity_checking:
            return
        records = self._gather_records(self._val_records, key="trace_id")
        if records:
            assert len(records) == len(self.trainer.val_dataloaders.dataset), (
                f"Intrinsic val gather: {len(records)} unique vs "
                f"{len(self.trainer.val_dataloaders.dataset)} samples"
            )
            results = self._evaluate_records(records)
            progress_bar_metric = "auprc" if self.positive_label else "auprc_macro"
            for metric in self.metric_names:
                self.log(
                    f"val/{metric}",
                    float(results.iloc[0][metric]),
                    prog_bar=metric == progress_bar_metric,
                    sync_dist=True,
                    batch_size=1,
                )
        self._flush_embedding_cache()

    def on_predict_epoch_start(self) -> None:
        self._predict_records = []

    def predict_step(self, batch: dict, batch_idx: int) -> None:
        probabilities = (
            torch.softmax(self.forward(batch), dim=1).detach().cpu().tolist()
        )
        self._predict_records.extend(
            {"trace_id": trace_id, "probabilities": probability}
            for trace_id, probability in zip(batch["trace_ids"], probabilities)
        )

    def on_predict_epoch_end(self) -> None:
        records = self._gather_records(self._predict_records, key="trace_id")
        assert len(records) == len(self.trainer.predict_dataloaders.dataset), (
            f"Intrinsic predict gather: {len(records)} unique vs "
            f"{len(self.trainer.predict_dataloaders.dataset)} samples"
        )
        self._last_predict_df = self._predictions_frame(records)
        self._flush_embedding_cache()

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self._trace_encoder_cfg.freeze and self.encoder is not None:
            self.encoder.eval()
        return self

    def _flush_embedding_cache(self) -> None:
        """Collectively persist pending frozen embeddings and reload the merged cache."""
        encoder = self.encoder
        if encoder is None or not hasattr(encoder, "has_pending_cache"):
            return
        has_local = encoder.has_pending_cache()
        if self.trainer.world_size > 1:
            flags = self.all_gather(torch.tensor(float(has_local), device=self.device))
            if float(flags.sum()) == 0.0:
                return
        elif not has_local:
            return

        cache_dir = encoder.cache_path()
        shard_dir = cache_dir / "_shards"
        encoder.save_cache_shard(shard_dir / f"rank_{self.trainer.global_rank}")
        if self.trainer.world_size > 1:
            self.trainer.strategy.barrier("intrinsic_embedding_cache_shards")
        if self.trainer.is_global_zero:
            encoder.merge_cache_shards(shard_dir, self.trainer.world_size)
        if self.trainer.world_size > 1:
            self.trainer.strategy.barrier("intrinsic_embedding_cache_merged")
        encoder.load_cache_from_disk(cache_dir / "embeddings")

    def _build_head(self, input_dim: int) -> nn.Sequential:
        hidden_dims = self.hparams.hidden_dims or []
        layers: list[nn.Module] = []
        previous_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(previous_dim, hidden_dim), nn.ReLU()])
            if self.hparams.dropout > 0:
                layers.append(nn.Dropout(self.hparams.dropout))
            previous_dim = hidden_dim
        layers.append(nn.Linear(previous_dim, len(self.classes)))
        return nn.Sequential(*layers)

    def _loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if self.hparams.loss == "cross_entropy":
            weights = None
        elif self.hparams.loss == "weighted_cross_entropy":
            if self._class_weights.numel() == 0:
                raise RuntimeError(
                    "weighted_cross_entropy requires training class weights"
                )
            weights = self._class_weights.to(device=logits.device, dtype=logits.dtype)
        else:
            raise ValueError(f"Unknown intrinsic loss: {self.hparams.loss!r}")
        return F.cross_entropy(logits, labels, weight=weights)

    def _evaluate_records(self, records: list[dict]) -> pd.DataFrame:
        predictions = self._predictions_frame(records)
        labels = pd.DataFrame(
            {
                "trace_id": [record["trace_id"] for record in records],
                "label": [self.classes[record["label"]] for record in records],
            }
        )
        if self.positive_label is None:
            return evaluate(predictions, labels, self.classes)
        return evaluate_binary(
            predictions,
            labels,
            self.classes,
            positive_label=self.positive_label,
        )

    def _predictions_frame(self, records: list[dict]) -> pd.DataFrame:
        predictions = pd.DataFrame(
            [record["probabilities"] for record in records],
            columns=probability_columns(self.classes),
        )
        predictions.insert(0, "trace_id", [record["trace_id"] for record in records])
        return predictions

    def _get_trainable_params(self):
        return [parameter for parameter in self.parameters() if parameter.requires_grad]
