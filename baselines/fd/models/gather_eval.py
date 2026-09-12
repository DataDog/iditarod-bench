import pandas as pd
import torch

from iditarod.fd.eval import ALL_METRICS, evaluate


class FDGatherEvalMixin:
    """DDP-correct val/predict hooks shared by the FD classifiers. Each rank accumulates per-instance
    rows, then these hooks all-gather and dedup by instance_id so every rank holds the full set.
    Passthrough on one device.
    """

    def _flush_embedding_caches(self) -> None:
        pass  # overridden by classifiers with a frozen-encoder embedding cache (trace / trace+time-series)

    # The train metrics below are an ONLINE diagnostic (train mode, dropout on, pre-optimizer update), so
    # they UNDERstate the train-vs-val gap: train >> val confirms overfitting, train ~= val is INCONCLUSIVE.
    def on_train_epoch_start(self) -> None:
        self._train_accum = {"scores": [], "labels": [], "instance_ids": []}

    def _accumulate_train(self, logits: torch.Tensor, batch: dict) -> None:
        self._train_accum["scores"].extend(torch.sigmoid(logits).detach().cpu().tolist())
        self._train_accum["labels"].extend(batch["labels"].cpu().tolist())
        self._train_accum["instance_ids"].extend(batch["instance_ids"])

    def on_train_epoch_end(self) -> None:
        self._log_train_metrics()
        super().on_train_epoch_end()  # BaseLightningModule logs epoch_idx

    def _log_train_metrics(self) -> None:
        acc = getattr(self, "_train_accum", None)
        if not acc or not acc["scores"]:
            return
        # Same DDP gather and dedup as val, so DistributedSampler padding is deduped away. No count
        # assert here, unlike val: the shuffled train loader is a diagnostic, not correctness-critical.
        records = self._gather_records([
            {"instance_id": i, "score": s, "label": l}
            for i, s, l in zip(acc["instance_ids"], acc["scores"], acc["labels"])
        ])
        if not records:
            return
        preds = pd.DataFrame([{"instance_id": r["instance_id"], "score": r["score"]} for r in records])
        labels = pd.DataFrame([{"instance_id": r["instance_id"], "label": r["label"]} for r in records])
        results = evaluate(preds, labels)  # threshold tuned on train for the threshold-dependent metrics
        for m in ALL_METRICS:
            if m in results.columns:
                self.log(f"train/{m}", float(results.iloc[0][m]), sync_dist=True, batch_size=1)

    def on_validation_epoch_start(self) -> None:
        self._val_accum = {"scores": [], "labels": [], "instance_ids": []}

    def on_validation_epoch_end(self) -> None:
        # sanity_checking is rank-consistent (unlike "is my accumulator empty?"), so early-returning on
        # it cannot desync the collective gather below into a deadlock during the 2-step sanity pass.
        if self.trainer.sanity_checking:
            return
        # DDP: each rank holds ~1/world of val, so gather + dedup by instance_id and every rank computes
        # the metric on the full set (else AUPRC etc. are scored on a shard). No-op on a single device.
        records = self._gather_records([
            {"instance_id": i, "score": s, "label": l}
            for i, s, l in zip(
                self._val_accum["instance_ids"], self._val_accum["scores"], self._val_accum["labels"]
            )
        ])
        if not records:
            return
        assert len(records) == len(self.trainer.val_dataloaders.dataset), (
            f"FD val gather: {len(records)} unique vs {len(self.trainer.val_dataloaders.dataset)} samples"
        )
        preds = pd.DataFrame([{"instance_id": r["instance_id"], "score": r["score"]} for r in records])
        labels = pd.DataFrame([{"instance_id": r["instance_id"], "label": r["label"]} for r in records])
        results = evaluate(preds, labels)  # threshold tuned on val for the threshold-dependent metrics
        for m in ALL_METRICS:
            if m in results.columns:
                self.log(f"val/{m}", float(results.iloc[0][m]), prog_bar=(m == "auprc"), sync_dist=True, batch_size=1)

    def on_predict_epoch_start(self) -> None:
        self._predict_accum = {"instance_ids": [], "scores": []}

    def on_predict_epoch_end(self) -> None:
        # Persist a frozen encoder's just-embedded test traces (no-op for time-series / cached encoders).
        self._flush_embedding_caches()
        # DDP: gather + dedup by instance_id so every rank holds the full prediction set (padding
        # duplicates dedup away). No-op on a single device. train.py:_result reads _last_predict_df.
        records = self._gather_records([
            {"instance_id": i, "score": s}
            for i, s in zip(self._predict_accum["instance_ids"], self._predict_accum["scores"])
        ])
        assert len(records) == len(self.trainer.predict_dataloaders.dataset), (
            f"FD predict gather: {len(records)} unique vs {len(self.trainer.predict_dataloaders.dataset)} samples"
        )
        self._last_predict_df = pd.DataFrame(records, columns=["instance_id", "score"])
