import logging
import shutil
from pathlib import Path

import lightning as L
import pandas as pd
import torch
from lightning.pytorch.callbacks import BasePredictionWriter


logger = logging.getLogger(__name__)


class TRPredictionWriter(BasePredictionWriter):
    """Write (query_id, trace_id, score) CSV after predict.

    IDs are captured from each batch via on_predict_batch_end, so
    predict_step only needs to return the score tensor.
    """

    def __init__(self, output_dir: str | Path):
        super().__init__(write_interval="epoch")
        self.output_dir = Path(output_dir)
        self.output_path: Path | None = None
        self._batch_query_ids: list[str] = []
        self._batch_trace_ids: list[str] = []

    def on_predict_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0,
    ) -> None:
        self._batch_query_ids.extend(batch.query_ids)
        self._batch_trace_ids.extend(batch.trace_ids)

    def write_on_epoch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        predictions: list[list[torch.Tensor]],
        batch_indices: list[list[list[int]]],
    ) -> None:
        flat = [p.unsqueeze(0) if p.dim() == 0 else p for batch_preds in predictions for p in batch_preds]
        scores = torch.cat(flat)
        flat_indices = [i for dl in batch_indices for batch in dl for i in batch]

        # All ranks share the same output_dir because IDITAROD_RUN_NAME is set by the
        # launcher process and inherited by DDP workers (see main.py).
        shard_dir = self.output_dir / "_predict_shards"
        shard_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"scores": scores.cpu(), "indices": flat_indices,
             "query_ids": self._batch_query_ids, "trace_ids": self._batch_trace_ids},
            shard_dir / f"rank_{trainer.global_rank}.pt",
        )
        self._batch_query_ids.clear()
        self._batch_trace_ids.clear()

        trainer.strategy.barrier("predict_shards_written")

        if not trainer.is_global_zero:
            return

        logger.info("Merging prediction shards from %s", shard_dir)

        merged_scores, merged_indices, merged_qids, merged_tids = [], [], [], []
        for r in range(trainer.world_size):
            data = torch.load(shard_dir / f"rank_{r}.pt", weights_only=False)
            merged_scores.append(data["scores"])
            merged_indices.extend(data["indices"])
            merged_qids.extend(data["query_ids"])
            merged_tids.extend(data["trace_ids"])

        scores = torch.cat(merged_scores)
        n_real = len(trainer.predict_dataloaders.dataset)

        df = pd.DataFrame({
            "query_id": merged_qids,
            "trace_id": merged_tids,
            "score": scores.tolist(),
        })
        # DistributedSampler pads by duplicating low-index samples;
        # drop those duplicates instead of argsort+truncate which would
        # discard legitimate high-index samples.
        df = df.drop_duplicates(subset=["query_id", "trace_id"])

        assert len(df) == n_real, (
            f"Score/dataset mismatch: {len(df)} scores vs {n_real} samples"
        )

        self.output_path = self.output_dir / "predictions.csv"
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.output_path, index=False)
        logger.info("Predictions written (%d rows) -> %s", len(df), self.output_path)

        shutil.rmtree(shard_dir, ignore_errors=True)
