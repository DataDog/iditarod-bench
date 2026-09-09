"""Trace Retrieval (TR) runner: load data, train/predict, evaluate, persist.

Invoked by the task-agnostic orchestrator in ``baselines/__main__.py``. Seeding is
handled there before this runs.
"""
import copy
import gc
import logging
import math
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import lightning as L
import pandas as pd
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

from baselines.tr.callbacks import TRPredictionWriter
from baselines.config import Config
from baselines.run_utils import build_trainer, init_run, log_initial_metrics, save_checkpoint_info, save_metrics, save_predictions
from baselines.tr.datamodule import CANONICAL_MAX_PAIRS_PER_QUERY, TRDataModule
from baselines.tr.dual_encoder import TRDualEncoder
from baselines.trace_encoder.data.factory import build_trace_dataset
from iditarod.io import atomic_json_write
from baselines.tr.naive import bm25_predict, random_predict
from iditarod.tr.data import load_tr_data
from iditarod.tr.eval import evaluate, print_results

logger = logging.getLogger(__name__)

NAIVE_BASELINES: dict[str, Callable[[Config, dict[str, pd.DataFrame]], pd.DataFrame]] = {
    "random": lambda config, data: random_predict(data["test_qrels"], seed=config.seed),
    "bm25": lambda config, data: bm25_predict(data["traces"], data["queries"], data["test_qrels"]),
}


def run(
    config: Config,
    ckpt_path: str | None = None,
) -> dict[str, float]:
    """TR entry point: load data, predict (naive or Lightning), evaluate, persist."""
    if ckpt_path is not None and config.trainer.projection_only_after_epochs is not None:
        raise ValueError("Resuming a two-stage TR run is not supported")
    is_resumed = ckpt_path is not None
    out_dir = init_run(config, is_resumed)

    naive_fn = NAIVE_BASELINES.get(config.model.architecture)
    if naive_fn is not None:
        logger.info("Loading data (B=%d, v%s)…", config.B, config.data.version)
        data = load_tr_data(config.B, version=config.data.version, data_root=config.data.data_root, download=config.data.download)
        logger.info("Running naive baseline: %s", config.model.architecture)
        predictions_df = naive_fn(config, data)
        save_predictions(predictions_df, out_dir)
        test_qrels = data["test_qrels"]
        queries = data["queries"]
    else:
        logger.info(
            "Running Lightning training: %s (%s, %d epochs)",
            config.model.architecture,
            config.trace_encoder.encoder_type,
            config.trainer.max_epochs,
        )
        predictions_df, datamodule = _run_lightning(config, out_dir, ckpt_path)
        test_qrels = datamodule.test_qrels_df
        queries = datamodule.queries_df

    # In DDP, non-zero ranks get None predictions — only rank 0 evaluates/saves
    if predictions_df is None:
        return {}

    logger.info("Evaluating on test set…")
    results_df = evaluate(predictions_df, test_qrels, queries)
    print_results(results_df, baseline_name=config.experiment_name)

    save_metrics(results_df, out_dir)
    all_metrics = results_df.iloc[0].drop(["taxonomy", "n_queries", "n_binary_queries"]).to_dict()
    logger.info("Results saved -> %s", out_dir)
    return all_metrics


# =============================================================================
# Lightning training
# =============================================================================

def _build_datamodule(config: Config) -> TRDataModule:
    return TRDataModule(
        B=config.B,
        trace_dataset=build_trace_dataset(config.trace_encoder),
        query_model_name=config.model.query_model_name or config.trace_encoder.model_name,
        batch_size=config.trainer.batch_size,
        seed=config.seed,
        dataset_mode="pairwise" if config.model.loss == "margin_ranking" else "pointwise",
        max_train_chunks_per_trace=config.trace_encoder.max_train_chunks_per_trace,
        **asdict(config.data),
    )


def _build_model(config: Config, datamodule: TRDataModule) -> TRDualEncoder:
    gnn_kwargs: dict = {}
    set_kwargs: dict = {}
    if config.trace_encoder.encoder_type == "graph":
        gnn_kwargs = {
            "gnn_hidden_dim": config.trace_encoder.gnn_hidden_dim,
            "gnn_output_dim": config.trace_encoder.gnn_output_dim,
            "gnn_num_layers": config.trace_encoder.gnn_num_layers,
            "gnn_dropout": config.trace_encoder.gnn_dropout,
            "gnn_extra_args": config.trace_encoder.gnn_extra_args,
            "use_vn": config.trace_encoder.use_vn,
            "pooling": config.trace_encoder.pooling,
        }
    elif config.trace_encoder.encoder_type == "set":
        set_kwargs = {
            "set_hidden_dim": config.trace_encoder.hidden_dim,
            "set_output_dim": config.trace_encoder.output_dim,
            "set_dropout": config.trace_encoder.dropout,
            "phi_num_layers": config.trace_encoder.phi_num_layers,
            "rho_num_layers": config.trace_encoder.rho_num_layers,
            "aggregation": config.trace_encoder.aggregation,
            "num_isab_layers": config.trace_encoder.num_isab_layers,
            "num_heads": config.trace_encoder.num_heads,
            "num_inducing_points": config.trace_encoder.num_inducing_points,
            "layer_norm": config.trace_encoder.layer_norm,
        }

    return TRDualEncoder(
        encoder_type=config.trace_encoder.encoder_type,
        trace_encoder_model_name=config.trace_encoder.model_name,
        dm_cache_dir=str(datamodule._local_cache_dir()),
        embedding_cache_root=str(datamodule._embedding_cache_root()),
        token_pool=config.trace_encoder.token_pool,
        freeze=config.trace_encoder.freeze,
        use_lora=config.trace_encoder.use_lora,
        gradient_checkpointing=config.trace_encoder.gradient_checkpointing,
        max_forward_batch=config.trace_encoder.max_forward_batch,
        attn_implementation=config.trace_encoder.attn_implementation,
        use_embedding_cache=config.trace_encoder.use_embedding_cache,
        force_rebuild_embedding_cache=config.trace_encoder.force_rebuild_embedding_cache,
        chunking=config.trace_encoder.chunking,
        chunk_size=config.trace_encoder.chunk_size,
        overlap=config.trace_encoder.overlap,
        shared_weights=config.model.shared_weights,
        query_model_name=config.model.query_model_name,
        query_freeze=config.model.query_freeze,
        similarity=config.model.similarity,
        doc_pool=config.trace_encoder.doc_pool,
        loss=config.model.loss,
        margin=config.model.margin,
        **gnn_kwargs,
        **set_kwargs,
        **config.model.args,
        **asdict(config.trainer),
    )


def _fit_single_stage(
    config: Config, model: TRDualEncoder, datamodule: TRDataModule,
    out_dir: Path, ckpt_path: str | None,
) -> tuple[L.Trainer, ModelCheckpoint | None, TRPredictionWriter]:
    callbacks: list[L.Callback] = []
    ckpt_callback = None
    if config.trainer.max_epochs > 0:
        ckpt_callback = ModelCheckpoint(
            dirpath=out_dir / "checkpoints",
            filename="best", enable_version_counter=False,
            monitor=config.trainer.monitor if config.trainer.enable_validation else None,
            mode=config.trainer.monitor_mode,
            save_top_k=1 if config.trainer.enable_validation else 0,
            save_last=True,
            every_n_train_steps=config.trainer.checkpoint_every_n_steps,
        )
        callbacks.append(ckpt_callback)

        if config.trainer.enable_validation:
            callbacks.append(EarlyStopping(
                monitor=config.trainer.monitor,
                mode=config.trainer.monitor_mode,
                patience=config.trainer.patience,
                min_delta=config.trainer.min_delta,
                verbose=True,
            ))


    prediction_writer = TRPredictionWriter(out_dir)
    callbacks.append(prediction_writer)

    trainer = build_trainer(config, callbacks)

    if config.trainer.max_epochs > 0:
        if ckpt_path is None and config.trainer.enable_validation and config.trainer.run_initial_validation:
            log_initial_metrics(model, datamodule, trainer)

        trainer.fit(model, datamodule=datamodule, ckpt_path=ckpt_path)

    return trainer, ckpt_callback, prediction_writer


def _run_lightning(
    config: Config, out_dir: Path, ckpt_path: str | None = None,
) -> tuple[pd.DataFrame | None, TRDataModule]:
    datamodule = _build_datamodule(config)
    model = _build_model(config, datamodule)
    two_stage = config.trainer.projection_only_after_epochs is not None
    try:
        if two_stage:
            trainer, ckpt_callback, prediction_writer = _fit_two_stage(
                config, model, datamodule, out_dir, ckpt_path,
            )
        else:
            trainer, ckpt_callback, prediction_writer = _fit_single_stage(
                config, model, datamodule, out_dir, ckpt_path,
            )
        best_ckpt = "best" if ckpt_callback and ckpt_callback.best_model_path else None
        if not two_stage:
            save_checkpoint_info(trainer, out_dir, ckpt_callback.best_model_path if best_ckpt else None)
        return _predict(trainer, model, datamodule, prediction_writer, best_ckpt), datamodule
    finally:
        if two_stage:
            model.clear_projection_only_cache()


def _predict(
    trainer: L.Trainer, model: TRDualEncoder, datamodule: TRDataModule,
    prediction_writer: TRPredictionWriter, best_ckpt: str | None = None,
) -> pd.DataFrame | None:
    logger.info("Predicting (ckpt_path=%s)", best_ckpt or "current weights")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    trainer.predict(model, datamodule=datamodule, ckpt_path=best_ckpt)

    if not trainer.is_global_zero:
        return None

    if prediction_writer.output_path is None:
        raise RuntimeError("No predictions were written — predict dataloader may be empty")
    return pd.read_csv(prediction_writer.output_path)


def _two_stage_configs(config: Config) -> tuple[Config, Config]:
    finetune_epochs = config.trainer.projection_only_after_epochs
    if finetune_epochs is None:
        raise ValueError("Two-stage configs require projection_only_after_epochs")
    finetune = copy.deepcopy(config)
    finetune.trainer.max_epochs = finetune_epochs
    finetune.trainer.enable_validation = False
    finetune.trainer.run_initial_validation = False
    projection = copy.deepcopy(config)
    projection.trainer.max_epochs -= finetune_epochs
    projection.trainer.run_initial_validation = False
    projection.trace_encoder.max_train_chunks_per_trace = config.trainer.projection_only_max_chunks_per_trace
    pair_cap = config.trainer.projection_only_max_pairs_per_query
    projection.data.max_pairs_per_query = (
        CANONICAL_MAX_PAIRS_PER_QUERY if pair_cap is None else pair_cap
    )
    return finetune, projection


def _fit_two_stage(
    config: Config, model: TRDualEncoder, datamodule: TRDataModule,
    out_dir: Path, ckpt_path: str | None,
) -> tuple[L.Trainer, ModelCheckpoint, TRPredictionWriter]:
    if ckpt_path is not None:
        raise ValueError("Resuming a two-stage TR run is not supported")
    finetune, projection = _two_stage_configs(config)
    # Separate histories disambiguate the fresh epoch/optimizer counters.
    finetune.output_dir = str(out_dir / "stage1")
    projection.output_dir = str(out_dir / "stage2")
    model.prediction_metadata = {"stage": "finetune", "config": asdict(config), "resumable": False}
    finetune_trainer = build_trainer(finetune, [], enable_checkpointing=False)
    finetune_trainer.fit(model, datamodule=datamodule)
    # Native collection on all ranks, including FSDP. These artifacts contain weights,
    # not optimizer/resume state, and include both towers and any LoRA adapters.
    stage1_path = out_dir / "checkpoints" / "finetuned.ckpt"
    finetune_trainer.save_checkpoint(stage1_path, weights_only=True)

    cache_id = finetune_trainer.strategy.broadcast(uuid.uuid4().hex)
    model.start_projection_only_training(out_dir / "stage2-cache" / cache_id)
    datamodule.configure_projection_only_stage(
        projection.data.max_pairs_per_query,
        projection.trace_encoder.max_train_chunks_per_trace,
    )
    model.prediction_metadata = {
        "stage": "projection", "config": asdict(config), "resumable": False,
        "max_pairs_per_query": projection.data.max_pairs_per_query,
        "max_chunks_per_trace": projection.trace_encoder.max_train_chunks_per_trace,
        "chunk_selection_seed": config.seed,
        "cache_id": cache_id,
    }
    checkpoint = ModelCheckpoint(
        dirpath=out_dir / "checkpoints", filename="best",
        enable_version_counter=False, monitor=config.trainer.monitor,
        mode=config.trainer.monitor_mode, save_top_k=1, save_weights_only=True,
        save_last=False,
    )
    prediction_writer = TRPredictionWriter(out_dir)
    trainer = build_trainer(projection, [
        checkpoint,
        EarlyStopping(monitor=config.trainer.monitor, mode=config.trainer.monitor_mode,
                      patience=config.trainer.patience, min_delta=config.trainer.min_delta,
                      verbose=True),
        prediction_writer,
    ])
    trainer.fit(model, datamodule=datamodule)
    score = checkpoint.best_model_score
    if not checkpoint.best_model_path or score is None or not math.isfinite(float(score)):
        raise RuntimeError(f"Projection stage never selected a finite {config.trainer.monitor!r} checkpoint")
    save_checkpoint_info(trainer, out_dir, checkpoint.best_model_path)
    if trainer.is_global_zero:
        atomic_json_write(out_dir / "two_stage.json", {
            "resumable": False, "stage1_checkpoint": str(stage1_path),
            "selected_checkpoint": checkpoint.best_model_path,
            "monitor": config.trainer.monitor, "mode": config.trainer.monitor_mode,
            "best_score": float(score),
            "representation": model.prediction_metadata,
        })
    return trainer, checkpoint, prediction_writer


def predict_checkpoint(config: Config, checkpoint_path: str | Path) -> pd.DataFrame | None:
    """Predict only from a trusted local two-stage best checkpoint, without fitting.

    Use the training config with a new output_dir. Model and representation settings
    must match. Device/batch/precision and local data/cache paths may be changed.
    Returns predictions on rank zero and None elsewhere. Training resume is unsupported.
    """
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    metadata = checkpoint.get("tr_prediction")
    if not metadata or metadata.get("stage") != "projection":
        raise ValueError("predict_checkpoint requires a selected two-stage projection artifact")
    _validate_prediction_config(config, metadata)
    del checkpoint
    config = copy.deepcopy(config)
    L.seed_everything(config.seed, workers=True)
    out_dir = init_run(config)
    datamodule = _build_datamodule(config)
    datamodule.configure_projection_only_stage(
        metadata["max_pairs_per_query"], metadata["max_chunks_per_trace"],
    )
    model = TRDualEncoder.load_from_checkpoint(
        checkpoint_path, map_location="cpu", use_embedding_cache=False,
        force_rebuild_embedding_cache=False,
        embedding_cache_root=str(datamodule._embedding_cache_root()),
        attn_implementation=config.trace_encoder.attn_implementation,
        max_forward_batch=config.trace_encoder.max_forward_batch,
        gradient_checkpointing=False,
    )
    prediction_writer = TRPredictionWriter(out_dir)
    trainer = build_trainer(config, [prediction_writer], enable_checkpointing=False)
    predictions = _predict(trainer, model, datamodule, prediction_writer)
    if trainer.is_global_zero:
        atomic_json_write(out_dir / "checkpoints.json", {
            "selected_checkpoint": str(checkpoint_path), "prediction_only": True,
            "resumable": False,
        })
    return predictions


def _validate_prediction_config(config: Config, metadata: dict) -> None:
    saved = metadata["config"]
    supplied = asdict(config)
    for name in ("task", "B", "seed", "model"):
        if supplied[name] != saved[name]:
            raise ValueError(f"Checkpoint prediction requires matching {name}")
    # Execution/cache controls are not the learned representation.
    runtime_fields = {"use_embedding_cache", "force_rebuild_embedding_cache",
                      "max_forward_batch", "attn_implementation", "gradient_checkpointing",
                      "tokenizer_batch_size"}
    for name, value in supplied["trace_encoder"].items():
        if name not in runtime_fields and value != saved["trace_encoder"][name]:
            raise ValueError(f"Checkpoint prediction requires matching trace_encoder.{name}")
    for name in ("version", "test_data_fraction"):
        if supplied["data"][name] != saved["data"][name]:
            raise ValueError(f"Checkpoint prediction requires matching data.{name}")
    for name in ("projection_only_after_epochs", "projection_only_max_pairs_per_query",
                 "projection_only_max_chunks_per_trace"):
        if supplied["trainer"][name] != saved["trainer"][name]:
            raise ValueError(f"Checkpoint prediction requires matching trainer.{name}")
