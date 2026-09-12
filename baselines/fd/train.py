import logging
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import torch.distributed as dist
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

from baselines.config import Config
from baselines.fd.models.baselines import (
    lightgbm_predict,
    logreg_predict,
    pre_error_rate_predict,
    version_error_delta_predict,
)
from baselines.fd.data.batching import subsample
from baselines.fd.data.datamodule import FDDataModule
from baselines.fd.data.splits import fd_train_val_split

from baselines.fd.data.time_series_cells import build_time_series_cells
from baselines.fd.models.classifier import FDClassifier
from baselines.run_utils import build_trainer, init_run, log_initial_metrics, save_metrics, save_predictions
from baselines.fd.naive import majority_predict, prior_random_predict
from iditarod.fd.data import load_fd_data
from iditarod.fd.eval import best_f1_threshold, evaluate, print_results

logger = logging.getLogger(__name__)

# Baselines that build time-series cells inline in _predict() rather than via the Lightning datamodule.
_CELL_PREDICT_ARCHS = ("version_error_delta", "pre_error_rate", "lightgbm", "logreg")


def run(
    config: Config,
    ckpt_path: str | None = None,
) -> dict[str, float]:
    """FD entry point: predict val + test, tune threshold on val, evaluate test."""
    subtask = config.subtask
    out_dir = init_run(config, is_resumed=ckpt_path is not None)
    logger.info("Running FD baseline: %s (%s)", config.model.architecture, subtask)

    last_preds = None
    if config.model.architecture == "time_series_mlp":
        val_pred, val_labels, test_pred, test_labels, last_preds = _run_lightning_fd_time_series(
            config, out_dir, ckpt_path=ckpt_path,
        )
    elif config.model.architecture == "traces":
        val_pred, val_labels, test_pred, test_labels, last_preds = _run_lightning_fd_traces(
            config, out_dir, ckpt_path=ckpt_path,
        )
    elif config.model.architecture == "trace_time_series":
        val_pred, val_labels, test_pred, test_labels, last_preds = _run_lightning_fd_trace_time_series(
            config, out_dir, ckpt_path=ckpt_path,
        )
    else:
        val_pred, val_labels, test_pred, test_labels = _run_predict(config)

    results_df, threshold = _tune_and_evaluate(val_pred, val_labels, test_pred, test_labels)
    # DDP: predictions are gathered full on every rank, so all ranks compute identical results.
    # Only rank 0 runs the side effects (file writes) to avoid races and duplicate logging.
    rank_zero = _is_rank_zero()
    if rank_zero:
        save_predictions(test_pred, out_dir)
        logger.info("Evaluating on test set (threshold=%.4f)…", threshold)
        print_results(results_df, baseline_name=f"{subtask}/{config.model.architecture}")
        save_metrics(results_df, out_dir)

    # also evaluate the last-epoch checkpoint
    if last_preds is not None:
        val_pred_last, test_pred_last = last_preds
        results_last, _ = _tune_and_evaluate(val_pred_last, val_labels, test_pred_last, test_labels)
        if rank_zero:
            save_metrics(results_last, out_dir, filename="metrics_last.csv")
            logger.info(
                "Checkpoint selection - test/auprc best=%.4f vs last=%.4f",
                float(results_df.iloc[0]["auprc"]), float(results_last.iloc[0]["auprc"]),
            )

    if rank_zero:
        logger.info("Results saved -> %s", out_dir)

    all_metrics = results_df.iloc[0].drop(["n", "n_pos"]).to_dict()
    return all_metrics


# =============================================================================
# Prediction dispatch
# =============================================================================


def _run_predict(config: Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Non-Lightning baselines: majority, prior_random, and every ``_CELL_PREDICT_ARCHS`` arch."""
    data = load_fd_data(config.subtask, version=config.data.version, data_root=config.data.data_root, download=config.data.download)
    train_labels, val_labels = fd_train_val_split(
        # No seed: the split is data-level, so every arch and every model seed share one val set.
        data["train_labels"], config.data.val_split, val_ratio=config.data.val_ratio,
        val_temporal_weeks=config.data.val_temporal_weeks,
        val_downsample_neg_rate=config.data.val_downsample_neg_rate,
    )
    test_labels = data["test_labels"]
    if config.data.data_fraction < 1.0:
        train_labels = subsample(train_labels, config.data.data_fraction)
    if config.data.test_data_fraction < 1.0:
        test_labels = subsample(test_labels, config.data.test_data_fraction)
    val_pred, test_pred = _predict(config, data, train_labels, val_labels, test_labels)
    return val_pred, val_labels, test_pred, test_labels


def _build_datamodule(config, modality: str) -> FDDataModule:
    """Build the FD datamodule for one modality. Args a modality does not use are ignored."""
    return FDDataModule(
        subtask=config.subtask, modality=modality, trace_encoder_cfg=config.trace_encoder,
        data_root=config.data.data_root, download=config.data.download,
        version=config.data.version, batch_size=config.trainer.batch_size,
        val_ratio=config.data.val_ratio, seed=config.seed, val_split=config.data.val_split,
        val_temporal_weeks=config.data.val_temporal_weeks,
        val_downsample_neg_rate=config.data.val_downsample_neg_rate,
        n_pre=config.data.n_pre, channels=config.data.channels, scalars=config.data.scalars,
        traces_per_cell=config.data.traces_per_cell,
        data_fraction=config.data.data_fraction, test_data_fraction=config.data.test_data_fraction,
        dataloader_num_workers=config.data.dataloader_num_workers,
        force_rebuild_cache=config.data.force_rebuild_cache,
        build_workers=config.data.build_workers,
    )


def _run_lightning_fd_time_series(
    config: Config, out_dir: Path, ckpt_path: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, tuple[pd.DataFrame, pd.DataFrame] | None]:
    """Raw time-series classifier: train the MLP head, predict val and test.
    Returns best-checkpoint predictions plus ``last_preds`` from the last epoch (``None`` if untrained).
    """
    dm = _build_datamodule(config, "time_series")
    dm.setup()

    if config.model.architecture == "time_series_mlp":
        model = FDClassifier(
            trace_encoder=asdict(config.trace_encoder), cache_dir="", modality="time_series",
            feature_dim=dm.feature_dim, n_scalars=dm.n_scalars, loss=config.model.loss,
            pos_weight=dm.pos_weight, cells=dm.cells_used, **config.model.args, **asdict(config.trainer),
        )
    else:
        model = FDClassifier(
            trace_encoder=asdict(config.trace_encoder), cache_dir="", modality="time_series",
            loss=config.model.loss, pos_weight=dm.pos_weight, time_series_n_variates=dm.n_variates,
            n_scalars=dm.n_scalars, cells=dm.cells_used, **config.model.args, **asdict(config.trainer),
        )
    return _train_and_predict(config, model, dm, out_dir, ckpt_path)


def _run_lightning_fd_traces(
    config: Config, out_dir: Path, ckpt_path: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, tuple[pd.DataFrame, pd.DataFrame] | None]:
    """Trace classifier: shared trace encoder + per-cell set pooling + head."""
    dm = _build_datamodule(config, "trace")
    if config.trainer.max_epochs <= 0:
        raise NotImplementedError(
            "FD trace path requires max_epochs>0 (the cache build is owned by Lightning's "
            "validate/fit; a 0-epoch predict-only trace run is unsupported)."
        )
    model = FDClassifier(
        trace_encoder=asdict(config.trace_encoder), cache_dir=str(dm._store_dir()), modality="trace",
        loss=config.model.loss, cells=dm.cells_used,
        **config.model.args, **asdict(config.trainer),
    )
    return _train_and_predict(config, model, dm, out_dir, ckpt_path)


def _run_lightning_fd_trace_time_series(
    config: Config, out_dir: Path, ckpt_path: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, tuple[pd.DataFrame, pd.DataFrame] | None]:
    """Trace+time-series fusion classifier: concatenate both per-cell representations into a head."""
    dm = _build_datamodule(config, "trace_time_series")
    if config.trainer.max_epochs <= 0:
        raise NotImplementedError(
            "FD trace_time_series path requires max_epochs>0 (the trace cache build is owned by Lightning's "
            "validate/fit; a 0-epoch predict-only run is unsupported)."
        )
    model = FDClassifier(
        trace_encoder=asdict(config.trace_encoder), cache_dir=str(dm._store_dir()),
        modality="trace_time_series", loss=config.model.loss, cells=dm.cells_used,
        **config.model.args, **asdict(config.trainer),
    )
    return _train_and_predict(config, model, dm, out_dir, ckpt_path)


def _train_and_predict(
    config: Config,
    model,
    dm,
    out_dir: Path,
    ckpt_path: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, tuple[pd.DataFrame, pd.DataFrame] | None]:
    """Shared Lightning train+predict loop for the FD learned classifiers.
    Predicts with the best (val-selected) checkpoint. ``last_preds`` carries the last-epoch one.
    """
    best_ckpt_cb: ModelCheckpoint | None = None
    callbacks: list = []
    if config.trainer.max_epochs > 0:
        # ``monitor: none`` disables val-based selection and early stopping: "best" is the last epoch,
        # so test/* reports the converged model. Use it when the val metric is an unreliable selector.
        monitored = config.trainer.monitor not in (None, "none", "None", "")
        best_ckpt_cb = ModelCheckpoint(
            dirpath=out_dir / "checkpoints", filename="best", enable_version_counter=False,
            monitor=(config.trainer.monitor if monitored else None),
            mode=config.trainer.monitor_mode, save_top_k=1, save_last=True,
        )
        # Lightning saves last independently of top-k selection. One callback also
        # avoids duplicate callback state keys when validation selection is off.
        callbacks.append(best_ckpt_cb)
        if monitored:
            callbacks.append(EarlyStopping(
                monitor=config.trainer.monitor, mode=config.trainer.monitor_mode,
                patience=config.trainer.patience, min_delta=config.trainer.min_delta,
            ))

    trainer = build_trainer(config, callbacks)
    if config.trainer.max_epochs > 0:
        # Pre-training baseline (epoch=-1, step=0): untrained head (+ maybe frozen backbone).
        # Skip on resume (the run already has it and the weights aren't the untrained head).
        if ckpt_path is None:
            log_initial_metrics(model, dm, trainer)
        trainer.fit(model, datamodule=dm, ckpt_path=ckpt_path)
    # Capture paths before prediction restores checkpoint callback state.
    best_path = (best_ckpt_cb.best_model_path or None) if best_ckpt_cb else None
    last_path = (best_ckpt_cb.last_model_path or None) if best_ckpt_cb else None

    # Read the gathered result right after each predict (the model overwrites it per predict epoch).
    val_pred = _result(model, trainer.predict(model, dataloaders=dm.val_dataloader(), ckpt_path=best_path))
    test_pred = _result(model, trainer.predict(model, dataloaders=dm.predict_dataloader(), ckpt_path=best_path))

    last_preds = None
    if last_path:
        val_last = _result(model, trainer.predict(model, dataloaders=dm.val_dataloader(), ckpt_path=last_path))
        test_last = _result(model, trainer.predict(model, dataloaders=dm.predict_dataloader(), ckpt_path=last_path))
        last_preds = (val_last, test_last)

    return val_pred, dm.val_labels_df, test_pred, dm.test_labels_df, last_preds


def _result(model, outputs: list | None) -> pd.DataFrame:
    """Predictions as a (instance_id, score) DataFrame. The trace classifier gathers and dedups across
    ranks in on_predict_epoch_end (``model._last_predict_df``, the full set on every rank). Time-series
    models (1-GPU) return per-batch dicts, collected here."""
    df = getattr(model, "_last_predict_df", None)
    return df if df is not None else _collect(outputs)


def _is_rank_zero() -> bool:
    """Rank 0 (or single-process): gate side effects so DDP workers don't race on file writes."""
    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


def _collect(outputs: list[dict]) -> pd.DataFrame:
    """Concatenate predict_step output dicts into a (instance_id, score) DataFrame (single-device)."""
    ids, scores = [], []
    for o in outputs or []:
        ids.extend(o["instance_id"])
        scores.extend(o["score"].tolist())
    return pd.DataFrame({"instance_id": ids, "score": scores})


def _predict(
    config: Config,
    data: dict[str, pd.DataFrame],
    train_labels: pd.DataFrame,
    val_labels: pd.DataFrame,
    test_labels: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (val_predictions, test_predictions) for the configured architecture."""
    arch = config.model.architecture

    if arch == "majority":
        return (
            majority_predict(train_labels, val_labels),
            majority_predict(train_labels, test_labels),
        )
    if arch == "prior_random":
        return (
            prior_random_predict(train_labels, val_labels, seed=config.seed),
            prior_random_predict(train_labels, test_labels, seed=config.seed),
        )

    if arch not in _CELL_PREDICT_ARCHS:
        raise ValueError(f"Unknown FD architecture: {arch!r}")

    time_series = data["time_series"]
    n_pre = config.data.n_pre
    cells_train = build_time_series_cells(train_labels, time_series, config.subtask, n_pre)
    cells_val = build_time_series_cells(val_labels, time_series, config.subtask, n_pre)
    cells_test = build_time_series_cells(test_labels, time_series, config.subtask, n_pre)

    if arch == "version_error_delta":
        return version_error_delta_predict(cells_val), version_error_delta_predict(cells_test)
    if arch == "pre_error_rate":
        return pre_error_rate_predict(cells_val), pre_error_rate_predict(cells_test)

    # lightgbm / logreg - `features` (feature-group selector) is a reserved arg, not a model param.
    model_args = dict(config.model.args)
    features = model_args.pop("features", None)
    predict_fn = logreg_predict if arch == "logreg" else lightgbm_predict
    common = dict(val_cells=cells_val, params=model_args, features=features)
    return (
        predict_fn(cells_train, cells_val, **common),
        predict_fn(cells_train, cells_test, **common),
    )


# =============================================================================
# Internal
# =============================================================================


def _tune_and_evaluate(
    val_pred: pd.DataFrame,
    val_labels: pd.DataFrame,
    test_pred: pd.DataFrame,
    test_labels: pd.DataFrame,
) -> tuple[pd.DataFrame, float]:
    """Tune the operating-point threshold on val (max F1), then evaluate test."""
    val_merged = val_labels.merge(val_pred, on="instance_id", how="inner")
    threshold = best_f1_threshold(
        scores=val_merged["score"].to_numpy(),
        labels=val_merged["label"].astype(int).to_numpy(),
    )
    return evaluate(test_pred, test_labels, threshold=threshold), threshold
