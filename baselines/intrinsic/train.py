import logging
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import pandas as pd
import torch.distributed as dist
from lightning.pytorch.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
)

from baselines.config import Config
from baselines.intrinsic.classifier import IntrinsicClassifier
from baselines.intrinsic.datamodule import IntrinsicDataModule
from baselines.intrinsic.tasks import IntrinsicTaskSpec, resolve_intrinsic_task
from baselines.run_utils import (
    build_trainer,
    init_run,
    log_initial_metrics,
    save_checkpoint_info,
    save_metrics,
    save_predictions,
)
from baselines.intrinsic.naive import (
    majority_predict,
    max_duration_predict,
    num_errors_predict,
    num_spans_predict,
    stratified_random_predict,
)
from iditarod.intrinsic.eval import (
    evaluate_binary_by_source,
    evaluate_by_source,
    print_results,
)

logger = logging.getLogger(__name__)

NAIVE_BASELINES: dict[str, Callable] = {
    "majority": majority_predict,
    "max_duration": max_duration_predict,
    "num_errors": num_errors_predict,
    "num_spans": num_spans_predict,
    "stratified_random": stratified_random_predict,
}


def run(
    config: Config,
    ckpt_path: str | None = None,
) -> dict[str, float]:
    """Run one intrinsic baseline or learned trace classifier through test evaluation."""
    is_resumed = ckpt_path is not None
    out_dir = init_run(config, is_resumed)
    task_spec = resolve_intrinsic_task(config.task)

    baseline = NAIVE_BASELINES.get(config.model.architecture)
    if baseline is not None:
        predictions, test_labels = _run_naive(config, task_spec, baseline)
    elif config.model.architecture == "trace_classifier":
        predictions, test_labels = _run_classifier(
            config,
            task_spec,
            out_dir,
            ckpt_path,
        )
    else:
        raise ValueError(
            f"Unsupported intrinsic architecture {config.model.architecture!r}; "
            "expected majority, stratified_random, max_duration, num_spans, "
            "num_errors, or "
            "trace_classifier."
        )

    results = _evaluate_by_source(predictions, test_labels, task_spec)
    if _is_rank_zero():
        save_predictions(_prediction_artifact(predictions, test_labels), out_dir)
        save_metrics(results, out_dir)
        print_results(
            results, baseline_name=f"{config.task}/{config.model.architecture}"
        )
        logger.info("Results saved -> %s", out_dir)

    all_results = results.loc[results["source"].eq("all")].iloc[0]
    return {metric: float(all_results[metric]) for metric in task_spec.metrics}


def _run_naive(
    config: Config,
    task_spec: IntrinsicTaskSpec,
    baseline: Callable,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    logger.info("Loading %s labels for %s", config.task, config.model.architecture)
    needs_traces = config.model.architecture in {
        "max_duration",
        "num_errors",
        "num_spans",
    }
    trace_columns = None
    if config.model.architecture == "max_duration":
        trace_columns = ["trace_id", "duration"]
    elif config.model.architecture == "num_spans":
        trace_columns = ["trace_id"]
    elif config.model.architecture == "num_errors":
        trace_columns = ["trace_id", "status"]
    data = task_spec.data_loader(
        config.task,
        version=config.data.version,
        data_root=config.data.data_root,
        download=config.data.download,
        train_source=config.data.train_source,
        test_sources=config.data.test_sources,
        load_traces=needs_traces,
        trace_columns=trace_columns,
    )
    baseline_args = {}
    if config.model.architecture == "stratified_random":
        baseline_args["seed"] = config.seed
    elif config.model.architecture == "max_duration":
        if config.task != "lb":
            raise ValueError("max_duration is only supported for task='lb'")
        baseline_args["traces"] = data["traces"]
    elif config.model.architecture == "num_spans":
        if config.task != "lb":
            raise ValueError("num_spans is only supported for task='lb'")
        baseline_args["traces"] = data["traces"]
    elif config.model.architecture == "num_errors":
        if config.task != "ep":
            raise ValueError("num_errors is only supported for task='ep'")
        baseline_args["traces"] = data["traces"]
    predictions = baseline(
        data["train_labels"],
        data["test_labels"],
        classes=task_spec.classes,
        **baseline_args,
    )
    return predictions, data["test_labels"]


def _run_classifier(
    config: Config,
    task_spec: IntrinsicTaskSpec,
    out_dir: Path,
    ckpt_path: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if config.trainer.max_epochs <= 0:
        raise ValueError("trace_classifier requires trainer.max_epochs > 0")

    datamodule = IntrinsicDataModule(
        task=config.task,
        classes=task_spec.classes,
        data_loader=task_spec.data_loader,
        trace_encoder_cfg=config.trace_encoder,
        seed=config.seed,
        batch_size=config.trainer.batch_size,
        **asdict(config.data),
    )
    model = IntrinsicClassifier(
        task=config.task,
        classes=task_spec.classes,
        metric_names=task_spec.metrics,
        positive_label=task_spec.positive_label,
        trace_encoder=asdict(config.trace_encoder),
        cache_dir=str(datamodule.cache_dir),
        embedding_cache_root=str(
            datamodule._embedding_cache_root(config.trainer.precision)
        ),
        loss=config.model.loss,
        **config.model.args,
        **asdict(config.trainer),
    )

    checkpoint = ModelCheckpoint(
        dirpath=out_dir / "checkpoints",
        filename="best", enable_version_counter=config.trainer.save_top_k != 1,
        monitor=config.trainer.monitor,
        mode=config.trainer.monitor_mode,
        save_top_k=config.trainer.save_top_k,
        save_last=True,
        every_n_train_steps=config.trainer.checkpoint_every_n_steps,
    )
    callbacks = [
        checkpoint,
        EarlyStopping(
            monitor=config.trainer.monitor,
            mode=config.trainer.monitor_mode,
            patience=config.trainer.patience,
            min_delta=config.trainer.min_delta,
        ),
    ]

    trainer = build_trainer(config, callbacks)
    if ckpt_path is None:
        log_initial_metrics(model, datamodule, trainer)
    trainer.fit(model, datamodule=datamodule, ckpt_path=ckpt_path)
    best_checkpoint = "best" if checkpoint.best_model_path else None
    save_checkpoint_info(trainer, out_dir, checkpoint.best_model_path if best_checkpoint else None)
    logger.info(
        "Predicting %s test set (ckpt_path=%s)",
        config.task,
        best_checkpoint or "current",
    )
    trainer.predict(model, datamodule=datamodule, ckpt_path=best_checkpoint)

    if model._last_predict_df is None or datamodule.test_labels_df is None:
        raise RuntimeError(
            "Intrinsic prediction did not produce predictions and test labels"
        )
    return model._last_predict_df, datamodule.test_labels_df


def _evaluate_by_source(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
    task_spec: IntrinsicTaskSpec,
) -> pd.DataFrame:
    if task_spec.positive_label is None:
        return evaluate_by_source(predictions, labels, task_spec.classes)
    return evaluate_binary_by_source(
        predictions,
        labels,
        task_spec.classes,
        positive_label=task_spec.positive_label,
    )


def _prediction_artifact(
    predictions: pd.DataFrame,
    labels: pd.DataFrame,
) -> pd.DataFrame:
    if "source" not in labels.columns:
        return predictions
    sources = labels[["trace_id", "source"]]
    artifact = predictions.merge(
        sources, on="trace_id", how="left", validate="one_to_one"
    )
    columns = [
        "trace_id",
        "source",
        *[column for column in predictions if column != "trace_id"],
    ]
    return artifact[columns]


def _is_rank_zero() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0
