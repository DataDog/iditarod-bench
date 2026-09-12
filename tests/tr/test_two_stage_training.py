import copy
import json
import os
import signal
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import lightning as L
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader
from transformers import Qwen3Config, Qwen3Model

from baselines.config import Config, load_config
from baselines.run_utils import init_run
from baselines.tr import train as tr_train
from baselines.tr.datamodule import TRDataModule
from baselines.tr.dataset import (
    PairWiseDataset,
    PointWiseDataset,
    PairWiseCollator,
    PointWiseCollator,
)
from baselines.tr.dual_encoder import TRDualEncoder
from baselines.trace_encoder.models.language_encoder.language import LanguageEncoder


ROOT = Path(__file__).resolve().parents[2]
CANDIDATES = [
    "minilm_unfrozen_two_stage_cap10_chunks4",
    "qwen4b_lora_two_stage_cap10_chunks4",
    "qwen4b_lora_two_stage_cap200_chunks4",
]


@pytest.mark.parametrize("name", CANDIDATES)
def test_named_candidate_effective_budgets(name):
    config = load_config(ROOT / f"configs/tr/finetune/{name}.yaml")
    first, second = tr_train._two_stage_configs(config)
    assert (first.trainer.max_epochs, second.trainer.max_epochs) == (5, 45)
    assert first.trainer.enable_validation is False
    assert second.trainer.run_initial_validation is False
    assert config.model.shared_weights is False and config.model.query_freeze is True
    assert config.trace_encoder.freeze is False
    assert config.trace_encoder.use_lora == name.startswith("qwen")
    assert config.trainer.min_delta == 0.002
    assert config.trainer.devices == 8
    assert (
        config.trainer.batch_size
        * config.trainer.accumulate_grad_batches
        * config.trainer.devices
        == 128
    )
    assert config.data.max_pairs_per_query == 10
    assert second.data.max_pairs_per_query == (200 if "cap200" in name else 10)
    assert (
        config.trace_encoder.max_train_chunks_per_trace
        == second.trace_encoder.max_train_chunks_per_trace
        == 4
    )


class ChunkTraces:
    id_to_idx = {"a": 0, "b": 1, "c": 2}

    def get_by_id(self, trace_id, augment=False):
        base = 3 * self.id_to_idx[trace_id]
        return [
            {"input_ids": [base + i + 1, 1], "attention_mask": [1, 1]} for i in range(6)
        ]

    def collate(self, docs):
        chunks = [chunk for doc in docs for chunk in doc]
        return {
            "input_ids": torch.tensor([c["input_ids"] for c in chunks]),
            "attention_mask": torch.tensor([c["attention_mask"] for c in chunks]),
            "chunk_lengths": torch.full((len(chunks),), 2),
            "chunks_per_doc": [len(doc) for doc in docs],
        }


class TinyTRDataModule(L.LightningDataModule):
    configure_projection_only_stage = TRDataModule.configure_projection_only_stage

    def __init__(self, config):
        super().__init__()
        self.seed = config.seed
        self.batch_size = 2
        self.max_pairs_per_query = config.data.max_pairs_per_query
        self.max_train_chunks_per_trace = (
            config.trace_encoder.max_train_chunks_per_trace
        )
        self._include_train_monitor = True
        self._eval_max_chunks_per_trace = self._chunk_selection_seed = None
        self.trace_dataset = ChunkTraces()
        self.qrels = pd.DataFrame(
            {
                "query_id": ["q", "q", "q"],
                "trace_id": ["a", "b", "c"],
                "relevance": [0, 1, 3],
            }
        )
        self.query_ds = [{"input_ids": [12, 13], "attention_mask": [1, 1]}]
        self.query_ids = {"q": 0}
        self.train_dataset = self.val_dataset = self.predict_dataset = (
            self.train_pointwise_dataset
        ) = None

    def _local_cache_dir(self):
        return Path("processed")

    def _embedding_cache_root(self):
        return Path("pretrained-cache")

    def setup(self, stage=None):
        common = (self.qrels, self.query_ds, self.query_ids, self.trace_dataset)
        self.train_dataset = PairWiseDataset(
            *common,
            max_pairs_per_query=self.max_pairs_per_query,
            max_chunks_per_trace=self.max_train_chunks_per_trace,
            chunk_selection_seed=self._chunk_selection_seed,
        )
        self.val_dataset = PointWiseDataset(
            *common,
            max_chunks_per_trace=self._eval_max_chunks_per_trace,
            chunk_selection_seed=self._chunk_selection_seed,
        )
        self.predict_dataset = self.val_dataset

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=2,
            collate_fn=PairWiseCollator(self.trace_dataset.collate, 0),
        )

    def val_dataloader(self):
        return [
            DataLoader(
                self.val_dataset,
                batch_size=2,
                collate_fn=PointWiseCollator(self.trace_dataset.collate, 0),
            )
        ]

    def predict_dataloader(self):
        return self.val_dataloader()[0]


def tiny_config(tmp_path, use_lora=False):
    return Config.from_dict(
        {
            "output_dir": str(tmp_path / "train"),
            "seed": 271,
            "trace_encoder": {
                "model_name": "tiny/local",
                "freeze": False,
                "use_lora": use_lora,
                "chunking": True,
                "chunk_size": 2,
                "max_train_chunks_per_trace": 2,
                "doc_pool": "weighted_mean",
                "use_embedding_cache": False,
                "gradient_checkpointing": True,
            },
            "model": {
                "shared_weights": False,
                "query_freeze": True,
                "loss": "margin_ranking",
                "args": {"hidden_reduction_factors": [1]},
            },
            "data": {"download": False, "max_pairs_per_query": 2},
            "trainer": {
                "max_epochs": 3,
                "projection_only_after_epochs": 1,
                "projection_only_max_pairs_per_query": 3,
                "projection_only_max_chunks_per_trace": 2,
                "devices": 1,
                "batch_size": 2,
                "precision": "32-true",
                "lr": 0.01,
                "monitor": "val/selection",
                "monitor_mode": "max",
                "log_every_n_steps": 1,
            },
        }
    )


@pytest.fixture
def tiny_runtime(monkeypatch, tmp_path):
    (tmp_path / "tiny/local").mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setattr(tr_train, "_build_datamodule", TinyTRDataModule)

    def tiny_model(*args, **kwargs):
        return Qwen3Model(
            Qwen3Config(
                vocab_size=32,
                hidden_size=8,
                intermediate_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=4,
                attention_dropout=0.0,
                _attn_implementation="eager",
            )
        )

    monkeypatch.setattr(
        "baselines.trace_encoder.models.language_encoder.language.AutoModel.from_pretrained",
        tiny_model,
    )
    # Deliberately select the first epoch, so best and last projection weights differ.
    snapshots = []

    def selection_metric(model):
        if not model.trainer.sanity_checking:
            snapshots.append(copy.deepcopy(model.trace_projection.state_dict()))
        model._val_accumulators.clear()
        model.log("val/selection", 0.7 - 0.1 * model.current_epoch, batch_size=1)

    monkeypatch.setattr(TRDualEncoder, "on_validation_epoch_end", selection_metric)
    return snapshots


@pytest.mark.parametrize("use_lora", [False, True])
def test_two_stage_native_best_artifact_fresh_reload_matches_predictions(
    tiny_runtime, monkeypatch, tmp_path, use_lora
):
    config = tiny_config(tmp_path, use_lora)
    config.output_dir = "results/my-tr-run"
    L.seed_everything(config.seed, workers=True)
    captured = []
    optimizers = []
    original_optimizer = TRDualEncoder.configure_optimizers

    def record_optimizer(model):
        optimizer = original_optimizer(model)
        assert not optimizer.state
        optimizers.append(
            (optimizer, [n for n, p in model.named_parameters() if p.requires_grad])
        )
        return optimizer

    monkeypatch.setattr(TRDualEncoder, "configure_optimizers", record_optimizer)
    original = tr_train._build_model

    def build(config, dm):
        model = original(config, dm)
        captured.append(
            (
                model,
                copy.deepcopy(model.trace_encoder.state_dict()),
                copy.deepcopy(model.query_encoder.state_dict()),
            )
        )
        return model

    monkeypatch.setattr(tr_train, "_build_model", build)
    out_dir = init_run(config)
    predictions, dm = tr_train._run_lightning(config, out_dir)
    model, initial_trace, initial_query = captured[0]
    assert len(optimizers) == 2 and optimizers[0][0] is not optimizers[1][0]
    assert any("trace_encoder" in n for n in optimizers[0][1])
    assert all("projection" in n for n in optimizers[1][1])
    assert len(tiny_runtime) == 2
    assert any(
        not torch.equal(tiny_runtime[0][k], tiny_runtime[1][k]) for k in tiny_runtime[0]
    )
    for key, value in model.trace_projection.state_dict().items():
        torch.testing.assert_close(value, tiny_runtime[0][key])
    assert any(
        not torch.equal(v, initial_trace[k])
        for k, v in model.trace_encoder.state_dict().items()
    )
    for key, value in model.query_encoder.state_dict().items():
        torch.testing.assert_close(value, initial_query[key])
    assert not list(out_dir.rglob("checkpoints.json"))
    info = json.loads((out_dir / "two_stage.json").read_text())
    assert info["best_score"] == pytest.approx(0.7)
    assert not info["resumable"]
    checkpoint = Path(info["selected_checkpoint"])
    saved = torch.load(checkpoint, weights_only=False)
    assert "optimizer_states" not in saved
    assert saved["tr_prediction"] == info["representation"]
    assert any(k.startswith("trace_encoder.") for k in saved["state_dict"])
    assert any(k.startswith("query_encoder.") for k in saved["state_dict"])
    if use_lora:
        assert any("lora_A" in k for k in saved["state_dict"])
    assert len(list((out_dir / "checkpoints").glob("*.ckpt"))) == 2
    assert (out_dir / "stage1/history.csv").is_file() and (
        out_dir / "stage2/history.csv"
    ).is_file()
    assert not list((out_dir / "stage2-cache").rglob("_COMPLETE"))
    assert all(not p.requires_grad for p in model.trace_encoder.parameters())
    assert all(
        "projection" in n for n, p in model.named_parameters() if p.requires_grad
    )
    assert (
        dm.train_dataset._fetch_trace("a")
        == dm.val_dataset._fetch_trace("a")
        == dm.predict_dataset._fetch_trace("a")
    )

    # A fresh model starts with different random base weights, and must recover all learned state.
    inference_config = copy.deepcopy(config)
    inference_config.output_dir = str(tmp_path / "prediction")

    def forbidden_fit(*args, **kwargs):
        pytest.fail("Inference must not fit or validate")

    monkeypatch.setattr(L.Trainer, "fit", forbidden_fit)
    monkeypatch.setattr(L.Trainer, "validate", forbidden_fit)
    # Fail on any pretrained/global cache access by the fresh checkpoint constructor.
    monkeypatch.setattr(
        LanguageEncoder,
        "_try_load_cache",
        lambda self: pytest.fail("Stale cache reuse"),
    )
    saved_config = load_config(yaml_path="results/my-tr-run/config.yaml")
    saved_config.output_dir = "results/my-tr-prediction"
    reloaded = tr_train.predict_checkpoint(
        config=saved_config, checkpoint_path="results/my-tr-run/checkpoints/best.ckpt"
    )
    pd.testing.assert_frame_equal(predictions, reloaded, rtol=1e-6, atol=1e-6)
    pd.testing.assert_frame_equal(
        pd.read_csv("results/my-tr-prediction/predictions.csv"), reloaded
    )
    manifest = Path("results/my-tr-prediction/checkpoints.json")
    assert not manifest.exists()
    # Old user manifests are neither rewritten nor deleted on prediction reruns.
    manifest.write_text('{"existing": "owner artifact"}\n')
    tr_train.predict_checkpoint(saved_config, checkpoint)
    assert manifest.read_text() == '{"existing": "owner artifact"}\n'
    with pytest.raises(ValueError, match="selected two-stage"):
        tr_train.predict_checkpoint(inference_config, info["stage1_checkpoint"])
    with pytest.raises(ValueError, match="Resuming a two-stage"):
        tr_train.run(config, str(checkpoint))


@pytest.mark.parametrize("change", ["seed", "model", "pool", "cap", "version"])
def test_checkpoint_prediction_rejects_incompatible_settings(tmp_path, change):
    config = tiny_config(tmp_path)
    metadata = {"config": asdict(config)}
    if change == "seed":
        config.seed += 1
    if change == "model":
        config.model.similarity = "dot"
    if change == "pool":
        config.trace_encoder.doc_pool = "mean"
    if change == "cap":
        config.trainer.projection_only_max_chunks_per_trace = 1
    if change == "version":
        config.data.version = "other"
    with pytest.raises(ValueError, match="requires matching"):
        tr_train._validate_prediction_config(config, metadata)


@pytest.mark.parametrize(
    "scores,mode,selected",
    [
        ([0.7, 0.7, 0.6], "max", 0),
        ([0.7, 0.8, 0.8], "max", 1),
        ([0.7, 0.6, 0.6], "min", 1),
    ],
)
def test_native_selection_matches_strict_campaign_improvement(
    tiny_runtime, monkeypatch, tmp_path, scores, mode, selected
):
    config = tiny_config(tmp_path)
    config.trainer.max_epochs = 4
    config.trainer.monitor_mode = mode
    snapshots = []

    def score(model):
        model._val_accumulators.clear()
        if not model.trainer.sanity_checking:
            snapshots.append(copy.deepcopy(model.trace_projection.state_dict()))
        model.log("val/selection", scores[model.current_epoch], batch_size=1)

    monkeypatch.setattr(TRDualEncoder, "on_validation_epoch_end", score)
    out_dir = init_run(config)
    tr_train._run_lightning(config, out_dir)
    assert not list(out_dir.rglob("checkpoints.json"))
    checkpoint = torch.load(out_dir / "checkpoints/best.ckpt", weights_only=False)
    assert checkpoint["epoch"] == selected
    for name, value in snapshots[selected].items():
        torch.testing.assert_close(
            checkpoint["state_dict"]["trace_projection." + name], value
        )


@pytest.mark.parametrize("metric", [None, float("nan")])
def test_two_stage_refuses_missing_or_nonfinite_selection(
    tiny_runtime, monkeypatch, tmp_path, metric
):
    config = tiny_config(tmp_path)

    def score(model):
        model._val_accumulators.clear()
        if metric is not None:
            model.log("val/selection", metric, batch_size=1)

    monkeypatch.setattr(TRDualEncoder, "on_validation_epoch_end", score)
    out_dir = init_run(config)
    with pytest.raises(RuntimeError, match="val/selection"):
        tr_train._run_lightning(config, out_dir)
    assert (out_dir / "checkpoints/finetuned.ckpt").exists()
    assert not (out_dir / "predictions.csv").exists()
    assert not list((out_dir / "stage2-cache").rglob("_COMPLETE"))


@pytest.mark.parametrize("progress_bar", [True, False])
def test_two_stage_native_cpu_ddp_and_checkpoint_prediction(tmp_path, progress_bar):
    script = tmp_path / "two_stage_ddp.py"
    script.write_text(
        f"""
import copy
import os
import runpy
from pathlib import Path
import lightning as L
import pandas as pd
import pytest
ns = runpy.run_path({str(Path(__file__).resolve())!r})
root = Path({str(tmp_path)!r})
with pytest.MonkeyPatch.context() as mp:
    ns["tiny_runtime"].__wrapped__(mp, root)
    original_init = L.Trainer.__init__
    def trainer_init(self, *args, **kwargs):
        kwargs["enable_progress_bar"] = {progress_bar!r}
        original_init(self, *args, **kwargs)
    mp.setattr(L.Trainer, "__init__", trainer_init)
    config = ns["tiny_config"](root, use_lora=True)
    config.trainer.devices = 2
    config.trainer.dist_timeout_s = 45
    L.seed_everything(config.seed, workers=True)
    out_dir = ns["init_run"](config)
    predictions, dm = ns["tr_train"]._run_lightning(config, out_dir)
    config.output_dir = str(root / "reloaded")
    reloaded = ns["tr_train"].predict_checkpoint(config, out_dir / "checkpoints/best.ckpt")
    if int(os.environ.get("LOCAL_RANK", "0")) == 0:
        assert not list(out_dir.rglob("checkpoints.json"))
        assert not (root / "reloaded/checkpoints.json").exists()
        assert len(predictions) == 3
        assert not predictions.duplicated(["query_id", "trace_id"]).any()
        pd.testing.assert_frame_equal(predictions, reloaded, rtol=1e-6, atol=1e-6)
        for stage in ("stage1", "stage2"):
            history = pd.read_csv(out_dir / stage / "history.csv")
            assert not history.duplicated(["phase", "epoch", "step", "metric"]).any()
        (root / "ddp-passed").write_text("two stages and fresh inference passed")
"""
    )
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT),
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="1",
    )
    process = subprocess.Popen(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=120)
    except subprocess.TimeoutExpired:
        # This test owns the new process group, including Lightning's rank children.
        os.killpg(process.pid, signal.SIGKILL)
        stdout, stderr = process.communicate()
        (tmp_path / "ddp.log").write_text(stdout + stderr)
        pytest.fail("Two-stage DDP exceeded its 120-second bound")
    (tmp_path / "ddp.log").write_text(stdout + stderr)
    assert process.returncode == 0, stdout + stderr
    assert (tmp_path / "ddp-passed").exists()


def test_config_rejects_invalid_two_stage_settings(tmp_path):
    for field, value in [
        ("projection_only_after_epochs", 0),
        ("projection_only_after_epochs", 3),
        ("projection_only_max_chunks_per_trace", 0),
        ("enable_validation", False),
    ]:
        config = tiny_config(tmp_path)
        setattr(config.trainer, field, value)
        with pytest.raises(ValueError):
            config.__post_init__()
