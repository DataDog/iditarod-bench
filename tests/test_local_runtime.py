import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import lightning as L
import pandas as pd
import pytest
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from baselines.tr.callbacks import TRPredictionWriter
from baselines.config import Config, load_config, local_results_dir
from baselines.run_utils import LocalHistory, build_trainer, init_run, resolve_model


@pytest.fixture(autouse=True)
def offline_cpu(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("IDITAROD_RUN_NAME", "")
    monkeypatch.setenv("IDITAROD_RUN_PID", "")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    from iditarod import io

    monkeypatch.setattr(
        io, "_read_remote_parquet", lambda *a, **k: pytest.fail("Unexpected network access")
    )


class TinyDataModule(L.LightningDataModule):
    def __init__(self, task, **kwargs):
        super().__init__()
        self.task = task
        self.feature_dim, self.n_scalars, self.pos_weight = 1, 0, 1.0
        self.cells_used = ("baseline_pre", "baseline_post", "new_post")
        self.cache_dir = Path("unused")
        self.queries_df = pd.DataFrame(
            {"query_id": ["q0", "q1"], "taxonomy": ["rum", "rum"]}
        )
        self.test_qrels_df = pd.DataFrame(
            {
                "query_id": ["q0", "q0", "q1", "q1"],
                "trace_id": ["t0", "t1", "t0", "t1"],
                "relevance": [0, 3, 0, 3],
            }
        )
        if task == "fd":
            labels = {"instance_id": [f"i{i}" for i in range(4)], "label": [0, 1, 0, 1]}
        else:
            classes = (
                ("isolated", "propagated", "no_error")
                if task == "ep"
                else ("no_bottleneck", "has_bottleneck")
            )
            labels = {
                "trace_id": [f"t{i}" for i in range(4)],
                "source": ["datadog"] * 4,
                "label": [classes[i % len(classes)] for i in range(4)],
            }
        self.val_labels_df = pd.DataFrame(labels)
        self.test_labels_df = pd.DataFrame(labels)

    def setup(self, stage=None):
        pass

    def _local_cache_dir(self):
        return Path("unused")

    def _embedding_cache_root(self, *args):
        return Path("unused_embeddings")

    def train_dataloader(self):
        return DataLoader(
            TensorDataset(torch.arange(4, dtype=torch.float32).reshape(-1, 1)),
            batch_size=2,
        )

    def val_dataloader(self):
        return self.train_dataloader()

    def predict_dataloader(self):
        if self.task != "tr":
            return self.train_dataloader()
        return DataLoader(
            list(range(4)),
            batch_size=2,
            collate_fn=lambda ids: SimpleNamespace(
                query_ids=[f"q{i // 2}" for i in ids],
                trace_ids=[f"t{i % 2}" for i in ids],
                values=torch.tensor(ids, dtype=torch.float32),
            ),
        )


class TinyModel(L.LightningModule):
    def __init__(self, task="fd", **kwargs):
        super().__init__()
        self.task = task
        self.weight = torch.nn.Parameter(torch.tensor(0.5))
        self._last_predict_df = None
        self._records = []

    def training_step(self, batch, batch_idx):
        loss = ((self.weight * batch[0] - 1) ** 2).mean()
        self.log("train/loss", loss, on_step=True, on_epoch=True)
        return loss

    def on_train_epoch_end(self):
        self.log("train/epoch_marker", float(self.current_epoch))

    def validation_step(self, batch, batch_idx):
        # Deliberately prefer the first trained epoch, allowing best vs last to diverge.
        self.log(
            "val/score", 1.0 / (1 + self.current_epoch), on_epoch=True, batch_size=2
        )

    def configure_optimizers(self):
        optimizer = torch.optim.SGD(self.parameters(), lr=0.01)
        return {
            "optimizer": optimizer,
            "lr_scheduler": torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.9),
        }

    def on_predict_epoch_start(self):
        self._records = []

    def predict_step(self, batch, batch_idx):
        if self.task == "tr":
            return batch.values * self.weight
        values = batch[0].flatten()
        for value in values:
            i = int(value)
            if self.task == "fd":
                self._records.append(
                    {
                        "instance_id": f"i{i}",
                        "score": float(torch.sigmoid(self.weight * value)),
                    }
                )
            else:
                classes = (
                    ("isolated", "propagated", "no_error")
                    if self.task == "ep"
                    else ("no_bottleneck", "has_bottleneck")
                )
                self._records.append(
                    {
                        "trace_id": f"t{i}",
                        **{f"prob_{c}": 1 / len(classes) for c in classes},
                    }
                )

    def on_predict_epoch_end(self):
        self._last_predict_df = pd.DataFrame(self._records)


@pytest.mark.parametrize(
    "task,monitor",
    [
        ("tr", "val/score"),
        ("fd", "val/score"),
        ("fd", "none"),
        ("ep", "val/score"),
        ("lb", "val/score"),
    ],
)
def test_task_train_predict_artifacts_and_native_checkpoint_continuation(
    task, monitor, tmp_path, monkeypatch
):
    import importlib

    module = importlib.import_module(
        f"baselines.{task if task in ('tr', 'fd') else 'intrinsic'}.train"
    )
    dm = TinyDataModule(task)
    if task == "tr":
        monkeypatch.setattr(module, "TRDataModule", lambda **kw: dm)
        monkeypatch.setattr(module, "TRDualEncoder", lambda **kw: TinyModel(task))
        monkeypatch.setattr(module, "build_trace_dataset", lambda *args: None)
    elif task == "fd":
        monkeypatch.setattr(module, "_build_datamodule", lambda *args: dm)
        monkeypatch.setattr(module, "FDClassifier", lambda **kw: TinyModel(task))
    else:
        monkeypatch.setattr(module, "IntrinsicDataModule", lambda **kw: dm)
        monkeypatch.setattr(module, "IntrinsicClassifier", lambda **kw: TinyModel(task))
    config = Config.from_dict(
        {
            "task": task,
            "run_name": "tiny",
            "seed": 13,
            "output_dir": str(tmp_path / "run"),
            "data": {"download": False},
            "model": {
                "architecture": (
                    "dual_encoder"
                    if task == "tr"
                    else "time_series_mlp" if task == "fd" else "trace_classifier"
                )
            },
            "trainer": {
                "max_epochs": 1,
                "monitor": monitor,
                "monitor_mode": "max",
                "log_every_n_steps": 1,
            },
        }
    )
    prediction_checkpoints = []
    native_predict = L.Trainer.predict

    def record_predict(trainer, *args, **kwargs):
        # Snapshot the native selection before predict restores callback state.
        callback = trainer.checkpoint_callback
        best_path, best_score = callback.best_model_path, callback.best_model_score
        predictions = native_predict(trainer, *args, **kwargs)
        prediction_checkpoints.append((trainer.ckpt_path, best_path, best_score))
        return predictions

    monkeypatch.setattr(L.Trainer, "predict", record_predict)
    results = module.run(config)
    out = local_results_dir(config)
    assert results
    assert yaml.safe_load((out / "config.yaml").read_text())["seed"] == 13
    assert (out / "predictions.csv").is_file()
    assert (out / "metrics.csv").is_file()
    assert (out / "checkpoints" / "best.ckpt").is_file()
    assert (out / "checkpoints" / "last.ckpt").is_file()
    history = pd.read_csv(out / "history.csv")
    assert "lr/0/0" in set(history.metric)
    assert set(history.loc[history.phase.eq("initial"), "epoch"]) == {-1}
    assert not (out / "checkpoints.json").exists()
    selected, best_path, best_score = prediction_checkpoints[0]
    assert selected == best_path == str(out / "checkpoints" / "best.ckpt")
    assert best_score == (None if monitor == "none" else 1.0)
    assert [Path(path).name for path, _, _ in prediction_checkpoints] == (
        ["best.ckpt", "best.ckpt", "last.ckpt", "last.ckpt"]
        if task == "fd" else ["best.ckpt"]
    )
    prediction_checkpoints.clear()
    resumed = load_config(str(out / "config.yaml"))
    ckpt = str(out / "checkpoints" / "last.ckpt")
    resumed.trainer.max_epochs = 2
    module.run(resumed, ckpt_path=ckpt)
    assert not (out / "checkpoints.json").exists()
    assert prediction_checkpoints[0][0] == str(out / "checkpoints" / "best.ckpt")
    if task == "fd":
        assert [Path(path).name for path, _, _ in prediction_checkpoints] == [
            "best.ckpt", "best.ckpt", "last.ckpt", "last.ckpt",
        ]
    after = pd.read_csv(out / "history.csv")
    assert len(after) > len(history)
    epoch_rows = after.loc[
        after.phase.eq("train") & after.metric.eq("train/epoch_marker")
    ]
    assert epoch_rows.epoch.tolist() == [0, 1]
    assert epoch_rows.value.tolist() == [0.0, 1.0]
    pd.testing.assert_frame_equal(after.iloc[: len(history)], history)
    assert len(after.loc[after.phase.eq("initial")]) == len(
        history.loc[history.phase.eq("initial")]
    )
    checkpoint = torch.load(out / "checkpoints" / "last.ckpt", weights_only=False)
    assert checkpoint["loops"]["fit_loop"]["epoch_progress"]["total"]["processed"] == 2
    assert checkpoint["global_step"] == 4
    assert checkpoint["optimizer_states"]
    if monitor != "none":
        best = torch.load(out / "checkpoints" / "best.ckpt", weights_only=False)
        assert not torch.equal(
            best["state_dict"]["weight"], checkpoint["state_dict"]["weight"]
        )
    assert yaml.safe_load((out / "config.yaml").read_text())["resumed"]
    if task == "fd":
        assert "threshold" in pd.read_csv(out / "metrics.csv")
        assert "threshold" in pd.read_csv(out / "metrics_last.csv")
        assert (out / "checkpoints" / "last-v1.ckpt").exists() is False
    assert not list(out.rglob("events.out.tfevents*"))
    assert not (out / "lightning_logs").exists()


def test_tr_prediction_writer_merges_padding_without_losing_real_ids(tmp_path):
    barriers = []

    def trainer(rank):
        return SimpleNamespace(
            global_rank=rank,
            is_global_zero=rank == 0,
            world_size=2,
            strategy=SimpleNamespace(barrier=barriers.append),
            predict_dataloaders=SimpleNamespace(dataset=[0, 1, 2]),
        )

    worker = TRPredictionWriter(tmp_path)
    worker._batch_query_ids, worker._batch_trace_ids = ["q", "q"], ["t1", "t0"]
    worker.write_on_epoch_end(
        trainer(1), None, [[torch.tensor([0.2, 0.1])]], [[[1, 0]]]
    )
    assert not (tmp_path / "predictions.csv").exists()
    leader = TRPredictionWriter(tmp_path)
    leader._batch_query_ids, leader._batch_trace_ids = ["q", "q"], ["t0", "t2"]
    leader.write_on_epoch_end(
        trainer(0), None, [[torch.tensor([0.1, 0.3])]], [[[0, 2]]]
    )
    assert set(pd.read_csv(leader.output_path).trace_id) == {"t0", "t1", "t2"}
    assert len(barriers) == 2
    assert not (tmp_path / "_predict_shards").exists()


def test_local_paths_and_rank_zero_history(tmp_path):
    config = Config.from_dict({"run_name": "local"})
    out = init_run(config)
    assert out.is_relative_to(tmp_path / "results")
    fresh = Config.from_dict(
        {
            "task": "ep",
            "model": {"architecture": "majority"},
            "data": {"train_source": "uber"},
        }
    )
    assert "train-uber" in fresh.run_name
    trainer = build_trainer(config, [])
    assert trainer.logger is None
    assert not trainer.loggers
    history = LocalHistory(tmp_path / "rank1")
    reads = []

    class RankOneTrainer:
        is_global_zero = False
        sanity_checking = False

        @property
        def callback_metrics(self):
            reads.append("materialized")
            return {"train/loss": 0.5}

    history._write(RankOneTrainer(), "train")
    assert reads == ["materialized"]
    assert not history.path.exists()
    local_model = tmp_path / "model"
    local_model.mkdir()
    assert resolve_model(str(local_model)) == str(local_model)
    assert resolve_model("all-MiniLM-L6-v2") == "sentence-transformers/all-MiniLM-L6-v2"
    with pytest.raises(ValueError, match="no pinned revision"):
        resolve_model("org/public-model")
    with pytest.raises(ValueError, match="remote URIs"):
        resolve_model("s3://private/model")


def test_cli_help_and_config_with_private_imports_and_network_disabled(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    (tmp_path / "sitecustomize.py").write_text(
        """
import importlib.abc, importlib.util, sys, socket
blocked = {'ray', 'ddray', 'mlflow', 'boto3', 'botocore', 'ddtrace', 'tensorboard', 'tensorboardX', 'lightgbm'}
def is_blocked(name):
    return name.split('.')[0] in blocked or name in {'iditarod.utils', 'iditarod.openai_client'}
class BlockPrivate(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if is_blocked(fullname):
            raise RuntimeError('Private/external integration imported: ' + fullname)
sys.meta_path.insert(0, BlockPrivate())
# Public libraries may probe optional packages without importing them. Report
# those packages as unavailable while still rejecting every actual import.
original_find_spec = importlib.util.find_spec
def find_spec(name, package=None):
    return None if is_blocked(name) else original_find_spec(name, package)
importlib.util.find_spec = find_spec
for name in blocked:
    assert importlib.util.find_spec(name) is None
    try:
        importlib.import_module(name)
    except RuntimeError as error:
        assert str(error) == 'Private/external integration imported: ' + name
    else:
        raise AssertionError('Import guard did not block ' + name)
assert not any(is_blocked(name) for name in sys.modules)
def fail(*args, **kwargs):
    raise RuntimeError('Network disabled')
socket.socket.connect = fail
"""
    )
    config_path = tmp_path / "recipe.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {"task": "fd", "model": {"architecture": "time_series_mlp"}, "seed": 13}
        )
    )
    env = dict(
        os.environ,
        PYTHONPATH=f"{tmp_path}{os.pathsep}{repo}",
        PYTHONDONTWRITEBYTECODE="1",
    )
    for args in (
        ["--help"],
        ["train", "--help"],
        ["train", "--config", str(config_path), "--offline", "--print-config"],
    ):
        result = subprocess.run(
            [sys.executable, "-m", "baselines", *args],
            cwd=tmp_path,
            env=env,
            text=True,
            capture_output=True,
        )
        assert result.returncode == 0, result.stderr
        assert "Error in sitecustomize" not in result.stderr
        assert "--num-workers" not in result.stdout
        assert "--hf-model-source" not in result.stdout
    parsed = yaml.safe_load(result.stdout)
    assert parsed["seed"] == 13
    assert parsed["data"]["download"] is False
    assert "hf_model_source" not in parsed
    assert "use_s3_cache" not in parsed["data"]


@pytest.mark.parametrize("explicit_name", [False, True])
def test_native_cpu_ddp_cli_uses_rank_shared_run_directories(tmp_path, explicit_name):
    repo = Path(__file__).resolve().parents[1]
    driver = tmp_path / "ddp_driver.py"
    driver.write_text(
        """
import os, runpy, torch
from pathlib import Path
import baselines.tr.train as tr
fixtures = runpy.run_path(str(Path(os.environ['IDITAROD_TEST_REPO']) / 'tests/test_local_runtime.py'))
tr.TRDataModule = lambda **kw: fixtures['TinyDataModule']('tr')
tr.TRDualEncoder = lambda **kw: fixtures['TinyModel']('tr')
tr.build_trace_dataset = lambda *args: None
import json
from baselines.config import local_results_dir
original_run = tr.run
def record_run(config):
    out = local_results_dir(config)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"rank{os.environ.get('LOCAL_RANK', '0')}.json").write_text(json.dumps({
        'seed': torch.initial_seed(), 'workers': os.environ.get('PL_SEED_WORKERS'),
        'run_name': config.run_name,
    }))
    return original_run(config)
tr.run = record_run
# Different clocks prove generated names come from the parent, not coincident timing.
import baselines.config as configs
from datetime import datetime
class RankClock:
    @staticmethod
    def now():
        return datetime(2026, 1, 1, 0, int(os.environ.get('LOCAL_RANK', '0')))
configs.datetime = RankClock
torch.cuda.is_available = lambda: False
torch.backends.mps.is_available = lambda: False
from baselines.__main__ import main
main()
"""
    )
    recipes = []
    for name, seed in (("first", 13), ("second", 75)):
        recipe = tmp_path / f"{name}.yaml"
        recipe.write_text(
            yaml.safe_dump(
                {
                    "task": "tr",
                    "run_name": name if explicit_name else None,
                    "run_name_suffix": f"{name}_seed{seed}",
                    "seed": seed,
                    "trainer": {
                        "max_epochs": 1,
                        "devices": 2,
                        "monitor": "val/score",
                        "monitor_mode": "max",
                        "dist_timeout_s": 30,
                        "log_every_n_steps": 1,
                    },
                    "data": {"download": False},
                }
            )
        )
        recipes.append(str(recipe))
    env = dict(
        os.environ,
        PYTHONPATH=str(repo),
        IDITAROD_TEST_REPO=str(repo),
        PYTHONDONTWRITEBYTECODE="1",
    )
    for recipe in recipes:
        result = subprocess.run(
            [sys.executable, str(driver), "train", "--config", recipe],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=75,
        )
        assert result.returncode == 0, result.stdout + result.stderr
    saved = sorted((tmp_path / "results").rglob("config.yaml"))
    assert len(saved) == 2
    assert {yaml.safe_load(path.read_text())["seed"] for path in saved} == {13, 75}
    for path in saved:
        out = path.parent
        config = yaml.safe_load(path.read_text())
        assert config["output_dir"] == str(out)
        assert config["data"]["data_root"] == str(tmp_path / "data")
        for rank in (0, 1):
            recorded = json.loads((out / f"rank{rank}.json").read_text())
            assert recorded == {
                "seed": config["seed"], "workers": "1", "run_name": out.name,
            }
        predictions = pd.read_csv(out / "predictions.csv")
        assert len(predictions) == 4
        assert not predictions.duplicated(["query_id", "trace_id"]).any()
        assert not (out / "_predict_shards").exists()
        history = pd.read_csv(out / "history.csv")
        assert not history.duplicated(["phase", "epoch", "step", "metric"]).any()
        assert (out / "checkpoints" / "last.ckpt").exists()


def test_native_fsdp_strategy_and_trainer_settings_are_preserved(monkeypatch):
    captured = {}
    sentinel = object()

    def fsdp(**kwargs):
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(L.pytorch.strategies, "FSDPStrategy", fsdp)
    monkeypatch.setattr(L, "Trainer", lambda **kwargs: kwargs)
    config = Config.from_dict(
        {
            "trainer": {
                "strategy": "fsdp",
                "devices": [0, 1],
                "dist_timeout_s": 27,
                "accumulate_grad_batches": 3,
                "precision": "bf16-mixed",
            }
        }
    )
    trainer = build_trainer(config, [])
    assert trainer["strategy"] is sentinel
    assert trainer["devices"] == [0, 1]
    assert trainer["logger"] is False
    assert trainer["accumulate_grad_batches"] == 3
    assert trainer["precision"] == "bf16-mixed"
    assert captured["timeout"].total_seconds() == 27
    assert captured["auto_wrap_policy"].keywords == {"min_num_params": 1_000_000}


def test_resolve_model_local_alias_allowlist_and_lru_without_probes(tmp_path, monkeypatch):
    from transformers import AutoConfig

    from baselines.hf_revision import HF_REVISIONS

    monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *a, **kw: pytest.fail("HF probe"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    local = tmp_path / "model"
    local.mkdir()
    resolve_model.cache_clear()
    try:
        for name in ("~/model", "model", str(local)):
            assert resolve_model(name) == str(local.resolve())
        for name in HF_REVISIONS:
            assert resolve_model(name) == name
        for name in ("s3://model", "https://model"):
            with pytest.raises(ValueError, match="remote URIs"):
                resolve_model(name)
        for name in ("bare", "org/model", "org/missing", "missing"):
            with pytest.raises(ValueError, match="no pinned revision"):
                resolve_model(name)
        for _ in range(3):
            assert resolve_model("all-MiniLM-L6-v2") == "sentence-transformers/all-MiniLM-L6-v2"
        info = resolve_model.cache_info()
        assert info.maxsize == 32 and info.hits == 2
        resolve_model.cache_clear()
        # Existing directories still take precedence over the remote alias.
        alias = tmp_path / "all-MiniLM-L6-v2"
        alias.mkdir()
        assert resolve_model(alias.name) == str(alias.resolve())
        resolve_model.cache_clear()
        for index in range(33):
            (tmp_path / f"local-{index}").mkdir()
            resolve_model(f"local-{index}")
        assert resolve_model.cache_info().currsize == 32
        before = resolve_model.cache_info()
        resolve_model("local-1")  # Still cached.
        assert resolve_model.cache_info().hits == before.hits + 1
        resolve_model("local-0")  # Least-recently-used entry was evicted.
        assert resolve_model.cache_info().misses == before.misses + 1
    finally:
        resolve_model.cache_clear()


@pytest.mark.parametrize("first", [
    "baselines.__main__", "baselines.run_utils", "baselines.tr.datamodule",
    "baselines.trace_encoder.data.language",
    "baselines.trace_encoder.models.language_encoder.language",
    "baselines.tr.callbacks",
])
def test_relocated_modules_cold_import_without_model_or_network_access(tmp_path, first):
    repo = Path(__file__).resolve().parents[1]
    code = """
import importlib, socket

def fail(*args, **kwargs):
    raise RuntimeError('Unexpected model or network access')
socket.socket.connect = fail
from transformers import AutoConfig, AutoModel, AutoTokenizer
for cls in (AutoConfig, AutoModel, AutoTokenizer):
    cls.from_pretrained = fail
modules = [FIRST, 'baselines.run_utils', 'baselines.tr.datamodule',
    'baselines.trace_encoder.data.language',
    'baselines.trace_encoder.models.language_encoder.language', 'baselines.tr.callbacks']
for name in modules:
    importlib.import_module(name)
from baselines.run_utils import resolve_model
for name in modules:
    module = importlib.import_module(name)
    if hasattr(module, 'resolve_model'):
        assert module.resolve_model is resolve_model
assert resolve_model.cache_info().currsize == 0
print('cold imports passed:', FIRST)
""".replace("FIRST", repr(first))
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(repo), PYTHONDONTWRITEBYTECODE="1"),
        capture_output=True, text=True, timeout=40,
    )
    assert result.returncode == 0, result.stdout + result.stderr
