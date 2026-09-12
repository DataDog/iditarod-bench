import os
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from baselines.config import load_config
from baselines.fd import train
from iditarod.io import dataset_path

ROOT = Path(__file__).resolve().parents[3]
FD_RECIPES = sorted((ROOT / "configs/fd").rglob("*.yaml"))
RUNNERS = {
    "majority": "_run_predict",
    "prior_random": "_run_predict",
    "pre_error_rate": "_run_predict",
    "version_error_delta": "_run_predict",
    "logreg": "_run_predict",
    "lightgbm": "_run_predict",
    "time_series_mlp": "_run_lightning_fd_time_series",
    "traces": "_run_lightning_fd_traces",
    "trace_time_series": "_run_lightning_fd_trace_time_series",
}


@pytest.fixture(autouse=True)
def offline_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("IDITAROD_RUN_NAME", "")
    monkeypatch.setenv("IDITAROD_RUN_PID", "")

    def no_network(*args, **kwargs):
        pytest.fail("Unexpected network access")

    monkeypatch.setattr(socket.socket, "connect", no_network)


@pytest.mark.parametrize("recipe", FD_RECIPES, ids=lambda p: str(p.relative_to(ROOT)))
def test_run_dispatches_every_retained_recipe(recipe, tmp_path, monkeypatch):
    config = load_config(recipe)
    config.output_dir = str(tmp_path / "run")
    config.data.download = False
    labels = pd.DataFrame({"instance_id": ["i0", "i1"], "label": [0, 1]})
    predictions = pd.DataFrame({"instance_id": ["i0", "i1"], "score": [0.1, 0.9]})
    calls = []

    def runner(name):
        def predict(received_config, *args, **kwargs):
            assert received_config is config
            calls.append((name, args, kwargs))
            result = (predictions, labels, predictions, labels)
            return result if name == "_run_predict" else (*result, None)

        return predict

    for name in set(RUNNERS.values()):
        monkeypatch.setattr(train, name, runner(name))

    result = train.run(config, ckpt_path="sentinel.ckpt")

    expected = RUNNERS[config.model.architecture]
    assert calls == [
        (expected, (), {}) if expected == "_run_predict"
        else (expected, (tmp_path / "run",), {"ckpt_path": "sentinel.ckpt"})
    ]
    assert result["f1"] == 1.0
    assert (tmp_path / "run/metrics.csv").is_file()
    assert not (tmp_path / "run/metrics_last.csv").exists()


@pytest.fixture
def local_fd_data(tmp_path):
    root = tmp_path / "manual"

    def write(parts, frame):
        path = dataset_path("fd", "FD-30s", *parts, data_root=root)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)

    time_series = []
    for split, indices in (("train", range(40)), ("test", range(40, 52))):
        labels = []
        for i in indices:
            iid = f"i{i}"
            # Several weeks and both classes allow the retained temporal validation split.
            t0 = 1_000_000_000.0 + (i // 2) * 86400 * 2
            service = f"service-{i // 2}"
            labels.append(dict(instance_id=iid, label=i % 2, service=service,
                               target_version="new", t0=t0))
            for version in ("old", "new"):
                errors = float(8 * (i % 2) if version == "new" else 1)
                time_series.append(dict(instance_id=iid, version=version, t0_index=5,
                                    target=[[10.0] * 8, [errors] * 8, [1.0] * 8,
                                            [2.0] * 8, [3.0] * 8]))
            spans = []
            for tid, offset, version in (("pre", -1, "old"), ("post", 1, "old"),
                                         ("new", 1, "new")):
                spans.append(dict(
                    trace_id=tid, span_id=f"{tid}-s", parent_id="0",
                    start_time=int((t0 + offset) * 1e9), duration=1_000_000,
                    service=service, operation_name="op", resource="resource",
                    type="Type1", span_kind="server", version=version,
                    status="error" if version == "new" and i % 2 else "ok",
                ))
            write(("traces", f"{iid}.parquet"), pd.DataFrame(spans))
        write(("labels", f"{split}.parquet"), pd.DataFrame(labels))
    write(("time_series", "time_series.parquet"), pd.DataFrame(time_series))
    return root


@pytest.mark.parametrize(
    "recipe,modality",
    [
        ("time_series_only/majority", None),
        ("time_series_only/logreg", None),
        ("time_series_only/lightgbm", None),
        ("time_series_only/time_series_mlp", "time_series"),
        ("trace_only/stv", "trace"),
        ("trace_time_series/stv", "trace_time_series"),
    ],
)
def test_cli_real_fd_predictions_and_modality(recipe, modality, local_fd_data, tmp_path):
    config = yaml.safe_load((ROOT / f"configs/fd/{recipe}.yaml").read_text())
    output = tmp_path / "run"
    config.update(seed=13, subtask="FD-30s", output_dir=str(output), run_name="tiny-fd")
    config.setdefault("data", {}).update(
        data_root=str(local_fd_data), download=False, dataloader_num_workers=0, build_workers=0,
    )
    config.setdefault("trainer", {}).update(
        devices=1, max_epochs=1, batch_size=8, accumulate_grad_batches=1,
        precision="32-true", log_every_n_steps=1,
    )
    if config["model"]["architecture"] == "lightgbm":
        # Keep the tiny CPU fixture single-threaded, including LightGBM's OpenMP pool.
        config["model"]["args"]["n_jobs"] = 1
    config_path = tmp_path / "recipe.yaml"
    config_path.write_text(yaml.safe_dump(config))
    # Pin validation hardware only. The actual CLI, datamodules and models are unmodified.
    driver = """
import runpy, socket, torch
torch.cuda.is_available = lambda: False
torch.backends.mps.is_available = lambda: False
def no_network(*args, **kwargs):
    raise RuntimeError('Network disabled for FD CLI fixture')
socket.socket.connect = no_network
runpy.run_module('baselines', run_name='__main__')
"""
    result = subprocess.run(
        [sys.executable, "-c", driver, "train", "--config", str(config_path)],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(ROOT), HF_HUB_OFFLINE="1",
                 TRANSFORMERS_OFFLINE="1", AWS_EC2_METADATA_DISABLED="true",
                 OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
        capture_output=True, text=True, timeout=90,
    )
    (tmp_path / "cli.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr
    predictions = pd.read_csv(output / "predictions.csv")
    assert len(predictions) == 12
    assert set(predictions.instance_id) == {f"i{i}" for i in range(40, 52)}
    assert np.isfinite(predictions.score).all()
    assert predictions.score.between(0, 1).all()
    metrics = pd.read_csv(output / "metrics.csv")
    assert np.isfinite(metrics.threshold).all()
    assert metrics.iloc[0]["n"] == 12
    saved_config = yaml.safe_load((output / "config.yaml").read_text())
    assert saved_config["model"]["architecture"] == config["model"]["architecture"]
    assert not (output / "checkpoints.json").exists()
    checkpoint_path = output / "checkpoints/best.ckpt"
    if modality is None:
        assert not checkpoint_path.exists()
        assert not (output / "metrics_last.csv").exists()
    else:
        checkpoint = torch.load(checkpoint_path, weights_only=False, map_location="cpu")
        assert checkpoint["hyper_parameters"]["modality"] == modality
        has_trace = any(key.startswith("trace.") for key in checkpoint["state_dict"])
        assert has_trace == (modality != "time_series")
        assert (output / "history.csv").is_file()
        assert (output / "metrics_last.csv").is_file()
        selection = next(
            state for key, state in checkpoint["callbacks"].items()
            if key.startswith("ModelCheckpoint")
        )
        assert selection["best_model_path"] == str(checkpoint_path)
        if saved_config["trainer"]["monitor"] in (None, "none", "None", ""):
            assert selection["best_model_score"] is None
        else:
            assert torch.isfinite(selection["best_model_score"])
        assert (output / "checkpoints/last.ckpt").is_file()
