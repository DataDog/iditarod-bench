"""Public EmbeddingGemma recipes resolve without remote orchestration fields."""

from dataclasses import asdict
from pathlib import Path
import os
import shlex
import subprocess
import sys

import pytest
import yaml

from baselines.config import load_config

ROOT = Path(__file__).resolve().parents[1]
RECIPES = (
    "configs/ep/embeddinggemma.yaml",
    "configs/lb/embeddinggemma.yaml",
    "configs/fd/trace_only/embeddinggemma.yaml",
    "configs/fd/trace_time_series/embeddinggemma.yaml",
    "configs/fd/ablations/attention_diff/embeddinggemma.yaml",
    "configs/fd/ablations/mean_diff/embeddinggemma.yaml",
    "configs/tr/probing/embeddinggemma.yaml",
)
PRIVATE_FIELDS = {
    "hf_model_source", "num_workers", "max_failures", "gpus_per_worker", "cpus_per_worker",
    "s3_sync_every_n_epochs", "ray_checkpoint_every_n_epochs", "use_s3_cache",
}


def assert_resolved(raw, resolved):
    for key, value in raw.items():
        assert key not in PRIVATE_FIELDS
        assert key in resolved
        if isinstance(value, dict):
            assert_resolved(value, resolved[key])
        else:
            assert value == resolved[key], key


def test_embeddinggemma_exact_seven_public_recipe_locations():
    assert {str(path.relative_to(ROOT)) for path in (ROOT / "configs").rglob("*embeddinggemma*.yaml")} == set(RECIPES)
    assert len(list((ROOT / "configs").rglob("*.yaml"))) == 151


@pytest.mark.parametrize("recipe", RECIPES)
def test_embeddinggemma_recipe_preserves_scientific_settings_and_public_sources(recipe):
    raw = yaml.safe_load((ROOT / recipe).read_text())
    config = load_config(ROOT / recipe)
    assert_resolved(raw, asdict(config))
    encoder, trainer, data = config.trace_encoder, config.trainer, config.data
    assert config.seed == 42
    assert encoder.encoder_type == "language" and encoder.model_name == "google/embeddinggemma-300m"
    assert encoder.freeze and encoder.chunking and encoder.use_embedding_cache
    assert (encoder.max_length, encoder.chunk_size, encoder.overlap) == (2048, 2048, 256)
    assert (encoder.token_pool, encoder.doc_pool, encoder.max_forward_batch) == ("mean", "weighted_mean", 8)
    assert trainer.devices == 1 and trainer.precision == "bf16-mixed"
    assert data.val_ratio == 0.15
    if config.task in ("ep", "lb"):
        assert data.train_source == "datadog" and data.test_sources == ["datadog", "uber"]
        assert config.model.loss == "weighted_cross_entropy"
        assert (trainer.batch_size, trainer.accumulate_grad_batches, trainer.lr) == (8, 2, 0.001)
        assert trainer.max_epochs == 50
        if config.task == "lb":
            assert data.intrinsic_val_split == "root_service_disjoint" and data.min_root_service_val_services == 4
    elif config.task == "fd":
        assert config.subtask == "FD-1m" and config.model.loss == "weighted_bce"
        assert (trainer.batch_size, trainer.accumulate_grad_batches, trainer.lr) == (4, 32, 0.003)
        assert trainer.max_epochs == 100 and trainer.weight_decay == 0.5
        assert (data.traces_per_cell, data.val_split, data.val_temporal_weeks) == (128, "temporal", 2.0)
    else:
        assert config.B == 1 and config.model.loss == "margin_ranking"
        assert config.model.shared_weights and config.model.query_freeze
        assert config.model.query_model_name is None and config.model.similarity == "cosine"
        assert (trainer.batch_size, trainer.lr, trainer.max_epochs) == (32, 0.0001, 50)
        assert data.max_pairs_per_query == 200 and data.dataloader_num_workers == 16
    if config.task != "tr":
        assert encoder.batching_strategy == "chunk_balanced" and encoder.tokenizer_batch_size == 8


@pytest.mark.parametrize("recipe", RECIPES)
def test_embeddinggemma_recipe_cli_print_config_is_offline(recipe, tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "baselines", "train", "--config", str(ROOT / recipe), "--print-config"],
        cwd=tmp_path, capture_output=True, text=True, timeout=30,
        env=dict(os.environ, PYTHONPATH=str(ROOT), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1"),
    )
    assert result.returncode == 0, result.stderr
    assert yaml.safe_load(result.stdout)["trace_encoder"]["model_name"] == "google/embeddinggemma-300m"
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("task,axis", [("ep", []), ("lb", []), ("tr", ["--B", "1"]), ("fd", ["--subtask", "FD-1m"])])
def test_embeddinggemma_existing_launchers_discover_all_new_recipes(task, axis):
    result = subprocess.run(
        ["bash", str(ROOT / f"scripts/run_{task}.sh"), *axis, "--dry-run"],
        cwd=ROOT, capture_output=True, text=True, timeout=30,
        env=dict(os.environ, PYTHON="/no interpreter for dry-run"),
    )
    assert result.returncode == 0, result.stderr
    found = []
    for line in result.stdout.splitlines():
        args = shlex.split(line)
        recipe = args[args.index("--config") + 1]
        if "embeddinggemma" in recipe:
            found.append((recipe, int(args[args.index("--seed") + 1])))
    assert sorted(found) == sorted(
        (recipe, seed) for recipe in RECIPES if recipe.startswith(f"configs/{task}/")
        for seed in (13, 75, 142, 271, 404)
    )


def test_embeddinggemma_readme_identifies_embedding_model_and_gated_access():
    readme = (ROOT / "README.md").read_text()
    assert "EmbeddingGemma (`google/embeddinggemma-300m`) is an embedding encoder, not a generative baseline." in readme
    assert "Hugging Face access is gated" in readme and "Gemma terms" in readme
    assert "existing local model directory" in readme
