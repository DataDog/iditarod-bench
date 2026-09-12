from pathlib import Path

import pytest
import yaml

from baselines.config import Config, load_config
from baselines.intrinsic.tasks import INTRINSIC_TASKS

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATHS = sorted(
    path
    for task in ("tr", "fd", "ep", "lb")
    for path in (ROOT / "configs" / task).rglob("*.yaml")
)


@pytest.mark.parametrize("path", CONFIG_PATHS, ids=lambda p: str(p.relative_to(ROOT)))
def test_public_recipe_parses_with_explicit_task_and_no_remote_fields(path):
    raw = yaml.safe_load(path.read_text())
    config = load_config(str(path))

    assert config.task == path.relative_to(ROOT / "configs").parts[0]
    assert config.data.version is not None
    assert config.trainer.batch_size > 0
    assert config.trainer.accumulate_grad_batches > 0
    for section in (raw, raw.get("trainer", {}), raw.get("data", {})):
        assert not set(section) & {
            "hf_model_source",
            "num_workers",
            "max_failures",
            "gpus_per_worker",
            "cpus_per_worker",
            "s3_sync_every_n_epochs",
            "ray_checkpoint_every_n_epochs",
            "use_s3_cache",
        }
    if config.task == "tr" and config.trace_encoder.encoder_type != "language":
        assert config.model.query_model_name == "Qwen/Qwen3-Embedding-4B"
    if path.stem == "san":
        assert config.trace_encoder.model_name == "san"
        assert config.trace_encoder.pooling == "sum"


def test_intrinsic_registry_preserves_released_class_order():
    assert set(INTRINSIC_TASKS) == {"ep", "lb"}
    assert INTRINSIC_TASKS["ep"].classes == ("isolated", "propagated", "no_error")
    assert INTRINSIC_TASKS["lb"].classes == ("no_bottleneck", "has_bottleneck")
    with pytest.raises(ValueError, match="Unknown task"):
        Config(task="eo")


def test_flat_recipe_tree_retains_controls_and_pooling_ablations():
    assert {
        p.name
        for p in (ROOT / "configs/tr").iterdir()
        if p.is_dir() and any(p.glob("*.yaml"))
    } == {"zeroshot", "probing", "finetune"}
    assert {p.stem for p in (ROOT / "configs/fd/time_series_only").glob("*.yaml")} == {
        "pre_error_rate",
        "version_error_delta",
        "lightgbm",
        "logreg",
        "time_series_mlp",
        "majority",
        "prior_random",
    }
    assert not (ROOT / "configs/fd/metric_only").exists()
    assert not (ROOT / "configs/fd/metric_trace").exists()
    for family in ("trace_time_series", "trace_only"):
        names = {p.stem for p in (ROOT / "configs/fd" / family).glob("*.yaml")}
        assert {
            "handcrafted",
            "trace_zero",
            "trace_noise",
            "trace_module_noise",
        } <= names
    for variant in ("mean_diff", "attention_diff"):
        assert (ROOT / "configs/fd/ablations" / variant / "san.yaml").is_file()
