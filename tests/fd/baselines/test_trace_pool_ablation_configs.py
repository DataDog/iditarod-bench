from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from baselines.config import load_config

ROOT = Path(__file__).parents[3]
BASE_DIR = ROOT / "configs/fd/trace_time_series"
ABLATION_DIR = ROOT / "configs/fd/ablations"
MODELS = {
    "dagformer",
    "dagnn",
    "gatv2",
    "gcn",
    "gin",
    "graphormer",
    "gt",
    "handcrafted",
    "minilm",
    "embeddinggemma",
    "pace",
    "qwen",
    "san",
    "scpv",
    "stv",
    "trace_zero",
    "deepset",
    "set_transformer",
}
TAIL_KEYS = {
    "set_pool_top_k",
    "set_pool_side",
    "set_pool_reference",
    "tail_exceedance_q",
    "tail_exceedance_side",
    "tail_exceedance_level_agg",
    "tail_exceedance_tau",
}


@pytest.mark.parametrize("variant", ["mean_diff", "attention_diff"])
def test_ablation_directory_has_exactly_the_selected_encoder_configs(variant):
    assert {path.stem for path in (ABLATION_DIR / variant).glob("*.yaml")} == MODELS


@pytest.mark.parametrize("variant", ["mean_diff", "attention_diff"])
@pytest.mark.parametrize("model", sorted(MODELS))
def test_ablation_changes_only_the_pool_cross_cell_and_experiment(variant, model):
    path = ABLATION_DIR / variant / f"{model}.yaml"
    baseline = _load(BASE_DIR / f"{model}.yaml")
    candidate = _load(path)
    load_config(str(path))
    expected = deepcopy(baseline)
    expected["experiment_name"] = "trace-pooling-ablation"
    args = expected["model"]["args"]
    for key in TAIL_KEYS:
        args.pop(key, None)
    args["trace_cross_cell"] = "reference_diff"
    if variant == "mean_diff":
        args["set_pool"] = "mean"
    else:
        args["set_pool"] = "attention"
        args["set_pool_out"] = 25
        args["set_pool_dropout"] = 0.1

    assert candidate == expected
    assert candidate["model"]["architecture"] == "trace_time_series"


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text())
