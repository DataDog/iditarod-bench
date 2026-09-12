from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from baselines.config import TraceEncoderConfig, load_config

REPO_ROOT = Path(__file__).parents[2]
CONFIG_PAIRS = [
    ("configs/fd/trace_only/gin.yaml", "configs/fd/trace_only/{model}.yaml"),
    ("configs/fd/trace_time_series/gin.yaml", "configs/fd/trace_time_series/{model}.yaml"),
    (
        "configs/fd/ablations/mean_diff/gin.yaml",
        "configs/fd/ablations/mean_diff/{model}.yaml",
    ),
    (
        "configs/fd/ablations/attention_diff/gin.yaml",
        "configs/fd/ablations/attention_diff/{model}.yaml",
    ),
    ("configs/lb/gin.yaml", "configs/lb/{model}.yaml"),
    ("configs/ep/gin.yaml", "configs/ep/{model}.yaml"),
    (
        "configs/tr/finetune/gin.yaml",
        "configs/tr/finetune/{model}.yaml",
    ),
]


@pytest.mark.parametrize("model", ["deepset", "set_transformer"])
@pytest.mark.parametrize("base_path,candidate_pattern", CONFIG_PAIRS)
def test_set_config_changes_only_the_gin_trace_encoder_block(
    model: str,
    base_path: str,
    candidate_pattern: str,
) -> None:
    base = _load(base_path)
    candidate_path = candidate_pattern.format(model=model)
    candidate = _load(candidate_path)
    load_config(str(REPO_ROOT / candidate_path))

    base_without_encoder = deepcopy(base)
    candidate_without_encoder = deepcopy(candidate)
    base_without_encoder.pop("trace_encoder")
    candidate_without_encoder.pop("trace_encoder")

    assert candidate_without_encoder == base_without_encoder


@pytest.mark.parametrize("model", ["deepset", "set_transformer"])
def test_set_trace_encoder_block_is_identical_across_tasks(model: str) -> None:
    blocks = [
        _load(pattern.format(model=model))["trace_encoder"]
        for _, pattern in CONFIG_PAIRS
    ]

    assert all(block == blocks[0] for block in blocks[1:])
    assert blocks[0]["output_dim"] == 128
    assert not any(key.startswith("gnn_") for key in blocks[0])
    assert "make_undirected" not in blocks[0]
    assert "use_vn" not in blocks[0]


def test_deepset_config_has_model_specific_depths() -> None:
    block = _load("configs/lb/deepset.yaml")["trace_encoder"]

    assert block["phi_num_layers"] == 4
    assert block["rho_num_layers"] == 4
    assert block["aggregation"] == "sum"


def test_set_transformer_config_has_model_specific_attention_shape() -> None:
    block = _load("configs/lb/set_transformer.yaml")["trace_encoder"]

    assert block["num_isab_layers"] == 5
    assert block["num_heads"] == 8
    assert block["num_inducing_points"] == 32


def test_set_config_rejects_graph_structure_options() -> None:
    with pytest.raises(ValueError, match="graph structure options"):
        TraceEncoderConfig(
            encoder_type="set",
            model_name="deepset",
            use_vn=False,
            make_undirected=True,
        )


def _load(path: str) -> dict:
    return yaml.safe_load((REPO_ROOT / path).read_text())
