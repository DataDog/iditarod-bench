from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from baselines.config import load_config


REPO_ROOT = Path(__file__).parents[3]
FD_CONFIG_ROOT = REPO_ROOT / "configs" / "fd"
TR_FINETUNE_ROOT = REPO_ROOT / "configs" / "tr" / "finetune"

TR_REFERENCES = {
    "stv": "stv",
    "scpv": "scpv",
    "gcn": "gcn",
    "gatv2": "gatv2",
    "gin": "gin",
    "graphormer": "graphormer",
    "san": "san",
    "gt": "gt",
    "dagnn": "dagnn",
    "pace": "pace",
    "dagformer": "dagformer",
    "deepset": "deepset",
    "set_transformer": "set_transformer",
}
LANGUAGE_ENCODERS = ("minilm", "qwen", "embeddinggemma")
ALL_ENCODERS = tuple(TR_REFERENCES) + LANGUAGE_ENCODERS
BATCH_ONE_ENCODERS = {"graphormer", "pace", "san", "dagformer"}

TRAINER_SHAPES = {
    "stv": ("32-true", 4, 32),
    "scpv": ("32-true", 4, 32),
    "gcn": ("32-true", 4, 32),
    "gatv2": ("32-true", 4, 32),
    "gin": ("32-true", 4, 32),
    "graphormer": ("32-true", 1, 128),
    "san": ("32-true", 1, 128),
    "gt": ("bf16-mixed", 4, 32),
    "dagnn": ("bf16-mixed", 4, 32),
    "pace": ("32-true", 1, 128),
    "dagformer": ("bf16-mixed", 1, 128),
    "deepset": ("32-true", 4, 32),
    "set_transformer": ("32-true", 4, 32),
    "minilm": ("bf16-mixed", 4, 32),
    "qwen": ("bf16-mixed", 4, 32),
    "embeddinggemma": ("bf16-mixed", 4, 32),
}

TRAINER_LEARNING_RATES = {
    "graphormer": 0.00001,
    "pace": 0.00001,
    "san": 0.00001,
    "gt": 0.0007,
    "dagformer": 0.0003,
}


@pytest.mark.parametrize("encoder", ALL_ENCODERS)
def test_fd_encoder_has_matching_trace_time_series_and_trace_only_configs(encoder: str) -> None:
    time_series = _load_raw(FD_CONFIG_ROOT / "trace_time_series" / f"{encoder}.yaml")
    trace = _load_raw(FD_CONFIG_ROOT / "trace_only" / f"{encoder}.yaml")

    load_config(str(FD_CONFIG_ROOT / "trace_time_series" / f"{encoder}.yaml"))
    load_config(str(FD_CONFIG_ROOT / "trace_only" / f"{encoder}.yaml"))

    assert time_series["model"]["architecture"] == "trace_time_series"
    assert trace["model"]["architecture"] == "traces"
    assert time_series["trace_encoder"] == trace["trace_encoder"]
    assert time_series["trainer"] == trace["trainer"]
    assert time_series["data"] == trace["data"]

    time_series_args = deepcopy(time_series["model"]["args"])
    assert time_series_args.pop("input_norm") is True
    assert time_series_args.pop("time_series_norm") == "standard"
    assert time_series_args == trace["model"]["args"]
    if encoder in BATCH_ONE_ENCODERS:
        assert time_series_args["trace_norm"] == "layernorm"
    if encoder == "dagformer":
        assert time_series_args["trace_chunk_size"] == 4
        assert time_series_args["chunk_checkpointing"] is True


@pytest.mark.parametrize("encoder,reference", TR_REFERENCES.items())
def test_fd_trace_encoder_matches_tr_finetune_reference(encoder: str, reference: str) -> None:
    actual = _load_raw(FD_CONFIG_ROOT / "trace_time_series" / f"{encoder}.yaml")["trace_encoder"]
    expected = _load_raw(
        TR_FINETUNE_ROOT / f"{reference}.yaml"
    )["trace_encoder"]

    query_only = {"max_length", "chunking", "chunk_size", "overlap", "token_pool", "doc_pool", "max_forward_batch", "attn_implementation"}
    if encoder not in {"deepset", "set_transformer"}:
        expected = {k: v for k, v in expected.items() if k not in query_only}

    if encoder in {"stv", "scpv"}:
        expected = {**expected, "sparse_storage": True}
    if encoder == "gt":
        # FD checkpoints the trainable trace encoder, so GT's stateful
        # BatchNorm buffers would be updated again during recomputation. TR
        # does not traverse that checkpoint path and keeps its BatchNorm
        # reference configuration.
        expected = {
            **expected,
            "gnn_extra_args": {
                **expected["gnn_extra_args"],
                "normalization": "layernorm",
            },
        }
    if encoder == "san":
        # Tiny FD graphs make SAN's internal BatchNorm backward non-finite.
        # The retained SAN-sum FD variant uses the smoke-validated LayerNorm path.
        expected = {
            **expected,
            "gnn_extra_args": {
                **expected["gnn_extra_args"],
                "norm": "layernorm",
            },
        }

    assert actual == expected


@pytest.mark.parametrize("encoder", ALL_ENCODERS)
def test_fd_encoder_trainer_is_canonical(encoder: str) -> None:
    trainer = _load_raw(FD_CONFIG_ROOT / "trace_time_series" / f"{encoder}.yaml")["trainer"]
    precision, batch_size, accumulation = TRAINER_SHAPES[encoder]

    assert trainer["max_epochs"] == 100
    assert trainer["optimizer"] == "adamw"
    assert trainer["lr"] == TRAINER_LEARNING_RATES.get(encoder, 0.003)
    assert trainer["weight_decay"] == 0.5
    assert trainer["precision"] == precision
    assert trainer["batch_size"] == batch_size
    assert trainer["accumulate_grad_batches"] == accumulation
    devices = 1 if encoder == "embeddinggemma" else 8
    assert trainer["devices"] == devices
    assert trainer["devices"] * batch_size * accumulation == 128 * devices
    assert trainer["scheduler"] == "none"
    assert trainer["monitor"] == "none"
    assert trainer["log_every_n_steps"] == 25
    if encoder in BATCH_ONE_ENCODERS:
        assert trainer["gradient_clip_val"] == 1.0


@pytest.mark.parametrize("family", ("trace_time_series", "trace_only"))
def test_all_fd_trace_configs_share_logging_and_split_fields(family: str) -> None:
    for path in sorted((FD_CONFIG_ROOT / family).glob("*.yaml")):
        raw = _load_raw(path)
        trainer = raw["trainer"]
        data = raw["data"]

        assert trainer["log_every_n_steps"] == 25, path
        assert data["val_split"] == "temporal", path
        assert data["val_ratio"] == 0.15, path
        assert data["val_temporal_weeks"] == 2.0, path
        assert data["val_downsample_neg_rate"] == 0.15, path
        assert data["traces_per_cell"] == 128, path


def _load_raw(path: Path) -> dict:
    with path.open() as stream:
        return yaml.safe_load(stream)
