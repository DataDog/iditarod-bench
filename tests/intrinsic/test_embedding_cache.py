from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

from iditarod.io import data_root_key
from baselines.config import TraceEncoderConfig
from baselines.intrinsic.classifier import IntrinsicClassifier
from baselines.intrinsic.datamodule import IntrinsicDataModule


def test_embedding_cache_scope_isolates_task_version_and_precision() -> None:
    lb = _datamodule("lb", "0.1.1")
    ep = _datamodule("ep", "0.1.1")

    assert lb._embedding_cache_root("bf16-mixed") == Path(
        f"data/cache/lb/v0.1.1/{data_root_key(None)}/embeddings/bf16-mixed"
    )
    assert lb._embedding_cache_root("32-true") != lb._embedding_cache_root("bf16-mixed")
    assert ep._embedding_cache_root("bf16-mixed") != lb._embedding_cache_root(
        "bf16-mixed"
    )


def test_feature_cache_scope_isolates_training_source() -> None:
    trace_encoder_cfg = TraceEncoderConfig(encoder_type="vector", model_name="stv")
    datadog = _datamodule(
        "ep",
        "0.3.0",
        train_source="datadog",
        test_sources=["datadog", "uber"],
        trace_encoder_cfg=trace_encoder_cfg,
    )
    uber = _datamodule(
        "ep",
        "0.3.0",
        train_source="uber",
        test_sources=["datadog", "uber"],
        trace_encoder_cfg=trace_encoder_cfg,
    )

    assert datadog.cache_dir != uber.cache_dir


def test_flush_embedding_cache_persists_and_reloads_single_rank(tmp_path: Path) -> None:
    model, encoder, strategy = _classifier_with_cache(
        tmp_path,
        pending=True,
        world_size=1,
        global_rank=0,
    )

    model._flush_embedding_cache()

    shard_dir = tmp_path / "encoder" / "_shards"
    assert encoder.calls == [
        ("save", shard_dir / "rank_0"),
        ("merge", shard_dir, 1),
        ("load", tmp_path / "encoder" / "embeddings"),
    ]
    assert strategy.barriers == []


def test_flush_embedding_cache_uses_collective_pending_decision(
    tmp_path: Path,
    monkeypatch,
) -> None:
    model, encoder, strategy = _classifier_with_cache(
        tmp_path,
        pending=False,
        world_size=2,
        global_rank=1,
    )
    monkeypatch.setattr(
        model,
        "all_gather",
        lambda _: torch.tensor([1.0, 0.0]),
    )

    model._flush_embedding_cache()

    assert encoder.calls == [
        ("save", tmp_path / "encoder" / "_shards" / "rank_1"),
        ("load", tmp_path / "encoder" / "embeddings"),
    ]
    assert strategy.barriers == [
        "intrinsic_embedding_cache_shards",
        "intrinsic_embedding_cache_merged",
    ]


def _datamodule(
    task: str,
    version: str,
    *,
    train_source: str | None = None,
    test_sources: list[str] | None = None,
    trace_encoder_cfg: TraceEncoderConfig | None = None,
) -> IntrinsicDataModule:
    return IntrinsicDataModule(
        task=task,
        classes=("negative", "positive"),
        data_loader=lambda *_args, **_kwargs: {},
        trace_encoder_cfg=trace_encoder_cfg
        or TraceEncoderConfig(
            encoder_type="language",
            model_name="sentence-transformers/all-MiniLM-L6-v2",
        ),
        version=version,
        train_source=train_source,
        test_sources=test_sources,
    )


def _classifier_with_cache(
    tmp_path: Path,
    *,
    pending: bool,
    world_size: int,
    global_rank: int,
) -> tuple[IntrinsicClassifier, "_CacheEncoder", "_Strategy"]:
    model = IntrinsicClassifier(
        task="lb",
        classes=("negative", "positive"),
        trace_encoder={"encoder_type": "vector", "model_name": "handcrafted"},
        cache_dir=str(tmp_path / "features"),
    )
    encoder = _CacheEncoder(tmp_path / "encoder", pending=pending)
    strategy = _Strategy()
    model.encoder = encoder
    model._trainer = SimpleNamespace(
        world_size=world_size,
        global_rank=global_rank,
        is_global_zero=global_rank == 0,
        strategy=strategy,
    )
    return model, encoder, strategy


class _CacheEncoder(nn.Module):
    def __init__(self, cache_dir: Path, *, pending: bool) -> None:
        super().__init__()
        self._cache_dir = cache_dir
        self._pending = pending
        self.calls: list[tuple] = []

    def has_pending_cache(self) -> bool:
        return self._pending

    def cache_path(self) -> Path:
        return self._cache_dir

    def save_cache_shard(self, path: Path) -> None:
        self.calls.append(("save", path))

    def merge_cache_shards(self, path: Path, world_size: int) -> None:
        self.calls.append(("merge", path, world_size))

    def load_cache_from_disk(self, path: Path) -> None:
        self.calls.append(("load", path))


class _Strategy:
    def __init__(self) -> None:
        self.barriers: list[str] = []

    def barrier(self, name: str) -> None:
        self.barriers.append(name)
