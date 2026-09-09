from pathlib import Path

import datasets as hf_datasets
import pytest
import torch
import torch.nn as nn

from baselines.fd.models.trace_module import FDTraceModule
from baselines.trace_encoder.models.language_encoder.language import (
    LanguageEncoder,
    _validate_cache_residency,
)


def test_memory_cache_returns_repeated_ids_in_requested_order(tmp_path: Path) -> None:
    encoder = _cache_encoder(tmp_path, "memory")
    encoder._cache_embedding_view = _ExplodingView()

    actual = encoder.cached_embeddings(["c", "a", "c"])

    assert torch.equal(
        actual,
        torch.tensor([[5.0, 6.0], [1.0, 2.0], [5.0, 6.0]]),
    )
    assert encoder._cache_embeddings_cpu.is_contiguous()


def test_mmap_cache_reads_all_requested_rows_in_one_vectorized_take(
    tmp_path: Path,
) -> None:
    encoder = _cache_encoder(tmp_path, "mmap")
    view = _RecordingView(encoder._cache_embedding_view)
    encoder._cache_embedding_view = view

    actual = encoder.cached_embeddings(["c", "a", "c"])

    assert torch.equal(
        actual,
        torch.tensor([[5.0, 6.0], [1.0, 2.0], [5.0, 6.0]]),
    )
    assert view.requests == [[2, 0, 2]]


def test_cached_embeddings_returns_none_without_reading_partial_hits(
    tmp_path: Path,
) -> None:
    encoder = _cache_encoder(tmp_path, "mmap")
    encoder._cache_embedding_view = _ExplodingView()

    assert encoder.cached_embeddings(["a", "missing"]) is None


def test_cached_embeddings_combines_pending_and_stored_rows(tmp_path: Path) -> None:
    encoder = _cache_encoder(tmp_path, "mmap")
    encoder._pending["pending"] = torch.tensor([7.0, 8.0], dtype=torch.bfloat16)

    actual = encoder.cached_embeddings(["pending", "b", "pending"])

    assert actual.dtype == torch.float32
    assert torch.equal(
        actual,
        torch.tensor([[7.0, 8.0], [3.0, 4.0], [7.0, 8.0]]),
    )


def test_embedding_cache_residency_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="mmap.*memory"):
        _validate_cache_residency("gpu")


def test_fd_full_cache_hit_bypasses_token_store_read_and_collation() -> None:
    module = object.__new__(FDTraceModule)
    nn.Module.__init__(module)
    module.freeze = True
    module.encoder = _CachedEncoder()
    module.ds = _ExplodingDataset()
    module.stage_s = {"read": 0.0, "collate": 0.0, "encode": 0.0, "traces": 0}
    module.register_buffer("_device_probe", torch.zeros(0), persistent=False)

    actual = module._encode_chunk(["a", "b"])

    assert torch.equal(actual, torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    assert module.encoder.requests == [["a", "b"]]
    assert module.stage_s["read"] == 0.0
    assert module.stage_s["collate"] == 0.0
    assert module.stage_s["traces"] == 2


def test_local_embedding_shards_merge_deduplicate_and_reload(tmp_path: Path) -> None:
    def encoder():
        enc = object.__new__(LanguageEncoder)
        nn.Module.__init__(enc)
        enc._model_name = "fixture/model"
        enc._token_pool = enc._doc_pool = "mean"
        enc._cache_key_extra = "fixture"
        enc._weights_hash = "weights"
        enc._cache_root = tmp_path
        enc._cache_residency = "mmap"
        enc._use_cache = True
        enc._init_embedding_cache(force_rebuild_cache=False)
        return enc

    leader, worker = encoder(), encoder()
    leader._pending = {"a": torch.tensor([1.0, 2.0]), "b": torch.tensor([3.0, 4.0])}
    worker._pending = {"b": torch.tensor([3.0, 4.0]), "c": torch.tensor([5.0, 6.0])}
    shards = leader.cache_path() / "_shards"
    leader.save_cache_shard(shards / "rank_0")
    worker.save_cache_shard(shards / "rank_1")
    leader.merge_cache_shards(shards, 2)
    restored = encoder()
    assert len(restored._cache_id_to_idx) == 3
    assert torch.equal(
        restored.cached_embeddings(["c", "a", "c"]),
        torch.tensor([[5.0, 6.0], [1.0, 2.0], [5.0, 6.0]]),
    )
    assert not shards.exists()
    assert (restored.cache_path() / "embeddings" / "_COMPLETE").is_file()


def _cache_encoder(tmp_path: Path, residency: str) -> LanguageEncoder:
    embeddings_dir = tmp_path / residency
    hf_datasets.Dataset.from_dict(
        {
            "id": ["a", "b", "c"],
            "embedding": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
        }
    ).save_to_disk(str(embeddings_dir))
    (embeddings_dir / "_COMPLETE").touch()

    encoder = object.__new__(LanguageEncoder)
    nn.Module.__init__(encoder)
    encoder._use_cache = False
    encoder._cache_residency = residency
    encoder._init_embedding_cache(force_rebuild_cache=False)
    encoder._use_cache = True
    encoder.load_cache_from_disk(embeddings_dir)
    return encoder


class _RecordingView:
    def __init__(self, wrapped) -> None:
        self.wrapped = wrapped
        self.requests: list[list[int]] = []

    def __getitem__(self, rows: list[int]):
        self.requests.append(rows)
        return self.wrapped[rows]


class _ExplodingView:
    def __getitem__(self, rows):
        raise AssertionError(f"Arrow cache should not be read, got rows={rows!r}")


class _CachedEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.requests: list[list[str]] = []

    def cached_embeddings(self, ids: list[str], *, device=None) -> torch.Tensor:
        self.requests.append(ids)
        return torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)


class _ExplodingDataset:
    def get_many(self, ids, augment=False):
        raise AssertionError(
            "token store should not be read on a full embedding-cache hit"
        )

    def collate(self, samples, dense_keep=None):
        raise AssertionError(
            "tokens should not be collated on a full embedding-cache hit"
        )


class _ReadableDataset:
    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> dict:
        return {"id": str(index), "embedding": [float(index)]}
