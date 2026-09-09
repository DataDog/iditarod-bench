import pickle
from pathlib import Path

import pyarrow as pa
import pytest

from baselines.fd.data.trace_datamodule import store_cache_key
from baselines.trace_encoder.data.language import LanguageTraceDataset


def test_language_store_is_split_scoped_and_capped() -> None:
    dataset = object.__new__(LanguageTraceDataset)

    assert dataset.state_is_split_dependent is True


def test_split_scoped_store_key_reuses_model_seeds_but_isolates_cap_and_split() -> None:
    common = {
        "encoder_type": "language",
        "fingerprint": "qwen-fingerprint-v3",
        "split_dependent": True,
        "val_split": "temporal",
        "val_ratio": 0.15,
        "val_temporal_weeks": 2.0,
        "val_downsample_neg_rate": None,
        "data_fraction": 1.0,
        "test_data_fraction": 1.0,
    }
    seed_13 = store_cache_key(cap=128, split_seed=42, **common)
    seed_75 = store_cache_key(cap=128, split_seed=42, **common)

    assert seed_13 == seed_75
    assert store_cache_key(cap=256, split_seed=42, **common) != seed_13
    assert store_cache_key(cap=128, split_seed=43, **common) != seed_13
    assert store_cache_key(
        cap=128,
        split_seed=42,
        **{**common, "val_split": "service"},
    ) != seed_13


def test_flat_cache_reconstructs_implicit_attention_mask() -> None:
    dataset = object.__new__(LanguageTraceDataset)
    dataset._chunking = False

    encoded = dataset._encode_row(
        "trace-1", {"input_ids": [7, 8, 9], "attention_mask": [1, 1, 1]}
    )

    assert encoded == {"trace_id": "trace-1", "input_ids": [7, 8, 9]}
    assert dataset.decode(encoded) == {
        "input_ids": [7, 8, 9],
        "attention_mask": [1, 1, 1],
    }


def test_chunked_cache_reconstructs_implicit_attention_masks() -> None:
    dataset = object.__new__(LanguageTraceDataset)
    dataset._chunking = True

    encoded = dataset._encode_row(
        "trace-1",
        [
            {"input_ids": [7, 8], "attention_mask": [1, 1]},
            {"input_ids": [9], "attention_mask": [1]},
        ],
    )

    assert encoded == {"trace_id": "trace-1", "input_ids": [[7, 8], [9]]}
    assert dataset.decode(encoded) == [
        {"input_ids": [7, 8], "attention_mask": [1, 1]},
        {"input_ids": [9], "attention_mask": [1]},
    ]


def test_chunked_implicit_attention_arrow_round_trip(tmp_path: Path) -> None:
    dataset = object.__new__(LanguageTraceDataset)
    dataset._chunking = True
    tokens = [
        {"input_ids": [7, 8], "attention_mask": [1, 1]},
        {"input_ids": [9], "attention_mask": [1]},
    ]

    dataset.persist(iter([("trace-1", tokens)]), tmp_path)
    dataset.attach(tmp_path)

    assert dataset.get_by_id("trace-1") == tokens
    assert dataset.chunk_counts(["trace-1"]) == [2]
    with pa.memory_map(
        str(tmp_path / "traces" / "data-00000-of-00001.arrow"), "r"
    ) as source:
        reader = pa.ipc.open_file(source)
        assert reader.schema.names == ["trace_id", "input_ids"]


def test_attached_cache_reopens_after_spawn_pickle_round_trip(tmp_path: Path) -> None:
    dataset = object.__new__(LanguageTraceDataset)
    dataset._chunking = True
    tokens = [{"input_ids": [7, 8], "attention_mask": [1, 1]}]
    dataset.persist(iter([("trace-1", tokens)]), tmp_path)
    dataset.attach(tmp_path)

    restored = pickle.loads(pickle.dumps(dataset))

    assert restored.get_by_id("trace-1") == tokens


def test_chunked_compressed_arrow_merge_is_lazy_and_preserves_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = object.__new__(LanguageTraceDataset)
    dataset._chunking = True
    shard_dirs = []
    expected = {}
    for shard_index in range(2):
        shard_dir = tmp_path / f"shard-{shard_index}"
        tokens = [{"input_ids": [shard_index + 1] * 64, "attention_mask": [1] * 64}]
        trace_id = f"trace-{shard_index}"
        dataset.persist(iter([(trace_id, tokens)]), shard_dir)
        shard_dirs.append(str(shard_dir))
        expected[trace_id] = tokens

    merged_dir = tmp_path / "merged"
    merged_dir.mkdir()
    real_open_file = pa.ipc.open_file

    class _FooterOnlyReader:
        def __init__(self, source) -> None:
            self._reader = real_open_file(source)
            self.schema = self._reader.schema
            self.num_record_batches = self._reader.num_record_batches

        def get_batch(self, *_args, **_kwargs):
            pytest.fail("merge must not decompress Arrow payload batches")

    with monkeypatch.context() as context:
        context.setattr(pa.ipc, "open_file", _FooterOnlyReader)
        context.setattr(
            "datasets.load_from_disk",
            lambda *_args, **_kwargs: pytest.fail(
                "compressed language cache must not eager-load"
            ),
        )
        dataset.merge_shards(shard_dirs, merged_dir)
    dataset.attach(merged_dir)

    assert dataset.get_many(["trace-1", "trace-0"]) == [
        expected["trace-1"],
        expected["trace-0"],
    ]
    assert len(dataset._batch_cache) <= 2


def test_chunk_counts_use_sidecar_without_loading_payload_batches(
    tmp_path: Path,
) -> None:
    dataset = object.__new__(LanguageTraceDataset)
    dataset._chunking = True
    samples = []
    for row in range(257):
        chunks = [
            {"input_ids": [row, chunk], "attention_mask": [1, 1]}
            for chunk in range(row % 3 + 1)
        ]
        samples.append((f"trace-{row}", chunks))
    dataset.persist(iter(samples), tmp_path)
    dataset.attach(tmp_path)
    dataset._load_batch = lambda *_args: pytest.fail(
        "chunk_counts must not load token payloads"
    )

    assert dataset.chunk_counts(["trace-256", "trace-255", "trace-0", "trace-256"]) == [
        2,
        1,
        1,
        2,
    ]
