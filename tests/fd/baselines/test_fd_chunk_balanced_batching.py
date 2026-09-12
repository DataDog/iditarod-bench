import numpy as np
import pandas as pd
from torch.utils.data import RandomSampler

from baselines.config import TraceEncoderConfig
from baselines.fd.data.batching import IndexDataset
from baselines.fd.data.datamodule import FDDataModule
from baselines.fd.data.trace_datamodule import (
    FDTraceDataModule,
    _parallel_build_shard_count,
    _TraceSplit,
)
from baselines.trace_encoder.data.batching import DistributedLoadBalancedSampler
from baselines.trace_encoder.data.language import LanguageTraceDataset


def test_fd_trace_time_series_loader_uses_chunk_balanced_sampler() -> None:
    split = _trace_split()
    datamodule = FDDataModule(
        subtask="FD-10m",
        modality="trace_time_series",
        trace_encoder_cfg=_language_config("chunk_balanced"),
        seed=13,
        batch_size=2,
    )
    datamodule.trace_dm.ds = _language_dataset()
    datamodule.trace_dm.train_set = split
    datamodule.time_series_dm.train_set = _TimeSeriesSet(len(split))

    loader = datamodule.train_dataloader()

    assert isinstance(loader.sampler, DistributedLoadBalancedSampler)
    assert loader.sampler.seed == 13
    assert loader.sampler.loads == (8.0, 7.0, 2.0, 1.0)


def test_fd_trace_time_series_eval_loaders_use_deterministic_chunk_balancing() -> None:
    split = _trace_split()
    datamodule = FDDataModule(
        subtask="FD-10m",
        modality="trace_time_series",
        trace_encoder_cfg=_language_config("chunk_balanced"),
        seed=13,
        batch_size=2,
    )
    datamodule.trace_dm.ds = _language_dataset()
    datamodule.trace_dm.val_set = split
    datamodule.trace_dm.test_set = split
    datamodule.time_series_dm.val_set = _TimeSeriesSet(len(split))
    datamodule.time_series_dm.test_set = _TimeSeriesSet(len(split))

    for loader in (datamodule.val_dataloader(), datamodule.predict_dataloader()):
        assert isinstance(loader.sampler, DistributedLoadBalancedSampler)
        assert loader.sampler.shuffle is False
        assert loader.sampler.loads == (8.0, 7.0, 2.0, 1.0)


def test_fd_trace_eval_loaders_use_deterministic_chunk_balancing() -> None:
    split = _trace_split()
    datamodule = FDTraceDataModule(
        subtask="FD-10m",
        trace_encoder_cfg=_language_config("chunk_balanced"),
        seed=13,
        batch_size=2,
    )
    datamodule.ds = _language_dataset()
    datamodule.val_set = split
    datamodule.test_set = split

    for loader in (datamodule.val_dataloader(), datamodule.predict_dataloader()):
        assert isinstance(loader.sampler, DistributedLoadBalancedSampler)
        assert loader.sampler.shuffle is False
        assert loader.sampler.loads == (8.0, 7.0, 2.0, 1.0)


def test_fd_default_loader_keeps_standard_random_sampler() -> None:
    datamodule = FDDataModule(
        subtask="FD-10m",
        modality="trace",
        trace_encoder_cfg=_language_config("default"),
        seed=13,
        batch_size=2,
    )
    datamodule.trace_dm.ds = _language_dataset()
    datamodule.trace_dm.train_set = _trace_split()

    loader = datamodule.train_dataloader()

    assert isinstance(loader.sampler, RandomSampler)


def test_fd_chunk_balancing_preserves_global_batch_and_rank_cardinality() -> None:
    split = _trace_split()
    datamodule = FDTraceDataModule(
        subtask="FD-10m",
        trace_encoder_cfg=_language_config("chunk_balanced"),
        seed=13,
        batch_size=2,
    )
    datamodule.ds = _language_dataset()
    dataset = IndexDataset(len(split))
    samplers = [
        datamodule._chunk_balanced_sampler(
            split,
            dataset,
            num_replicas=2,
            rank=rank,
            shuffle=False,
        )
        for rank in range(2)
    ]

    rank_indices = [list(sampler) for sampler in samplers]

    assert all(len(indices) == 2 for indices in rank_indices)
    assert sorted(rank_indices[0] + rank_indices[1]) == [0, 1, 2, 3]
    assert set(rank_indices[0]).isdisjoint(rank_indices[1])
    assert [sum(samplers[rank].loads[index] for index in indices)
            for rank, indices in enumerate(rank_indices)] == [9.0, 9.0]


def test_language_cache_build_overpartitions_static_worker_groups() -> None:
    assert _parallel_build_shard_count(_language_dataset(), 1_158, 8) == 32
    assert _parallel_build_shard_count(_language_dataset(), 10, 8) == 10


def test_non_language_cache_build_keeps_one_shard_per_worker() -> None:
    assert _parallel_build_shard_count(object(), 1_158, 8) == 8


def test_language_cache_build_bounds_serialization_and_tokenization_batches() -> None:
    dataset = object.__new__(LanguageTraceDataset)
    dataset._chunking = True
    dataset._tokenizer_batch_size = 2
    batch_sizes = []

    def tokenize(texts, chunking):
        batch_sizes.append(len(texts))
        yield from ((trace_id, text) for trace_id, text in texts.items())

    dataset._tokenize_texts = tokenize
    spans = pd.DataFrame(
        {
            "trace_id": ["t0", "t0", "t1", "t2", "t3", "t4"],
            "value": [0, 1, 2, 3, 4, 5],
        }
    )

    built = list(dataset.build(spans))

    assert batch_sizes == [2, 2, 1]
    assert [trace_id for trace_id, _ in built] == ["t0", "t1", "t2", "t3", "t4"]


def _language_config(batching_strategy: str) -> TraceEncoderConfig:
    return TraceEncoderConfig(
        encoder_type="language",
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        chunking=True,
        chunk_size=256,
        batching_strategy=batching_strategy,
    )


def _language_dataset() -> LanguageTraceDataset:
    dataset = object.__new__(LanguageTraceDataset)
    counts = {"t0": 5, "t1": 3, "t2": 7, "t3": 2, "t4": 1}
    dataset.chunk_counts = lambda trace_ids: [
        counts[trace_id] for trace_id in trace_ids
    ]
    return dataset


def _trace_split() -> _TraceSplit:
    return _TraceSplit(
        instance_ids=["i0", "i1", "i2", "i3"],
        labels=np.asarray([0, 1, 0, 1]),
        present=np.ones((4, 2)),
        cell_names=("new_post", "baseline_post"),
        cell_tids=[
            {"new_post": ["t0"], "baseline_post": ["t1"]},
            {"new_post": ["t2"], "baseline_post": []},
            {"new_post": ["t3"], "baseline_post": []},
            {"new_post": ["t4"], "baseline_post": []},
        ],
    )


class _TimeSeriesSet:
    def __init__(self, size: int) -> None:
        self.size = size

    def __len__(self) -> int:
        return self.size
