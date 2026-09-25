from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from baselines.tr import dual_encoder
from baselines.tr.datamodule import TRDataModule
from baselines.tr.dataset import PairWiseDataset
from baselines.trace_encoder.models.language_encoder.language import LanguageEncoder


def test_dual_encoder_keeps_lora_trace_and_frozen_query_separate(monkeypatch) -> None:
    calls = []

    def build_encoder(model_name, **kwargs):
        calls.append(dict(model_name=model_name, **kwargs))
        return _Encoder()

    monkeypatch.setattr(dual_encoder, "build_language_encoder", build_encoder)

    model = dual_encoder.TRDualEncoder(
        trace_encoder_model_name="Qwen/Qwen3-Embedding-4B",
        use_lora=True,
        gradient_checkpointing=True,
        use_embedding_cache=False,
        shared_weights=False,
        query_freeze=True,
        hidden_dims=[],
    )

    assert calls[0]["use_lora"] is True
    assert calls[0]["gradient_checkpointing"] is True
    assert calls[0]["freeze"] is False
    assert calls[1].get("use_lora", False) is False
    assert calls[1]["freeze"] is True
    assert model.query_encoder is not model.trace_encoder


def test_dual_encoder_projection_stage_freezes_only_encoders(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(
        dual_encoder,
        "build_language_encoder",
        lambda *_args, **_kwargs: _Encoder(),
    )
    model = dual_encoder.TRDualEncoder(
        trace_encoder_model_name="Qwen/Qwen3-Embedding-4B",
        use_lora=True,
        shared_weights=False,
        query_freeze=True,
        hidden_reduction_factors=[1],
    )

    model.start_projection_only_training(tmp_path)

    trainable_names = {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    assert trainable_names
    assert all("projection" in name for name in trainable_names)
    assert model.hparams.freeze is True
    assert model.hparams.query_freeze is True


def test_pairwise_train_dataset_caps_and_preserves_trace_chunks(monkeypatch) -> None:
    dataset = PairWiseDataset(
        pd.DataFrame(
            {
                "query_id": ["query-1", "query-1"],
                "trace_id": ["trace-pos", "trace-neg"],
                "relevance": [1.0, 0.0],
            }
        ),
        [{"input_ids": [1], "attention_mask": [1]}],
        {"query-1": 0},
        _TraceDataset(),
        max_chunks_per_trace=2,
    )
    monkeypatch.setattr(np.random, "choice", lambda *_args, **_kwargs: np.array([3, 1]))

    _, positive, negative, *_ = dataset[0]

    assert positive == ["trace-pos-1", "trace-pos-3"]
    assert negative == ["trace-neg-1", "trace-neg-3"]


def test_trace_chunk_cap_is_stable_when_seeded() -> None:
    dataset = PairWiseDataset(
        pd.DataFrame(
            {
                "query_id": ["query-1", "query-1"],
                "trace_id": ["trace-pos", "trace-neg"],
                "relevance": [1.0, 0.0],
            }
        ),
        [{"input_ids": [1], "attention_mask": [1]}],
        {"query-1": 0},
        _TraceDataset(),
        max_chunks_per_trace=2,
        chunk_selection_seed=271,
    )

    first = dataset[0]
    second = dataset[0]

    assert first[1] == second[1]
    assert first[2] == second[2]


def test_projection_stage_rebuilds_canonical_full_trace_dataset() -> None:
    datamodule = TRDataModule.__new__(TRDataModule)
    datamodule.max_pairs_per_query = 10
    datamodule.max_train_chunks_per_trace = 4
    datamodule._include_train_monitor = True
    datamodule._eval_max_chunks_per_trace = 4
    datamodule._chunk_selection_seed = None
    datamodule.train_dataset = object()
    datamodule.val_dataset = object()
    datamodule.train_pointwise_dataset = object()
    datamodule.predict_dataset = object()

    datamodule.configure_projection_only_stage()

    assert datamodule.max_pairs_per_query == 200
    assert datamodule.max_train_chunks_per_trace is None
    assert datamodule._eval_max_chunks_per_trace is None
    assert datamodule._chunk_selection_seed is None
    assert datamodule._include_train_monitor is False
    assert datamodule.train_dataset is None
    assert datamodule.val_dataset is None
    assert datamodule.train_pointwise_dataset is None
    assert datamodule.predict_dataset is None


def test_projection_stage_cache_is_run_local_and_freezes_encoder(tmp_path) -> None:
    encoder = LanguageEncoder.__new__(LanguageEncoder)
    nn.Module.__init__(encoder)
    encoder.model = nn.Linear(2, 2)
    encoder.embedding_head = None
    encoder._model_name = "test/model"
    encoder._token_pool = "mean"
    encoder._doc_pool = "mean"
    encoder._cache_key_extra = ""
    encoder._weights_hash = "weights"
    encoder._cache_residency = "mmap"
    encoder._freeze = False
    encoder._use_cache = False
    encoder._run_local_cache = False
    encoder._pending = {"old": torch.ones(2)}
    encoder._cache_ds = object()
    encoder._cache_embedding_view = object()
    encoder._cache_embeddings_cpu = torch.ones(1, 2)
    encoder._cache_id_to_idx = {"old": 0}

    encoder.freeze_with_run_local_cache(tmp_path)
    encoder._pending["new"] = torch.ones(2)

    assert encoder.training is True
    assert encoder.model.training is False
    assert all(not parameter.requires_grad for parameter in encoder.parameters())
    assert encoder._use_cache is True
    assert encoder._run_local_cache is True
    assert encoder.cache_path().is_relative_to(tmp_path)
    assert encoder.cache_path().name == "model_run_local"
    assert encoder.has_pending_cache() is True

    other_rank = LanguageEncoder.__new__(LanguageEncoder)
    nn.Module.__init__(other_rank)
    other_rank._model_name = encoder._model_name
    other_rank._cache_root = tmp_path
    other_rank._run_local_cache = True
    other_rank._weights_hash = "different-pre-ddp-weights"

    assert other_rank.cache_path() == encoder.cache_path()

    encoder.cache_path().mkdir(parents=True)
    encoder.clear_run_local_cache()

    assert not encoder.cache_path().exists()
    assert encoder._pending == {}


class _Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(2, 2)
        self.config = SimpleNamespace(hidden_size=2)

    @property
    def output_dim(self) -> int:
        return 2


class _TraceDataset:
    id_to_idx = {"trace-pos": 0, "trace-neg": 1}

    def get_by_id(self, trace_id: str, augment: bool = False) -> list[str]:
        return [f"{trace_id}-{index}" for index in range(4)]
