"""The remote allowlist fails closed at resolution and at every HF loading boundary."""

import re

import pytest
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from baselines.run_utils import resolve_model
from baselines.tr import datamodule as tr_data
from baselines.trace_encoder.data import language as language_data
from baselines.trace_encoder.models.language_encoder import embeddinggemma, language
from iditarod import io
from iditarod.config import (
    HF_DATASET_REPOS,
    HF_DATASET_REVISIONS,
    TASK_VERSIONS,
    pinned_hf_dataset_revision,
)


@pytest.mark.parametrize(
    "name",
    [
        "unknown",
        "org/unknown",
        "sentence-transformers/unknown",
        "https://example/model",
        "s3://bucket/model",
        "~/missing-model",
    ],
)
@pytest.mark.parametrize("mock_resolver", [False, True])
def test_unknown_models_rejected_before_any_hf_io(
    monkeypatch, tmp_path, name, mock_resolver
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    resolve_model.cache_clear()

    def fail(*args, **kwargs):
        pytest.fail("Unsupported model reached HF I/O")

    for cls in (AutoConfig, AutoModel, AutoTokenizer):
        monkeypatch.setattr(cls, "from_pretrained", fail)
    monkeypatch.setattr(embeddinggemma, "hf_hub_download", fail)
    if mock_resolver:
        for module in (language_data, tr_data, language):
            monkeypatch.setattr(module, "resolve_model", lambda name: name)

    for load in (
        lambda: resolve_model(name),
        lambda: language_data.LanguageTraceDataset(name),
        lambda: tr_data.TRDataModule(
            B=1, trace_dataset=None, query_model_name=name, download=False
        ),
        lambda: language.LanguageEncoder(name, use_cache=False),
        lambda: embeddinggemma.load_embeddinggemma_head(name, torch.float32),
    ):
        with pytest.raises(ValueError, match="no pinned revision|not remote URIs"):
            load()


def test_dataset_revisions_pin_all_released_tasks_to_40_hex_shas():
    assert set(HF_DATASET_REPOS) == set(TASK_VERSIONS) == {"ep", "lb", "tr", "fd"}
    assert set(HF_DATASET_REVISIONS) == set(TASK_VERSIONS.items())
    for (task, version), sha in HF_DATASET_REVISIONS.items():
        assert re.fullmatch(r"[0-9a-f]{40}", sha)
        assert pinned_hf_dataset_revision(task) == sha
        assert pinned_hf_dataset_revision(task, version) == sha
        assert (
            io.hf_dataset_uri(task, "labels", "test.parquet")
            == f"hf://datasets/{HF_DATASET_REPOS[task]}@{sha}/labels/test.parquet"
        )


@pytest.mark.parametrize("task", ["ep", "lb", "tr", "fd"])
@pytest.mark.parametrize("version", ["0.0.0", "9.9.9", "fixture"])
def test_unpinned_dataset_versions_fail_closed_before_remote_io(
    monkeypatch, tmp_path, task, version
):
    monkeypatch.setattr(
        io, "_read_remote_parquet", lambda *a, **k: pytest.fail("Reached remote I/O")
    )
    with pytest.raises(ValueError, match="no pinned Hugging Face revision"):
        pinned_hf_dataset_revision(task, version)
    with pytest.raises(ValueError, match="no pinned Hugging Face revision"):
        io.read_parquet(
            task, "labels", "test.parquet", data_root=tmp_path, version=version
        )


def test_unknown_dataset_task_fails_closed():
    with pytest.raises(ValueError, match="Unknown public task"):
        pinned_hf_dataset_revision("eo")
    with pytest.raises(ValueError, match="Unknown public task"):
        io.hf_dataset_uri("eo", "labels", "test.parquet")
