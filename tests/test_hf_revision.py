"""The remote model allowlist and dataset URI builder fail closed on invalid inputs."""

import pytest
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from baselines.run_utils import resolve_model
from baselines.tr import datamodule as tr_data
from baselines.trace_encoder.data import language as language_data
from baselines.trace_encoder.models.language_encoder import embeddinggemma, language
from iditarod import io
from iditarod.config import HF_DATASET_REPOS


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


def test_hf_dataset_uri_uses_datadog_repos_and_optional_revision():
    assert set(HF_DATASET_REPOS) == {"ep", "lb", "tr", "fd"}
    for task, repo in HF_DATASET_REPOS.items():
        assert (
            io.hf_dataset_uri(task, "labels", "test.parquet")
            == f"hf://datasets/{repo}/labels/test.parquet"
        )
        assert (
            io.hf_dataset_uri(task, "labels", "test.parquet", revision="v1")
            == f"hf://datasets/{repo}@v1/labels/test.parquet"
        )


def test_hf_dataset_uri_rejects_unknown_tasks_and_unsafe_revisions():
    with pytest.raises(ValueError, match="Unknown public task"):
        io.hf_dataset_uri("eo", "labels", "test.parquet")
    for bad_rev in ("", "..", "main/sub", "a\\b"):
        with pytest.raises(ValueError, match="components"):
            io.hf_dataset_uri("ep", "labels", "test.parquet", revision=bad_rev)
