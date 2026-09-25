"""The remote allowlist fails closed at resolution and at every HF loading boundary."""

import pytest
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from baselines.run_utils import resolve_model
from baselines.trace_encoder.data import language as language_data
from baselines.trace_encoder.models.language_encoder import embeddinggemma, language
from baselines.tr import datamodule as tr_data


@pytest.mark.parametrize("name", [
    "unknown", "org/unknown", "sentence-transformers/unknown",
    "https://example/model", "s3://bucket/model", "~/missing-model",
])
@pytest.mark.parametrize("mock_resolver", [False, True])
def test_unknown_models_rejected_before_any_hf_io(monkeypatch, tmp_path, name, mock_resolver):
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
        lambda: tr_data.TRDataModule(B=1, trace_dataset=None, query_model_name=name, download=False),
        lambda: language.LanguageEncoder(name, use_cache=False),
        lambda: embeddinggemma.load_embeddinggemma_head(name, torch.float32),
    ):
        with pytest.raises(ValueError, match="no pinned revision|not remote URIs"):
            load()
