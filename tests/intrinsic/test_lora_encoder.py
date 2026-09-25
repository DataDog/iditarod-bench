from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from baselines.config import TraceEncoderConfig
from baselines.hf_revision import HF_REVISIONS
from baselines.trace_encoder.models import factory
from baselines.trace_encoder.models.language_encoder import language


def test_language_factory_propagates_use_lora(monkeypatch) -> None:
    captured = {}
    monkeypatch.setattr(
        factory,
        "build_language_encoder",
        lambda model_name, **kwargs: captured.update(model_name=model_name, **kwargs)
        or nn.Identity(),
    )
    config = TraceEncoderConfig(
        encoder_type="language",
        use_lora=True,
        freeze=False,
        use_embedding_cache=False,
    )

    factory.build_trace_encoder(config, {})

    assert captured["use_lora"] is True


def _stub_language_encoder(monkeypatch):
    model = _Model()
    captured = {}
    monkeypatch.setattr(
        language.AutoModel,
        "from_pretrained",
        lambda model_name, **kwargs: captured.update(model_name=model_name, **kwargs) or model,
    )
    monkeypatch.setattr(
        language.LanguageEncoder, "_compute_weights_hash", lambda _self: "hash"
    )
    monkeypatch.setattr(
        language.LanguageEncoder, "_init_embedding_cache", lambda *_args: None
    )
    return model, captured


@pytest.mark.parametrize("model_name,revision", [
    *HF_REVISIONS.items(),
    ("all-MiniLM-L6-v2", HF_REVISIONS["sentence-transformers/all-MiniLM-L6-v2"]),
])
def test_language_encoder_pins_remote_model_revision(monkeypatch, model_name, revision) -> None:
    model, captured = _stub_language_encoder(monkeypatch)

    encoder = language.LanguageEncoder(
        model_name, torch_dtype=torch.float32, attn_implementation="eager", use_cache=False
    )

    assert encoder.model is model
    assert captured == {
        "model_name": "sentence-transformers/all-MiniLM-L6-v2" if model_name == "all-MiniLM-L6-v2" else model_name,
        "dtype": torch.float32,
        "attn_implementation": "eager",
        "revision": revision,
    }
    assert len(revision) == 40 and all(char in "0123456789abcdef" for char in revision)


def test_language_encoder_rejects_unpinned_remote_model(monkeypatch) -> None:
    monkeypatch.setattr(
        language.AutoModel,
        "from_pretrained",
        lambda *_args, **_kwargs: pytest.fail("Unpinned remote model was loaded"),
    )

    with pytest.raises(ValueError, match="has no pinned revision"):
        language.LanguageEncoder("example/unknown-model", use_cache=False)


@pytest.mark.parametrize("path_kind", ["absolute", "relative", "tilde"])
def test_language_encoder_keeps_local_model_loading_offline(monkeypatch, tmp_path, path_kind) -> None:
    model, captured = _stub_language_encoder(monkeypatch)
    local_model = tmp_path / "model"
    local_model.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    name = {"absolute": str(local_model), "relative": "model", "tilde": "~/model"}[path_kind]
    language.resolve_model.cache_clear()
    encoder = language.LanguageEncoder(name, use_cache=False)

    assert encoder.model is model
    assert captured == {
        "model_name": str(local_model.resolve()), "dtype": "auto", "local_files_only": True,
    }


def test_language_encoder_wraps_model_with_default_lora(monkeypatch) -> None:
    model, captured = _stub_language_encoder(monkeypatch)
    monkeypatch.setattr(
        language, "LoraConfig", lambda **kwargs: captured.update(kwargs) or kwargs
    )
    monkeypatch.setattr(
        language,
        "get_peft_model",
        lambda base_model, config: captured.update(base_model=base_model, config=config)
        or base_model,
    )

    encoder = language.LanguageEncoder(
        "Qwen/Qwen3-Embedding-4B", use_lora=True, use_cache=False
    )

    assert encoder.model is model
    assert captured["revision"] == HF_REVISIONS["Qwen/Qwen3-Embedding-4B"]
    assert captured["r"] == 16
    assert captured["lora_alpha"] == 32
    assert captured["lora_dropout"] == 0.05
    assert captured["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert captured["bias"] == "none"


def test_lora_config_rejects_frozen_or_cached_encoder() -> None:
    with pytest.raises(ValueError, match="freeze=False"):
        TraceEncoderConfig(use_lora=True, freeze=True, use_embedding_cache=False)
    with pytest.raises(ValueError, match="use_embedding_cache=False"):
        TraceEncoderConfig(use_lora=True, freeze=False, use_embedding_cache=True)


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(2, 2)
        self.config = SimpleNamespace(hidden_size=2)
