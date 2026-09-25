"""Offline coverage of the pretrained EmbeddingGemma head and public encoder lifecycle."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import Gemma3TextConfig, Gemma3TextModel

from baselines.hf_revision import HF_REVISIONS
from baselines.trace_encoder.data import language as language_data
from baselines.trace_encoder.models.language_encoder import embeddinggemma, language
from baselines.tr import datamodule as tr_data

MODEL = "google/embeddinggemma-300m"
REVISION = "57c266a740f537b4dc058e1b0cda161fd15afa75"


def write_heads(root, width=2):
    weights = []
    for index, (inputs, outputs, bias) in enumerate(
        ((width, width + 1, True), (width + 1, width, False)), start=2
    ):
        folder = root / f"{index}_Dense"
        folder.mkdir(parents=True)
        (folder / "config.json").write_text(json.dumps({
            "in_features": inputs, "out_features": outputs, "bias": bias,
            "activation_function": "torch.nn.modules.linear.Identity",
        }))
        state = {"linear.weight": torch.arange(1, inputs * outputs + 1).float().reshape(outputs, inputs) / 10}
        if bias:
            state["linear.bias"] = torch.arange(outputs).float() / 10
        save_file(state, str(folder / "model.safetensors"))
        weights.append(state)
    return weights


@pytest.fixture
def snapshot(tmp_path):
    root = tmp_path / "snapshot"
    write_heads(root)
    return root


class TinyBackbone(nn.Module):
    def __init__(self, dtype=torch.float32, gemma=True):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([1.0, 2.0], dtype=dtype))
        self.config = SimpleNamespace(
            hidden_size=2, model_type="gemma3_text" if gemma else "bert",
            use_bidirectional_attention=gemma, use_cache=True, max_position_embeddings=2048,
        )
        self.calls = []

    @property
    def dtype(self):
        return self.weight.dtype

    def forward(self, input_ids, attention_mask):
        self.calls.append(input_ids.clone())
        values = input_ids.to(self.dtype)
        hidden = torch.stack((values, values.square()), dim=-1) * self.weight
        return SimpleNamespace(last_hidden_state=hidden)


@pytest.fixture
def encoder_factory(monkeypatch, snapshot, tmp_path):
    def make(**kwargs):
        backbone = TinyBackbone(dtype=kwargs.pop("backbone_dtype", torch.float32))
        monkeypatch.setattr(language.AutoModel, "from_pretrained", lambda *a, **kw: backbone)
        return language.LanguageEncoder(str(snapshot), cache_root=tmp_path / "cache", **kwargs)
    return make


def batch():
    return {
        "input_ids": torch.tensor([[1, 2, 99], [3, 4, 5], [7, 99, 99]]),
        "attention_mask": torch.tensor([[1, 1, 0], [1, 1, 1], [1, 0, 0]]),
        "chunks_per_doc": [2, 1],
        "chunk_lengths": torch.tensor([2, 3, 1]),
    }


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_load_embeddinggemma_head_reconstructs_exact_local_weights(snapshot, monkeypatch, dtype):
    monkeypatch.setattr(embeddinggemma, "hf_hub_download", lambda **kw: pytest.fail("local snapshot accessed HF"))
    head = embeddinggemma.load_embeddinggemma_head(str(snapshot), dtype)
    assert len(head) == 2 and all(type(layer) is nn.Linear for layer in head)
    assert set(head.state_dict()) == {"0.weight", "0.bias", "1.weight"}
    for index in range(2):
        saved = load_file(str(snapshot / f"{index + 2}_Dense/model.safetensors"))
        for key, value in saved.items():
            assert torch.equal(head[index].state_dict()[key.removeprefix("linear.")], value.to(dtype))
    assert head[0].in_features == head[-1].out_features == 2


def test_embeddinggemma_backbone_and_every_head_file_use_same_immutable_pin(snapshot, monkeypatch):
    calls, model_calls = [], []
    def download(**kwargs):
        calls.append(kwargs)
        return str(snapshot / kwargs["filename"])
    def backbone(name, **kwargs):
        model_calls.append((name, kwargs))
        return TinyBackbone()
    monkeypatch.setattr(embeddinggemma, "hf_hub_download", download)
    monkeypatch.setattr(language.AutoModel, "from_pretrained", backbone)
    encoder = language.LanguageEncoder(MODEL, torch_dtype=torch.float32, use_cache=False)
    assert model_calls == [(MODEL, {"dtype": torch.float32, "revision": REVISION})]
    assert calls == [
        {"repo_id": MODEL, "filename": f"{folder}/{filename}", "revision": REVISION}
        for folder in ("2_Dense", "3_Dense") for filename in ("config.json", "model.safetensors")
    ]
    assert encoder.model.config.use_cache is False


@pytest.mark.parametrize("name", [
    "example/unpinned", "s3://private/model", "https://example/model",
    "sentence-transformers/all-MiniLM-L6-v2", "Qwen/Qwen3-Embedding-4B",
])
def test_embeddinggemma_unknown_remote_is_rejected_before_loading(name, monkeypatch):
    monkeypatch.setattr(embeddinggemma, "hf_hub_download", lambda **kw: pytest.fail("unpinned download"))
    monkeypatch.setattr(language.AutoModel, "from_pretrained", lambda *a, **kw: pytest.fail("unpinned backbone"))
    with pytest.raises(ValueError, match="no pinned revision"):
        embeddinggemma.load_embeddinggemma_head(name, torch.float32)
    if name not in HF_REVISIONS:
        with pytest.raises(ValueError, match="no pinned revision|not remote URIs"):
            language.LanguageEncoder(name, use_cache=False)


@pytest.mark.parametrize("problem", ["activation", "missing", "extra"])
def test_load_embeddinggemma_head_rejects_incompatible_snapshot(snapshot, problem):
    folder = snapshot / "2_Dense"
    if problem == "activation":
        config = json.loads((folder / "config.json").read_text())
        config["activation_function"] = "torch.nn.ReLU"
        (folder / "config.json").write_text(json.dumps(config))
        error, match = ValueError, "Unexpected EmbeddingGemma activation"
    else:
        weights = load_file(str(folder / "model.safetensors"))
        if problem == "missing":
            weights.pop("linear.bias")
        else:
            weights["linear.extra"] = torch.ones(1)
        save_file(weights, str(folder / "model.safetensors"))
        error, match = RuntimeError, "Missing key|Unexpected key"
    with pytest.raises(error, match=match):
        embeddinggemma.load_embeddinggemma_head(str(snapshot), torch.float32)


@pytest.mark.parametrize("max_forward_batch", [1, 2, 8])
@pytest.mark.parametrize("doc_pool", ["first", "last", "mean", "weighted_mean"])
def test_embeddinggemma_masked_mean_projection_normalization_then_chunk_pooling(
    encoder_factory, max_forward_batch, doc_pool,
):
    encoder = encoder_factory(use_cache=False, max_forward_batch=max_forward_batch, doc_pool=doc_pool)
    inputs = batch()
    values = inputs["input_ids"].float()
    hidden = torch.stack((values, values.square() * 2), dim=-1)
    mask = inputs["attention_mask"].unsqueeze(-1)
    pooled = (hidden * mask).sum(1) / mask.sum(1)
    head = encoder.embedding_head
    projected = (pooled @ head[0].weight.T + head[0].bias) @ head[1].weight.T
    chunks = projected / projected.norm(dim=-1, keepdim=True)
    first = {
        "first": chunks[0], "last": chunks[1], "mean": chunks[:2].mean(0),
        "weighted_mean": (2 * chunks[0] + 3 * chunks[1]) / 5,
    }[doc_pool]
    torch.testing.assert_close(encoder(inputs), torch.stack((first, chunks[2])))
    assert [len(call) for call in encoder.model.calls] == (
        [1, 1, 1] if max_forward_batch == 1 else [2, 1] if max_forward_batch == 2 else [3]
    )


def test_embeddinggemma_dtype_context_and_pooling_guards(encoder_factory, snapshot):
    with pytest.raises(ValueError, match="not float16"):
        embeddinggemma.load_embeddinggemma_head(str(snapshot), torch.float16)
    with pytest.raises(ValueError, match="not float16"):
        encoder_factory(backbone_dtype=torch.float16)
    for pool in ("last", "first", "cls"):
        with pytest.raises(ValueError, match="requires token_pool='mean'"):
            encoder_factory(token_pool=pool)
    encoder = encoder_factory(use_cache=False)
    valid = {"input_ids": torch.ones(1, 2048, dtype=torch.long), "attention_mask": torch.ones(1, 2048)}
    assert encoder(valid).shape == (1, 2)
    with pytest.raises(ValueError, match="2048-token context"):
        encoder({key: torch.ones(1, 2049, dtype=value.dtype) for key, value in valid.items()})
    with torch.autocast("cpu", dtype=torch.float16):
        with pytest.raises(ValueError, match="not float16"):
            encoder(batch())
    with pytest.raises(ValueError, match="not float16"):
        encoder._pool_tokens(torch.ones(1, 2, 2, dtype=torch.float16), torch.ones(1, 2))
    bf16 = encoder_factory(backbone_dtype=torch.bfloat16, use_cache=False)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.isfinite(bf16(batch())).all()


def test_embeddinggemma_projection_width_guard(snapshot, encoder_factory):
    folder = snapshot / "3_Dense"
    config = json.loads((folder / "config.json").read_text())
    config["out_features"] = 3
    (folder / "config.json").write_text(json.dumps(config))
    save_file({"linear.weight": torch.ones(3, 3)}, str(folder / "model.safetensors"))
    with pytest.raises(ValueError, match="projection width must match hidden_size"):
        encoder_factory()


@pytest.mark.parametrize("residency", ["mmap", "memory"])
def test_embeddinggemma_frozen_cache_hash_checkpoint_and_two_stage_lifecycle(encoder_factory, tmp_path, residency):
    encoder = encoder_factory(freeze=True, cache_residency=residency, doc_pool="weighted_mean")
    assert not any(p.requires_grad for p in encoder.parameters())
    encoder.train()
    assert not encoder.model.training and not encoder.embedding_head.training
    expected = encoder(batch(), ids=["a", "b"])
    count = len(encoder.model.calls)
    torch.testing.assert_close(encoder(batch(), ids=["a", "b"]), expected)
    assert len(encoder.model.calls) == count
    # Only the second document is missing, so only its single chunk is encoded.
    torch.testing.assert_close(encoder(batch(), ids=["a", "c"]), expected)
    assert len(encoder.model.calls[-1]) == 1
    shards = encoder.cache_path() / "_shards"
    encoder.save_cache_shard(shards / "rank_0")
    encoder.merge_cache_shards(shards, 1)
    encoder.load_cache_from_disk(encoder.cache_path() / "embeddings")
    torch.testing.assert_close(encoder.cached_embeddings(["b", "a"]), expected.flip(0))
    pretrained = encoder.cache_path()
    original_hash = encoder._compute_weights_hash()
    checkpoint = {key: value.clone() for key, value in encoder.state_dict().items()}
    assert {key for key in checkpoint if key.startswith("embedding_head.")} == {
        "embedding_head.0.weight", "embedding_head.0.bias", "embedding_head.1.weight",
    }
    checkpoint["embedding_head.0.weight"][0, 0] += 1
    encoder.load_state_dict(checkpoint)
    encoder.disable_embedding_cache()
    assert not encoder._use_cache and not encoder._pending and not encoder._cache_id_to_idx
    assert encoder._compute_weights_hash() != original_hash
    encoder.embedding_head.requires_grad_(True)
    encoder.freeze_with_run_local_cache(tmp_path / "stage2")
    encoder.train()
    assert not any(p.requires_grad for p in encoder.parameters())
    assert not encoder.embedding_head.training
    assert encoder._run_local_cache and encoder._use_cache
    assert encoder.cache_path() != pretrained
    stage2 = encoder.cache_path()
    stage2.mkdir(parents=True)
    encoder(batch(), ids=["a", "b"])
    encoder.clear_run_local_cache()
    assert not stage2.exists() and pretrained.exists()
    assert not encoder._use_cache and not encoder._run_local_cache


def test_embeddinggemma_pretrained_cache_fingerprint_includes_head(encoder_factory):
    encoder = encoder_factory(freeze=True)
    digest = hashlib.sha256()
    for module in (encoder.model, encoder.embedding_head):
        for parameter in module.parameters():
            digest.update(parameter.detach().float().numpy().tobytes())
    assert encoder._weights_hash == digest.hexdigest()[:12]
    before = encoder.cache_path()
    with torch.no_grad():
        encoder.embedding_head[1].weight[0, 0] += 1
    encoder._weights_hash = encoder._compute_weights_hash()
    assert encoder.cache_path() != before


@pytest.mark.parametrize("use_lora", [False, True])
def test_embeddinggemma_real_local_backbone_and_lora_gradients(tmp_path, use_lora):
    root = tmp_path / "tiny-gemma"
    model = Gemma3TextModel(Gemma3TextConfig(
        vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, head_dim=4,
        max_position_embeddings=2048, sliding_window=32,
        use_bidirectional_attention=True, _attn_implementation="eager",
    ))
    model.save_pretrained(root)
    write_heads(root, width=8)
    encoder = language.LanguageEncoder(
        str(root), use_lora=use_lora, use_cache=False, gradient_checkpointing=True,
        torch_dtype=torch.float32, attn_implementation="eager",
    )
    output = encoder({"input_ids": torch.tensor([[2, 3, 4], [4, 5, 6]]), "attention_mask": torch.ones(2, 3)})
    assert output.shape == (2, 8) and torch.isfinite(output).all()
    torch.testing.assert_close(output.norm(dim=-1), torch.ones(2))
    output[:, 0].sum().backward()
    assert all(p.requires_grad != use_lora for p in encoder.embedding_head.parameters())
    if use_lora:
        trainable = {name: param for name, param in encoder.model.named_parameters() if param.requires_grad}
        assert trainable and all("lora_" in name for name in trainable)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable.values())
        assert all(p.grad is None for p in encoder.embedding_head.parameters())
    else:
        assert all(p.grad is not None for p in encoder.embedding_head.parameters())


@pytest.mark.parametrize("model_name", [*HF_REVISIONS, "all-MiniLM-L6-v2", "local", "~/local"])
def test_trace_and_query_tokenizers_share_pins_or_load_local_only(monkeypatch, tmp_path, model_name):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    language.resolve_model.cache_clear()
    if model_name in ("local", "~/local"):
        (tmp_path / "local").mkdir()
        resolved = str((tmp_path / "local").resolve())
        kwargs = {"local_files_only": True}
    else:
        resolved = "sentence-transformers/all-MiniLM-L6-v2" if model_name == "all-MiniLM-L6-v2" else model_name
        kwargs = {"revision": HF_REVISIONS[resolved]}
    calls = []
    def tokenizer(name, **kwargs):
        calls.append((name, kwargs))
        return SimpleNamespace(pad_token="pad", pad_token_id=0, model_max_length=2048)
    monkeypatch.setattr(language_data.AutoTokenizer, "from_pretrained", tokenizer)
    traces = language_data.LanguageTraceDataset(model_name, max_length=2048)
    tr_data.TRDataModule(B=1, trace_dataset=traces, query_model_name=model_name, download=False)
    assert calls == [(resolved, kwargs), (resolved, kwargs)]


@pytest.mark.parametrize("pool", ["mean", "last", "first", "cls"])
def test_existing_language_models_keep_pooling_and_backbone_only_hash(monkeypatch, pool):
    model = TinyBackbone(gemma=False)
    monkeypatch.setattr(language.AutoModel, "from_pretrained", lambda *a, **kw: model)
    monkeypatch.setattr(language, "load_embeddinggemma_head", lambda *a: pytest.fail("not Gemma"))
    encoder = language.LanguageEncoder("sentence-transformers/all-MiniLM-L6-v2", token_pool=pool, use_cache=False)
    assert encoder.embedding_head is None and model.config.use_cache is True
    hidden = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]]])
    expected = {"mean": [2.0, 3.0], "last": [3.0, 4.0], "first": [1.0, 2.0], "cls": [1.0, 2.0]}[pool]
    assert torch.equal(encoder._pool_tokens(hidden, torch.tensor([[1, 1, 0]])), torch.tensor([expected]))
    assert encoder._weights_hash == hashlib.sha256(model.weight.detach().numpy().tobytes()).hexdigest()[:12]
