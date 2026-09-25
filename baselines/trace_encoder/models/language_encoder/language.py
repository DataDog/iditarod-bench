import hashlib
import logging
import os
import shutil
from pathlib import Path
from typing import Literal

import datasets as hf_datasets
import numpy as np
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import AutoModel

from baselines.run_utils import resolve_model
from baselines.trace_encoder.models.language_encoder.embeddinggemma import (
    EMBEDDINGGEMMA_REVISIONS,
    load_embeddinggemma_head,
)

logger = logging.getLogger(__name__)

CACHE_ROOT = Path("data/cache/embeddings")
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_R = 16
LORA_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
_REMOTE_MODEL_REVISIONS = {
    "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "Qwen/Qwen3-Embedding-4B": "5cf2132abc99cad020ac570b19d031efec650f2b",
    **EMBEDDINGGEMMA_REVISIONS,
}


def build_language_encoder(model_name: str, **kwargs) -> "LanguageEncoder":
    """Build a transformer encoder from a public HF identifier or local model path."""
    return LanguageEncoder(model_name, **kwargs)


def _validate_cache_residency(value: str) -> Literal["mmap", "memory"]:
    if value not in ("mmap", "memory"):
        raise ValueError(
            f"embedding cache residency must be 'mmap' or 'memory', got {value!r}"
        )
    return value


class LanguageEncoder(nn.Module):
    """Text encoder using a pretrained transformer model.

    Accepts a batch dict with ``input_ids`` and ``attention_mask``.
    When the dict also contains ``chunks_per_doc``, chunk embeddings
    are automatically pooled into per-document embeddings via *doc_pool*.

    When ``freeze=True`` and ``use_cache=True``, embeddings are cached
    in memory on first forward and can be persisted to disk as Arrow
    datasets for reuse across runs.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        use_lora: bool = False,
        token_pool: str = "mean",
        doc_pool: str = "mean",
        freeze: bool = False,
        max_forward_batch: int = 64,
        gradient_checkpointing: bool = False,
        torch_dtype: torch.dtype | None = None,
        attn_implementation: str | None = None,
        use_cache: bool = True,
        force_rebuild_cache: bool = False,
        cache_residency: Literal["mmap", "memory"] = "mmap",
        cache_key_extra: str = "",
        cache_root: Path | str | None = None,
    ):
        super().__init__()
        # Keep the ORIGINAL model_name for cache keys (independent of the resolved model path), separate from the resolved path used for loading.
        self._model_name = model_name
        resolved = resolve_model(model_name)
        logger.info("Loading model weights: %s", resolved)
        load_kwargs: dict = {"dtype": torch_dtype or "auto"}
        if attn_implementation is not None:
            load_kwargs["attn_implementation"] = attn_implementation
        if not Path(resolved).is_dir():
            try:
                load_kwargs["revision"] = _REMOTE_MODEL_REVISIONS[resolved]
            except KeyError as exc:
                raise ValueError(f"Remote model {resolved!r} has no pinned revision") from exc
        self.model = AutoModel.from_pretrained(resolved, **load_kwargs)
        self.embedding_head = None
        if (
            getattr(self.model.config, "model_type", None) == "gemma3_text"
            and getattr(self.model.config, "use_bidirectional_attention", False)
        ):
            if token_pool != "mean":
                raise ValueError("EmbeddingGemma requires token_pool='mean'")
            # This is the transformer's autoregressive KV cache, unused for full-sequence
            # embeddings. The frozen embedding cache is configured separately below.
            self.model.config.use_cache = False
            self.embedding_head = load_embeddinggemma_head(resolved, self.model.dtype)
            if use_lora:
                self.embedding_head.requires_grad_(False)
            if self.embedding_head[-1].out_features != self.model.config.hidden_size:
                raise ValueError("EmbeddingGemma projection width must match hidden_size")
        if use_lora:
            self.model = get_peft_model(
                self.model,
                LoraConfig(
                    r=LORA_R,
                    lora_alpha=LORA_ALPHA,
                    lora_dropout=LORA_DROPOUT,
                    target_modules=list(LORA_TARGET_MODULES),
                    bias="none",
                ),
            )
            trainable = sum(
                parameter.numel()
                for parameter in self.model.parameters()
                if parameter.requires_grad
            )
            total = sum(parameter.numel() for parameter in self.model.parameters())
            logger.info(
                "Enabled LoRA: trainable=%s / total=%s parameters (%.4f%%)",
                f"{trainable:,}",
                f"{total:,}",
                100 * trainable / total,
            )
        # We pool last_hidden_state ourselves; the optional HF pooler output is never consumed.
        pooler = getattr(self.model, "pooler", None)
        if pooler is not None:
            for param in pooler.parameters():
                param.requires_grad = False
        if gradient_checkpointing:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
        self._weights_hash = self._compute_weights_hash()
        self.model.train()  # from_pretrained may load sub-modules in eval mode
        self._token_pool = token_pool
        self._doc_pool = doc_pool
        self._max_forward_batch = max_forward_batch
        self._freeze = freeze
        self._cache_key_extra = cache_key_extra
        self._cache_root = Path(cache_root) if cache_root is not None else CACHE_ROOT
        self._cache_residency = _validate_cache_residency(cache_residency)

        if freeze:
            for param in self.parameters():
                param.requires_grad = False
            # eval as well as requires_grad=False: a frozen backbone left in train mode still applies
            # DROPOUT, so its "frozen" embeddings are nondeterministic. That matters doubly here,
            # because the first miss is what gets written to the embedding cache, making the cached
            # value depend on which batch happened to miss it.
            self.model.eval()
            if self.embedding_head is not None:
                self.embedding_head.eval()

        # Embedding cache (active only when frozen)
        if use_cache and not freeze:
            logger.warning("use_cache=True has no effect when freeze=False as embeddings change every step - use_cache will be set to False")
        self._use_cache = use_cache and freeze
        self._run_local_cache = False
        self._init_embedding_cache(force_rebuild_cache)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def output_dim(self) -> int:
        return self.model.config.hidden_size

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, batch: dict[str, torch.Tensor], ids: list[str] | None = None) -> torch.Tensor:
        """Encode a batch of sequences. Returns [batch, dim].

        If *ids* is provided and the encoder is frozen with caching enabled,
        cached embeddings are returned for known IDs and only misses are
        forwarded through the transformer.

        If *chunks_per_doc* is present in the batch, sequences are treated
        as chunks and pooled into one embedding per document.
        """
        if self._use_cache and ids is not None:
            return self._cached_forward(batch, ids)

        embs = self._encode(batch["input_ids"],  batch["attention_mask"])
        if "chunks_per_doc" in batch:
            return self._pool_chunks(embs, batch["chunks_per_doc"], batch.get("chunk_lengths"))
        return embs

    def _cached_forward(self, batch: dict[str, torch.Tensor], ids: list[str]) -> torch.Tensor:
        device = batch["input_ids"].device
        n = len(ids)
        dim = self.output_dim

        all_cached = self.cached_embeddings(ids, device=device)
        if all_cached is not None:
            return all_cached

        # Lookup hits
        hit_embs: dict[int, torch.Tensor] = {}
        miss_indices: list[int] = []
        for i, id_ in enumerate(ids):
            emb = self._cache_lookup(id_)
            if emb is not None:
                hit_embs[i] = emb
            else:
                miss_indices.append(i)

        # Full hit — fast path
        if not miss_indices:
            result = torch.stack([hit_embs[i] for i in range(n)])
            return result.to(device)

        # Compute misses
        if "chunks_per_doc" in batch:
            miss_embs = self._compute_chunked_misses(batch, miss_indices)
        else:
            idx_t = torch.tensor(miss_indices, device=batch["input_ids"].device)
            sub_input_ids = batch["input_ids"][idx_t]
            sub_attention_mask = batch["attention_mask"][idx_t]
            miss_embs = self._encode(sub_input_ids, sub_attention_mask)

        # Store misses in pending cache
        for j, idx in enumerate(miss_indices):
            self._pending[ids[idx]] = miss_embs[j].detach().cpu()

        # Assemble result
        result = torch.empty(n, dim, device=device, dtype=miss_embs.dtype)
        for i, emb in hit_embs.items():
            result[i] = emb.to(device)
        for j, idx in enumerate(miss_indices):
            result[idx] = miss_embs[j]

        return result

    def _cache_lookup(self, id_: str) -> torch.Tensor | None:
        if id_ in self._pending:
            return self._pending[id_]
        if id_ in self._cache_id_to_idx:
            row_index = self._cache_id_to_idx[id_]
            if self._cache_embeddings_cpu is not None:
                return self._cache_embeddings_cpu[row_index]
            row = self._cache_embedding_view[row_index]
            return torch.from_numpy(np.asarray(row["embedding"], dtype=np.float32))
        return None

    def cached_embeddings(
        self,
        ids: list[str],
        *,
        device: torch.device | str | None = None,
    ) -> torch.Tensor | None:
        """Return cached embeddings in ``ids`` order, or ``None`` if any ID is absent.

        This method intentionally needs no token batch. FD can therefore bypass its expensive token
        store read/collation on a full cache hit. Disk-backed mode performs one vectorized Arrow take;
        memory mode performs one CPU ``index_select``. Pending entries are supported so later phases
        of a cold run can also skip tokens already encoded earlier in the same process.
        """
        if not self._use_cache or not ids:
            return None

        pending_positions: list[int] = []
        pending_embeddings: list[torch.Tensor] = []
        stored_positions: list[int] = []
        stored_rows: list[int] = []
        for position, id_ in enumerate(ids):
            pending = self._pending.get(id_)
            if pending is not None:
                pending_positions.append(position)
                pending_embeddings.append(pending)
                continue
            row_index = self._cache_id_to_idx.get(id_)
            if row_index is None:
                return None
            stored_positions.append(position)
            stored_rows.append(row_index)

        if not pending_positions:
            result = self._cached_rows(stored_rows)
        elif not stored_positions:
            result = torch.stack(pending_embeddings)
        else:
            stored = self._cached_rows(stored_rows)
            pending = torch.stack(pending_embeddings)
            dtype = torch.promote_types(stored.dtype, pending.dtype)
            result = torch.empty(len(ids), stored.shape[1], dtype=dtype)
            result[torch.tensor(stored_positions)] = stored.to(dtype=dtype)
            result[torch.tensor(pending_positions)] = pending.to(dtype=dtype)
        return result.to(device=device) if device is not None else result

    def _cached_rows(self, row_indices: list[int]) -> torch.Tensor:
        indices = torch.tensor(row_indices, dtype=torch.long)
        if self._cache_embeddings_cpu is not None:
            return self._cache_embeddings_cpu.index_select(0, indices)
        if self._cache_embedding_view is None:
            raise RuntimeError("embedding cache rows requested before the cache was loaded")
        values = self._cache_embedding_view[row_indices]["embedding"]
        return torch.from_numpy(np.asarray(values, dtype=np.float32))

    def _compute_chunked_misses(self, batch: dict[str, torch.Tensor], miss_indices: list[int]) -> torch.Tensor:
        chunks_per_doc = batch["chunks_per_doc"]
        chunk_lengths = batch.get("chunk_lengths")

        # Compute chunk offsets per doc
        offsets = [0]
        for cpd in chunks_per_doc:
            offsets.append(offsets[-1] + cpd)

        # Extract chunk ranges for missed docs
        miss_chunk_indices: list[int] = []
        miss_chunks_per_doc: list[int] = []
        miss_chunk_lengths_parts: list[torch.Tensor] = []
        for idx in miss_indices:
            start, end = offsets[idx], offsets[idx + 1]
            miss_chunk_indices.extend(range(start, end))
            miss_chunks_per_doc.append(end - start)
            if chunk_lengths is not None:
                miss_chunk_lengths_parts.append(chunk_lengths[start:end])

        idx_t = torch.tensor(miss_chunk_indices, device=batch["input_ids"].device)
        sub_input_ids = batch["input_ids"][idx_t]
        sub_attention_mask = batch["attention_mask"][idx_t]
        sub_embs = self._encode(sub_input_ids, sub_attention_mask)

        miss_chunk_lengths = torch.cat(miss_chunk_lengths_parts) if miss_chunk_lengths_parts else None
        return self._pool_chunks(sub_embs, miss_chunks_per_doc, miss_chunk_lengths)

    # ------------------------------------------------------------------
    # Encoding internals
    # ------------------------------------------------------------------

    def _encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Run the transformer + token pooling, sub-batched for large inputs."""
        if self.embedding_head is not None:
            if input_ids.shape[1] > self.model.config.max_position_embeddings:
                raise ValueError("EmbeddingGemma inputs must fit its 2048-token context; enable chunking")
            device_type = input_ids.device.type
            if torch.is_autocast_enabled(device_type) and torch.get_autocast_dtype(device_type) == torch.float16:
                raise ValueError("EmbeddingGemma requires float32 or bfloat16, not float16")
        n = input_ids.size(0)
        if n <= self._max_forward_batch:
            out = self.model(input_ids=input_ids, attention_mask=attention_mask)
            return self._pool_tokens(out.last_hidden_state, attention_mask)

        parts: list[torch.Tensor] = []
        for i in range(0, n, self._max_forward_batch):
            j = min(i + self._max_forward_batch, n)
            out = self.model(input_ids=input_ids[i:j], attention_mask=attention_mask[i:j])
            parts.append(self._pool_tokens(out.last_hidden_state, attention_mask[i:j]))
        return torch.cat(parts, dim=0)

    def _pool_tokens(self, last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Pool token-level hidden states into a single embedding per sequence."""
        strategy = self._token_pool
        if strategy in ("cls", "first"):
            return last_hidden_state[:, 0]
        if strategy == "last":
            seq_lengths = attention_mask.sum(dim=1) - 1
            return last_hidden_state[torch.arange(last_hidden_state.size(0), device=last_hidden_state.device), seq_lengths]
        if strategy == "mean":
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            if self.embedding_head is not None:
                if last_hidden_state.dtype == torch.float16:
                    raise ValueError("EmbeddingGemma requires float32 or bfloat16, not float16")
                projected = self.embedding_head(pooled.to(self.embedding_head[0].weight.dtype))
                return nn.functional.normalize(projected, p=2, dim=-1)
            return pooled
        raise ValueError(f"Unknown token_pool: {strategy!r}")

    def _pool_chunks(
        self,
        chunk_embeds: torch.Tensor,
        chunks_per_doc: list[int],
        chunk_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Aggregate chunk embeddings into per-document embeddings."""
        doc_embeds: list[torch.Tensor] = []
        offset = 0
        for n_chunks in chunks_per_doc:
            chunk_slice = chunk_embeds[offset : offset + n_chunks]
            if self._doc_pool == "first":
                doc_embeds.append(chunk_slice[0])
            elif self._doc_pool == "last":
                doc_embeds.append(chunk_slice[-1])
            elif self._doc_pool == "mean":
                doc_embeds.append(chunk_slice.mean(dim=0))
            elif self._doc_pool == "weighted_mean":
                weights = chunk_lengths[offset : offset + n_chunks].float()
                weights = weights / weights.sum().clamp(min=1e-9)
                doc_embeds.append((chunk_slice * weights.unsqueeze(-1)).sum(dim=0))
            else:
                raise ValueError(f"Unknown doc_pool: {self._doc_pool!r}")
            offset += n_chunks
        return torch.stack(doc_embeds)

    # ------------------------------------------------------------------
    # Cache persistence (called by TRDualEncoder for DDP coordination)
    # ------------------------------------------------------------------

    def train(self, mode: bool = True):
        """Keep a frozen backbone in eval, since Lightning calls ``train()`` on the tree each epoch."""
        super().train(mode)
        model = getattr(self, "model", None)
        if self._freeze and model is not None:
            model.eval()
            if self.embedding_head is not None:
                self.embedding_head.eval()
        return self

    def disable_embedding_cache(self) -> None:
        """Discard pretrained cache state when checkpoint weights replace the backbone."""
        self._use_cache = False
        self._init_embedding_cache(force_rebuild_cache=False)

    def freeze_with_run_local_cache(self, cache_root: Path | str) -> None:
        """Freeze learned weights in a fresh, caller-owned run namespace shared by ranks."""
        for parameter in self.parameters():
            parameter.requires_grad = False
        self.model.eval()
        if self.embedding_head is not None:
            self.embedding_head.eval()
        self._freeze = True
        self._cache_root = Path(cache_root)
        self._use_cache = True
        self._run_local_cache = True
        self._init_embedding_cache(force_rebuild_cache=False)

    def clear_run_local_cache(self) -> None:
        """Release only the run-local cache, never the reusable pretrained store."""
        if not self._run_local_cache:
            return
        cache_path = self.cache_path()
        self.disable_embedding_cache()
        shutil.rmtree(cache_path, ignore_errors=True)
        self._run_local_cache = False

    def _compute_weights_hash(self) -> str:
        """SHA-256 of model weights (computed once at init, before device transfer)."""
        h = hashlib.sha256()
        for p in self.model.parameters():
            h.update(p.data.cpu().float().numpy().tobytes())
        if self.embedding_head is not None:
            for p in self.embedding_head.parameters():
                h.update(p.data.cpu().float().numpy().tobytes())
        return h.hexdigest()[:12]

    def _cache_dirname(self) -> str:
        """Model/preprocessing fingerprint under the local cache root."""
        short_name = self._model_name.rsplit("/", 1)[-1]
        if getattr(self, "_run_local_cache", False):
            # The caller supplies a fresh run/tower namespace shared across ranks.
            # Pre-DDP hashes can differ even though learned weights are synchronized.
            return f"{short_name}_run_local"
        # ``eval`` marks the deterministic (dropout-off) regime: caches written before that fix hold
        # dropout-contaminated embeddings and must not be reused.
        key = (f"{self._model_name}:{self._token_pool}:{self._doc_pool}:{self._cache_key_extra}:"
               f"{self._weights_hash}:eval")
        h = hashlib.sha256(key.encode()).hexdigest()[:12]
        return f"{short_name}_{h}"

    def cache_path(self) -> Path:
        return self._cache_root / self._cache_dirname()


    def has_pending_cache(self) -> bool:
        return self._use_cache and len(self._pending) > 0

    def save_cache_shard(self, shard_path: Path) -> None:
        """Write the pending in-memory cache as an Arrow dataset shard."""
        if not self._pending:
            return
        ids = list(self._pending.keys())
        embeddings = [self._pending[id_].tolist() for id_ in ids]
        ds = hf_datasets.Dataset.from_dict({"id": ids, "embedding": embeddings})
        shard_path.parent.mkdir(parents=True, exist_ok=True)
        ds.save_to_disk(str(shard_path))
        logger.info("Saved embedding cache shard (%d entries) -> %s", len(ids), shard_path)

    def merge_cache_shards(self, shard_dir: Path, world_size: int) -> None:
        """Merge per-rank shards into a single Arrow dataset (rank 0 only)."""
        all_datasets = []
        for r in range(world_size):
            shard_path = shard_dir / f"rank_{r}"
            if shard_path.exists():
                all_datasets.append(hf_datasets.load_from_disk(str(shard_path)))
        if not all_datasets:
            return

        merged = hf_datasets.concatenate_datasets(all_datasets)

        # Deduplicate (DistributedSampler padding can cause duplicates)
        seen: set[str] = set()
        keep: list[int] = []
        for i, id_ in enumerate(merged["id"]):
            if id_ not in seen:
                seen.add(id_)
                keep.append(i)
        merged = merged.select(keep)

        # Append to existing cache if present
        final_dir = self.cache_path() / "embeddings"
        if (final_dir / "_COMPLETE").exists():
            existing = hf_datasets.load_from_disk(str(final_dir))
            existing_ids = set(existing["id"])
            new_only = [i for i, id_ in enumerate(merged["id"]) if id_ not in existing_ids]
            if new_only:
                merged = hf_datasets.concatenate_datasets([existing, merged.select(new_only)])
            else:
                # Nothing new to add
                shutil.rmtree(shard_dir, ignore_errors=True)
                return
            del existing

        # Release any mmap'd dataset before overwriting
        self._cache_ds = None
        self._cache_embedding_view = None
        self._cache_embeddings_cpu = None
        self._cache_id_to_idx.clear()

        # Write to temp dir then replace (Arrow can't overwrite mmap'd files)
        tmp_dir = self.cache_path() / "_embeddings_tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        merged.save_to_disk(str(tmp_dir))
        if final_dir.exists():
            shutil.rmtree(final_dir)
        tmp_dir.rename(final_dir)
        (final_dir / "_COMPLETE").touch()
        logger.info("Merged embedding cache (%d entries) -> %s", len(merged), final_dir)

        # Clean up shards
        shutil.rmtree(shard_dir, ignore_errors=True)


    def _init_embedding_cache(self, force_rebuild_cache: bool) -> None:
        """Initialize local cache state, optionally rebuilding."""
        self._pending: dict[str, torch.Tensor] = {}
        self._cache_ds: hf_datasets.Dataset | None = None
        self._cache_embedding_view: hf_datasets.Dataset | None = None
        self._cache_embeddings_cpu: torch.Tensor | None = None
        self._cache_id_to_idx: dict[str, int] = {}
        if not self._use_cache:
            return
        if force_rebuild_cache:
            cache_dir = self.cache_path()
            if cache_dir.exists():
                # ignore_errors=True so concurrent ranks racing on the same
                # destructive rmtree don't crash with FileNotFoundError when
                # one rank deletes between another rank's exists() and rmtree.
                shutil.rmtree(cache_dir, ignore_errors=True)
                logger.info("Deleted existing embedding cache: %s", cache_dir)
        else:
            self._try_load_cache()

    def load_cache_from_disk(self, embeddings_dir: Path) -> None:
        """Load the merged Arrow cache and clear pending entries."""
        if not (embeddings_dir / "_COMPLETE").exists():
            return
        self._cache_ds = hf_datasets.load_from_disk(str(embeddings_dir))
        cache_size = len(self._cache_ds)
        self._cache_id_to_idx = {id_: i for i, id_ in enumerate(self._cache_ds["id"])}
        self._cache_embedding_view = self._cache_ds.with_format("numpy", columns=["embedding"])
        self._cache_embeddings_cpu = None
        if self._cache_residency == "memory":
            values = self._cache_embedding_view[:]["embedding"]
            self._cache_embeddings_cpu = torch.from_numpy(
                np.ascontiguousarray(values, dtype=np.float32)
            )
            logger.info(
                "Resident embedding cache: %.1f MiB CPU RAM",
                self._cache_embeddings_cpu.numel() * self._cache_embeddings_cpu.element_size()
                / 1024**2,
            )
            # The resident tensor owns its NumPy backing. Release Arrow mmap handles: full-hit reads
            # now need only the id map + contiguous CPU matrix, and merge explicitly reloads later.
            self._cache_embedding_view = None
            self._cache_ds = None
        self._pending.clear()
        logger.info(
            "Loaded embedding cache (%d entries, residency=%s) from %s",
            cache_size,
            self._cache_residency,
            embeddings_dir,
        )

    def _try_load_cache(self) -> bool:
        """Try loading an existing cache from disk at init time."""
        embeddings_dir = self.cache_path() / "embeddings"
        if (embeddings_dir / "_COMPLETE").exists():
            self.load_cache_from_disk(embeddings_dir)
            return True
        return False
