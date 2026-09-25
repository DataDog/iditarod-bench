from __future__ import annotations

import json
import logging
import shutil
from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterator

import datasets as hf_datasets
import numpy as np
import pyarrow as pa
import torch
from datasets.arrow_writer import ArrowWriter
from tqdm import tqdm
from transformers import AutoTokenizer

from baselines.run_utils import resolve_model
from baselines.trace_encoder.data.dataset import (
    TraceBatch,
    TraceDataset,
    TraceSample,
)
from baselines.trace_encoder.models.language_encoder.embeddinggemma import EMBEDDINGGEMMA_REVISIONS

logger = logging.getLogger(__name__)

# Rows streamed to the Arrow file per write_batch (bounds persist peak RAM). Mirrors vector.py.
_PERSIST_BATCH = 256


class _CompressedArrowWriter(ArrowWriter):
    """Seekable Arrow-file writer with transparent IPC compression for large token stores."""

    class _WRITER_CLASS(pa.ipc.RecordBatchFileWriter):
        def __init__(self, sink, schema):
            super().__init__(
                sink, schema, options=pa.ipc.IpcWriteOptions(compression="zstd")
            )


class LanguageTraceDataset(TraceDataset):
    """Language traces: spans -> serialized text -> tokenized (flat or chunked), cached as Arrow
    ``{trace_id, input_ids, attention_mask}``"""

    encoder_type = "language"
    state_filename = None  # pretrained tokenizer - no fitted state
    # serialize+tokenize is independent per trace -> shard the build across workers; the inherited
    # (Arrow) merge_shards concatenates the shards' token stores. (No fitted state -> no parallel fit.)
    parallel_build_ok = True

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        max_length: int | None = None,
        chunking: bool = False,
        chunk_size: int | None = None,
        overlap: int = 0,
        tokenizer_batch_size: int = 64,
    ) -> None:
        super().__init__()
        self._model_name = model_name
        self._chunking = chunking
        self._chunk_size = chunk_size
        self._overlap = overlap
        self._tokenizer_batch_size = tokenizer_batch_size

        resolved = resolve_model(model_name)
        logger.info("Loading trace tokenizer: %s", resolved)
        tokenizer_kwargs = {}
        if not Path(resolved).is_dir() and resolved in EMBEDDINGGEMMA_REVISIONS:
            tokenizer_kwargs["revision"] = EMBEDDINGGEMMA_REVISIONS[resolved]
        self._tokenizer = AutoTokenizer.from_pretrained(resolved, **tokenizer_kwargs)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._pad_token_id = self._tokenizer.pad_token_id or 0
        self._max_length = self._resolve_max_length(max_length)
        logger.info(
            "LanguageTraceDataset: model=%s, max_length=%d, chunking=%s",
            resolved,
            self._max_length,
            chunking,
        )

    @classmethod
    def from_config(cls, cfg: Any) -> "LanguageTraceDataset":
        return cls(
            model_name=cfg.model_name,
            max_length=getattr(cfg, "max_length", None),
            chunking=getattr(cfg, "chunking", False),
            chunk_size=getattr(cfg, "chunk_size", None),
            overlap=getattr(cfg, "overlap", 0),
            tokenizer_batch_size=getattr(cfg, "tokenizer_batch_size", 64),
        )

    @property
    def max_length(self) -> int:
        """Resolved trace max token length - read by the datamodule cache key."""
        return self._max_length

    # -- build-time ----------------------------------------------------------
    def fit(self, spans, train_ids: set[str]) -> None:
        pass  # tokenizer is pretrained - nothing to fit

    @property
    def state_is_split_dependent(self) -> bool:
        """Keep language stores scoped to the selected split and trace cap.

        Tokenisation itself is pretrained and label-free, but an uncapped universal FD store is
        roughly an order of magnitude larger than the traces a capped run actually consumes.  A
        split-scoped store remains reusable across model seeds because FD sampling uses the fixed
        split seed, while its cache key safely records the split and cap.
        """
        return True

    def fit_streaming(self, span_frames) -> None:
        pass  # no fitted state - no-op (and never iterates the generator, so it triggers no source reads)

    def build(self, spans, progress: bool = True) -> Iterator[tuple[str, Any]]:
        # Serialize and tokenize only one small trace batch at a time. The former serialize_traces()
        # materialized every JSON document in an instance before tokenization; combined with a 5000-
        # document overflow-tokenizer call, long FD traces drove individual builders above 300 GB RSS.
        texts: dict[str, str] = {}
        for trace_id, group in spans.groupby("trace_id"):
            texts[trace_id] = json.dumps(group.to_dict(orient="records"))
            if len(texts) >= self._tokenizer_batch_size:
                yield from self._tokenize_texts(texts, chunking=self._chunking)
                texts.clear()
        if texts:
            yield from self._tokenize_texts(texts, chunking=self._chunking)

    # Flat: one token sequence per trace. Chunked: a list of windows per trace (nested Sequence).
    # Tokenizer outputs are unpadded here, so every attention-mask value is one. Persisting that
    # redundant column consumed about 20% of the very large FD language stores; reconstruct it in
    # decode() instead and leave padding-aware masks to collate().
    _FLAT_FEATURES = hf_datasets.Features(
        {
            "trace_id": hf_datasets.Value("string"),
            "input_ids": hf_datasets.Sequence(hf_datasets.Value("int32")),
        }
    )
    _CHUNKED_FEATURES = hf_datasets.Features(
        {
            "trace_id": hf_datasets.Value("string"),
            "input_ids": hf_datasets.Sequence(
                hf_datasets.Sequence(hf_datasets.Value("int32"))
            ),
        }
    )

    def _features(self) -> "hf_datasets.Features":
        return self._CHUNKED_FEATURES if self._chunking else self._FLAT_FEATURES

    def persist(self, samples: Iterator[tuple[str, Any]], cache_dir: Path) -> None:
        # STREAM each trace's tokens straight into the target Arrow file in small batches. The old
        # list(samples)->from_dict->save_to_disk held the whole shard's chunk lists in RAM (~many
        # chunks/trace for long docs) + a from_dict copy + a save_to_disk 2x-disk copy, OOMing the node
        # when W build workers run concurrently. ArrowWriter buffers only _PERSIST_BATCH rows and writes
        # directly to the final dir (mirrors vector.py's fix; decode/schema unchanged).
        out = cache_dir / "traces"
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        fname = "data-00000-of-00001.arrow"
        writer = _CompressedArrowWriter(
            features=self._features(),
            path=str(out / fname),
            writer_batch_size=_PERSIST_BATCH,
        )
        batch: list[dict] = []
        trace_ids: list[str] = []
        chunk_counts: list[int] = []
        batch_rows: list[int] = []

        def _flush():
            if batch:
                trace_ids.extend(row["trace_id"] for row in batch)
                chunk_counts.extend(
                    len(row["input_ids"]) if self._chunking else 1 for row in batch
                )
                batch_rows.append(len(batch))
                writer.write_batch({k: [r[k] for r in batch] for k in batch[0]})
                batch.clear()

        for tid, tokens in samples:
            batch.append(self._encode_row(tid, tokens))
            if len(batch) >= _PERSIST_BATCH:
                _flush()
        _flush()
        if not isinstance(writer.pa_writer, _CompressedArrowWriter._WRITER_CLASS):
            raise RuntimeError(
                "language cache writer did not install the compressed Arrow writer"
            )
        _, logical_bytes = writer.finalize()
        writer.close()
        file_bytes = (out / fname).stat().st_size
        ratio = logical_bytes / max(file_bytes, 1)
        if logical_bytes >= 64 * 1024**2 and ratio < 1.2:
            raise RuntimeError(
                f"language cache compression ineffective: logical/file ratio={ratio:.3f}"
            )
        logger.info(
            "Persisted compressed language shard: logical=%d file=%d ratio=%.3f",
            logical_bytes,
            file_bytes,
            ratio,
        )
        self._write_arrow_dir_metadata(out, [fname], self._features())
        self._write_language_index(out, [fname], [batch_rows], trace_ids, chunk_counts)

    def merge_shards(self, shard_dirs: list[str], cache_dir: Path) -> None:
        """Validate and rename compressed Arrow files without eager decompression or re-encoding."""
        if not shard_dirs:
            raise RuntimeError("merge_shards: no shards to merge")
        out = cache_dir / "traces"
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)

        seen: set[str] = set()
        ordered_trace_ids: list[str] = []
        ordered_chunk_counts: list[int] = []
        batch_rows_by_file: list[list[int]] = []
        total = 0
        shard_files: list[tuple[str, list[Path]]] = []
        for shard_dir in shard_dirs:
            src = Path(shard_dir) / "traces"
            files = sorted(src.glob("data-*.arrow"))
            if not files:
                raise RuntimeError(f"shard {shard_dir}: no data-*.arrow under {src}")
            if src.stat().st_dev != out.stat().st_dev:
                raise RuntimeError(
                    f"language shard and merged cache are on different filesystems: {src} vs {out}"
                )
            shard_index = json.loads((src / "language_index.json").read_text())
            if shard_index.get("version") != 2:
                raise RuntimeError(f"unsupported language shard index in {src}")
            indexed_files = shard_index["data_files"]
            if indexed_files != [path.name for path in files]:
                raise RuntimeError(f"language shard file index mismatch in {src}")
            shard_batch_rows = shard_index["batch_rows_by_file"]
            shard_trace_ids = shard_index["trace_ids"]
            shard_chunk_counts = shard_index["chunk_counts"]
            if (
                len(shard_batch_rows) != len(files)
                or sum(sum(rows) for rows in shard_batch_rows) != len(shard_trace_ids)
                or len(shard_trace_ids) != len(shard_chunk_counts)
            ):
                raise RuntimeError(f"invalid language shard index cardinality in {src}")
            for path, file_batch_rows in zip(files, shard_batch_rows):
                with pa.memory_map(str(path), "r") as source:
                    reader = pa.ipc.open_file(source)
                    if (
                        reader.schema.get_field_index("trace_id") < 0
                        or reader.schema.get_field_index("input_ids") < 0
                        or reader.num_record_batches != len(file_batch_rows)
                    ):
                        raise RuntimeError(
                            f"language shard Arrow footer mismatch in {path}"
                        )
                batch_rows_by_file.append(list(file_batch_rows))
            for trace_id in shard_trace_ids:
                if trace_id in seen:
                    raise RuntimeError(
                        f"duplicate trace_id across shards: {trace_id!r}"
                    )
                seen.add(trace_id)
                ordered_trace_ids.append(trace_id)
            ordered_chunk_counts.extend(shard_chunk_counts)
            total += len(shard_trace_ids)
            shard_files.append((shard_dir, files))

        n_files = sum(len(files) for _, files in shard_files)
        data_files: list[str] = []
        for shard_dir, files in shard_files:
            for path in files:
                fname = f"data-{len(data_files):05d}-of-{n_files:05d}.arrow"
                shutil.move(str(path), str(out / fname))
                data_files.append(fname)
            shutil.rmtree(shard_dir, ignore_errors=True)
        self._write_arrow_dir_metadata(out, data_files, self._features())
        self._write_language_index(
            out,
            data_files,
            batch_rows_by_file,
            ordered_trace_ids,
            ordered_chunk_counts,
        )
        logger.info(
            "merge_shards: %d compressed files -> %d rows in %s",
            n_files,
            total,
            out,
        )

    @staticmethod
    def _write_language_index(
        out: Path,
        data_files: list[str],
        batch_rows_by_file: list[list[int]],
        trace_ids: list[str],
        chunk_counts: list[int],
    ) -> None:
        """Persist a compact id/batch index so readers never scan compressed token payloads."""
        (out / "language_index.json").write_text(
            json.dumps(
                {
                    "version": 2,
                    "data_files": data_files,
                    "batch_rows_by_file": batch_rows_by_file,
                    "trace_ids": trace_ids,
                    "chunk_counts": chunk_counts,
                },
                separators=(",", ":"),
            )
        )

    def _encode_row(self, tid: str, tokens: Any) -> dict:
        """One persisted row. Chunked (``tokens`` is a list of ``{input_ids, attention_mask}`` windows)
        -> nested lists; flat -> the single sequence. Same shape the old from_dict produced, so decode
        is unchanged."""
        if isinstance(tokens, list):  # chunked
            return {
                "trace_id": tid,
                "input_ids": [c["input_ids"] for c in tokens],
            }
        return {"trace_id": tid, "input_ids": tokens["input_ids"]}

    def write_manifest(self, cache_dir: Path) -> None:
        (cache_dir / "language_manifest.json").write_text(
            json.dumps(
                {
                    "encoder_type": self.encoder_type,
                    "cache_fingerprint": self.cache_fingerprint(),
                    "model_name": self._model_name,
                    "chunking": self._chunking,
                }
            )
        )

    def save_state(self, cache_dir: Path) -> None:
        pass  # no fitted state (pretrained tokenizer)

    def cache_fingerprint(self) -> str:
        # All tokenization inputs that change the cached token ids. (chunk_size was previously
        # absent from the datamodule key - including it here closes that gap.)
        return (
            f":model={self._model_name}:max_len={self._max_length}"
            f":chunking={self._chunking}:chunk_size={self._chunk_size}:overlap={self._overlap}"
            ":storage=implicit_attention_seekable_zstd_v3"
        )

    @property
    def cache_label(self) -> str:
        return f"language_{self._model_name.replace('/', '_')}"

    # -- read-time ------------------------------------------------------------
    def load_state(self, path: Path) -> None:
        pass  # no fitted state

    def attach(self, cache_dir: Path) -> None:
        """Index compressed record batches while retaining only a bounded batch LRU in RAM."""
        traces_dir = cache_dir / "traces"
        index = json.loads((traces_dir / "language_index.json").read_text())
        if index.get("version") != 2:
            raise RuntimeError(f"unsupported language cache index in {traces_dir}")
        self._arrow_paths = [traces_dir / filename for filename in index["data_files"]]
        self._open_arrow_readers()
        self._batch_starts: list[int] = []
        self._batch_locations: list[tuple[int, int]] = []
        self._batch_cache: OrderedDict[tuple[int, int], pa.RecordBatch] = OrderedDict()
        self._id_to_idx = {}

        total = 0
        batch_rows_by_file = index["batch_rows_by_file"]
        if len(batch_rows_by_file) != len(self._arrow_readers):
            raise RuntimeError(
                f"language cache index/file count mismatch in {traces_dir}"
            )
        for file_index, (reader, batch_rows) in enumerate(
            zip(self._arrow_readers, batch_rows_by_file)
        ):
            trace_col = reader.schema.get_field_index("trace_id")
            if trace_col < 0 or reader.schema.get_field_index("input_ids") < 0:
                raise RuntimeError(
                    "invalid language cache schema in "
                    f"{self._arrow_paths[file_index]}"
                )
            if len(batch_rows) != reader.num_record_batches:
                raise RuntimeError(
                    "language cache batch index mismatch in "
                    f"{self._arrow_paths[file_index]}"
                )
            for batch_index, n_rows in enumerate(batch_rows):
                self._batch_starts.append(total)
                self._batch_locations.append((file_index, batch_index))
                total += n_rows
        trace_ids = index["trace_ids"]
        chunk_counts = index["chunk_counts"]
        if total == 0 or total != len(trace_ids) or total != len(chunk_counts):
            raise RuntimeError(
                f"language cache index cardinality mismatch: {traces_dir}"
            )
        self._id_to_idx = {trace_id: row for row, trace_id in enumerate(trace_ids)}
        self._chunk_counts = np.asarray(chunk_counts, dtype=np.uint32)
        if len(self._id_to_idx) != total:
            raise RuntimeError(f"duplicate trace_id in language cache: {traces_dir}")
        logger.info(
            "Attached lazy compressed language cache: %d rows / %d batches / %d files",
            total,
            len(self._batch_locations),
            len(self._arrow_paths),
        )

    def __getstate__(self) -> dict[str, Any]:
        """Drop non-picklable Arrow handles before spawning DataLoader workers."""
        state = self.__dict__.copy()
        state["_arrow_sources"] = []
        state["_arrow_readers"] = []
        state["_batch_cache"] = OrderedDict()
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Reopen the compressed Arrow store inside a spawned worker."""
        self.__dict__.update(state)
        if getattr(self, "_arrow_paths", None):
            self._open_arrow_readers()

    def _open_arrow_readers(self) -> None:
        self._arrow_sources = [
            pa.memory_map(str(path), "r") for path in self._arrow_paths
        ]
        self._arrow_readers = [
            pa.ipc.open_file(source) for source in self._arrow_sources
        ]

    def model_input_spec(self) -> dict[str, Any]:
        return {}  # language encoder is built from model_name - no fitted dims

    def chunk_counts(self, trace_ids: list[str]) -> list[int]:
        """Return each trace's cached number of token windows without decoding token payloads."""
        if not self._chunking:
            raise RuntimeError("Chunk counts require a chunked language trace dataset")
        if not getattr(self, "_arrow_readers", None):
            raise RuntimeError("attach() must run before requesting chunk counts")
        row_indices = self._rows_to_indices(trace_ids)
        return self._chunk_counts[row_indices].astype(np.int64).tolist()

    def get_many(self, trace_ids: list[str], augment: bool = False) -> list[Any]:
        rows = self._get_raw_rows(trace_ids)
        samples = [self.decode(row) for row in rows]
        return (
            [self._apply_augment(sample) for sample in samples] if augment else samples
        )

    def decode(self, raw_row: Any) -> Any:
        if self._chunking:
            return [
                {"input_ids": chunk, "attention_mask": [1] * len(chunk)}
                for chunk in raw_row["input_ids"]
            ]
        input_ids = raw_row["input_ids"]
        return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids)}

    def _get_row(self, idx: int) -> Any:
        return self._get_rows_by_index([idx])[0]

    def _get_raw_rows(self, trace_ids: list[str]) -> list[dict[str, Any]]:
        return self._get_rows_by_index(self._rows_to_indices(trace_ids))

    def _get_rows_by_index(self, row_indices: list[int]) -> list[dict[str, Any]]:
        grouped: dict[int, list[tuple[int, int]]] = {}
        for output_index, row_index in enumerate(row_indices):
            batch_slot = bisect_right(self._batch_starts, row_index) - 1
            if batch_slot < 0:
                raise IndexError(row_index)
            local_index = row_index - self._batch_starts[batch_slot]
            grouped.setdefault(batch_slot, []).append((output_index, local_index))

        rows: list[dict[str, Any] | None] = [None] * len(row_indices)
        for batch_slot, requested in grouped.items():
            batch = self._load_batch(batch_slot)
            local_indices = [local_index for _, local_index in requested]
            selected = batch.take(pa.array(local_indices, type=pa.int64())).to_pylist()
            for (output_index, _), row in zip(requested, selected):
                rows[output_index] = row
        return [row for row in rows if row is not None]

    def _load_batch(self, batch_slot: int) -> pa.RecordBatch:
        location = self._batch_locations[batch_slot]
        if location in self._batch_cache:
            batch = self._batch_cache.pop(location)
            self._batch_cache[location] = batch
            return batch
        file_index, batch_index = location
        batch = self._arrow_readers[file_index].get_batch(batch_index)
        self._batch_cache[location] = batch
        while len(self._batch_cache) > 2:
            self._batch_cache.popitem(last=False)
        return batch

    def empty(self) -> Any:
        if self._chunking:
            return [{"input_ids": [0], "attention_mask": [0]}]
        return {"input_ids": [0], "attention_mask": [0]}

    def collate(
        self,
        samples: list[TraceSample | None],
        dense_keep: frozenset[str] | None = None,
    ) -> TraceBatch:
        # dense_keep is graph-only (no dense struct here); accepted for the uniform collate contract.
        resolved = [s if s is not None else self.empty() for s in samples]
        if isinstance(resolved[0], list):  # chunked
            return _pad_chunked_batch(tuple(resolved), self._pad_token_id)
        return pad_batch(tuple(resolved), self._pad_token_id)

    # -- internal tokenization engine -----------------------------------------
    def _resolve_max_length(self, max_length: int | None) -> int:
        if max_length is not None:
            return max_length
        tok_max = getattr(self._tokenizer, "model_max_length", None)
        if tok_max is None or tok_max > 1_000_000:
            return 512
        return tok_max

    def _tokenize_texts(
        self,
        texts: dict[str, str],
        chunking: bool,
        texts_per_call: int | None = None,
    ) -> Iterator[tuple[str, Any]]:
        """Tokenize trace texts, yielding ``(trace_id, tokens)`` per trace and holding only one
        tokenizer batch in RAM at a time (never the whole shard's chunk lists).

        ``chunking`` controls token-level windowing (one long trace -> N overlapping windows of
        *chunk_size* tokens). ``texts_per_call`` controls how many traces are passed to the
        tokenizer in a single call (None = all at once).
        """
        ids = list(texts.keys())
        raw_texts = list(texts.values())
        logger.info("Tokenizing %d texts (chunking=%s)...", len(raw_texts), chunking)
        tpc = texts_per_call or self._tokenizer_batch_size
        if chunking:
            yield from self._tokenize_chunked(ids, raw_texts, tpc)
        else:
            yield from self._tokenize_flat(ids, raw_texts, tpc)

    def _tokenize_chunked(
        self,
        ids: list[str],
        raw_texts: list[str],
        texts_per_call: int,
    ) -> Iterator[tuple[str, list[dict]]]:
        chunk_size = self._chunk_size or self._max_length
        for start in tqdm(
            range(0, len(raw_texts), texts_per_call), desc="Tokenizing chunked"
        ):
            end = min(start + texts_per_call, len(raw_texts))
            batch_ids = ids[start:end]
            encoded = self._tokenizer(
                raw_texts[start:end],
                truncation=True,
                max_length=chunk_size,
                stride=self._overlap,
                return_overflowing_tokens=True,
                padding=False,
                return_attention_mask=True,
            )
            sample_map = encoded.get(
                "overflow_to_sample_mapping",
                list(range(end - start)),
            )
            chunks_by_sample: dict[int, list[dict]] = {}
            for chunk_idx, sample_idx in enumerate(sample_map):
                chunks_by_sample.setdefault(sample_idx, []).append(
                    {
                        "input_ids": encoded["input_ids"][chunk_idx],
                        "attention_mask": encoded["attention_mask"][chunk_idx],
                    }
                )
            for i, text_id in enumerate(batch_ids):
                yield text_id, chunks_by_sample.get(i, [])
            del encoded, sample_map, chunks_by_sample

    def _tokenize_flat(
        self,
        ids: list[str],
        raw_texts: list[str],
        texts_per_call: int,
    ) -> Iterator[tuple[str, dict]]:
        for start in tqdm(
            range(0, len(raw_texts), texts_per_call), desc="Tokenizing flat"
        ):
            end = min(start + texts_per_call, len(raw_texts))
            batch_ids = ids[start:end]
            encoded = self._tokenizer(
                raw_texts[start:end],
                truncation=True,
                max_length=self._max_length,
                padding=False,
                return_attention_mask=True,
            )
            for i, text_id in enumerate(batch_ids):
                yield text_id, {
                    "input_ids": encoded["input_ids"][i],
                    "attention_mask": encoded["attention_mask"][i],
                }
            del encoded


def pad_batch(token_dicts: tuple[dict, ...], pad_id: int) -> dict[str, torch.Tensor]:
    """Pad a batch of {input_ids, attention_mask} to the longest sequence. Shared with the
    datamodule for query-token padding."""
    max_len = max(len(d["input_ids"]) for d in token_dicts)
    input_ids = []
    attention_mask = []
    for d in token_dicts:
        pad_len = max_len - len(d["input_ids"])
        input_ids.append(d["input_ids"] + [pad_id] * pad_len)
        attention_mask.append(d["attention_mask"] + [0] * pad_len)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
    }


def _pad_chunked_batch(
    chunked_tokens: tuple[list[dict], ...],
    pad_id: int,
) -> dict[str, torch.Tensor]:
    """Flatten and pad a batch of chunked traces.

    Returns {input_ids, attention_mask, chunks_per_doc, chunk_lengths}.
    chunks_per_doc: [batch_size] - number of chunks per document.
    chunk_lengths: [total_chunks] - real token count per chunk.
    """
    all_chunks = []
    chunks_per_doc = []
    for doc_chunks in chunked_tokens:
        chunks_per_doc.append(len(doc_chunks))
        all_chunks.extend(doc_chunks)
    chunk_lengths = [sum(c["attention_mask"]) for c in all_chunks]
    padded = pad_batch(tuple(all_chunks), pad_id)
    padded["chunks_per_doc"] = chunks_per_doc
    padded["chunk_lengths"] = torch.tensor(chunk_lengths, dtype=torch.long)
    return padded
