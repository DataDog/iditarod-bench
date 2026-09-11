from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Iterator

import datasets as hf_datasets
import numpy as np
import torch
from datasets.arrow_writer import ArrowWriter

from baselines.trace_encoder.data.dataset import (
    TraceBatch,
    TraceDataset,
    TraceSample,
)
from baselines.trace_encoder.data.vector.handcrafted import HandcraftedFeaturiser
from baselines.trace_encoder.data.vector.noise import NoiseFeaturiser
from baselines.trace_encoder.data.vector.vocab import ABSENT, FitPartial, SCPVVocabulary, STVVocabulary
from baselines.trace_encoder.data.vector.zero import ZeroFeaturiser

_VOCAB_CLS = {"stv": STVVocabulary, "scpv": SCPVVocabulary,
              "handcrafted": HandcraftedFeaturiser, "noise": NoiseFeaturiser,
              "zero": ZeroFeaturiser}

# Rows buffered per Arrow write in persist. At STV width (~199k floats/row) each buffered row is
# ~0.8 MB, so this bounds a build worker's peak RAM to ~a few hundred MB, not the whole shard.
_PERSIST_BATCH = 256


class VectorTraceDataset(TraceDataset):
    """Vector traces: span DataFrame -> per-trace embedding (STV / SCPV), cached as an Arrow dataset
    (dense ``{trace_id, inputs}`` by default, or sparse ``{trace_id, indices, values}`` when
    ``sparse_storage`` - see :meth:`_encode_row`/:meth:`decode`). The read path is the ABC default
    (``attach`` loads the Arrow + id-map; ``_get_row`` reads a row; ``decode`` densifies)."""

    encoder_type = "vector"
    state_filename = "vocab.json"
    # STV/SCPV fit is a mergeable per-path reduction and each trace builds independently, so both the
    # fit (map-reduce) and the build (sharded persist + merge_shards) parallelize.
    parallel_fit_ok = True
    parallel_build_ok = True

    def __init__(
        self, vocab=None, *, vocab_cls=STVVocabulary, normalize: str = "zscore",
        sparse_storage: bool = False, vocab_kwargs: dict | None = None,
    ) -> None:
        super().__init__()
        self._vocab = vocab
        self._vocab_cls = vocab_cls
        self._normalize = normalize
        self._matrix = None  # lazily materialised dense table, see _dense_matrix
        self._matrix_checked = False
        # Per-model constructor kwargs for the vocab (fitted vocabs take normalize; the fit-free
        # handcrafted featuriser takes feature_set). Defaults to the STV/SCPV normalize kwarg.
        self._vocab_kwargs = vocab_kwargs if vocab_kwargs is not None else {"normalize": normalize}
        # Write side only: persist sparse (present indices+values) vs dense. Read (decode) auto-detects
        # the stored format from the row's columns, so this flag never has to match the cache on read.
        self._sparse_storage = sparse_storage

    @classmethod
    def from_config(cls, cfg: Any) -> "VectorTraceDataset":
        model_name = getattr(cfg, "model_name", "stv") or "stv"
        if model_name not in _VOCAB_CLS:
            raise ValueError(
                f"Unknown vector model_name {model_name!r}; expected one of {sorted(_VOCAB_CLS)}."
            )
        if model_name == "handcrafted":
            vocab_kwargs = {"feature_set": getattr(cfg, "feature_set", "soedge18")}
        elif model_name == "noise":
            vocab_kwargs = {"dim": getattr(cfg, "noise_dim", 25)}
        elif model_name == "zero":
            vocab_kwargs = {"dim": getattr(cfg, "zero_dim", 25)}
        else:
            vocab_kwargs = {"normalize": cfg.stv_normalize}
        return cls(
            vocab_cls=_VOCAB_CLS[model_name], normalize=getattr(cfg, "stv_normalize", "zscore"),
            sparse_storage=getattr(cfg, "sparse_storage", False), vocab_kwargs=vocab_kwargs,
        )

    @classmethod
    def load(cls, path: Path) -> "VectorTraceDataset":
        """A fitted dataset from a saved vocab - model side (configure_model)."""
        vocab_cls = _vocab_cls_for(path)
        return cls(vocab=vocab_cls.load(path), vocab_cls=vocab_cls)

    # -- build-time ----------------------------------------------------------
    def fit(self, spans, train_ids: set[str]) -> None:
        self._vocab = self._vocab_cls(**self._vocab_kwargs).fit(spans, train_ids)

    def fit_streaming(self, span_frames) -> None:
        # Streaming fit (per-instance frames, already train-only) so the trace cache build never
        # pools the whole train split - matches graph's streaming path (unblocks vector under DDP).
        self._vocab = self._vocab_cls(**self._vocab_kwargs).fit_streaming(span_frames)

    def fit_partial(self, span_frames) -> FitPartial:
        # Map step of the parallel fit (one per shard): a throwaway vocab of the right class (for
        # _extract_features) accumulates this shard's per-path stats; no state set (fit_merge builds it).
        return self._vocab_cls(**self._vocab_kwargs).fit_partial(span_frames)

    def fit_merge(self, partials: list[FitPartial]) -> None:
        # Reduce step of the parallel fit (once): merge the workers' partials (deterministic order)
        # into the fitted vocab.
        self._vocab = self._vocab_cls.fit_merge(partials, **self._vocab_kwargs)

    def build(self, spans, progress: bool = True) -> Iterator[tuple[str, "np.ndarray"]]:
        yield from self._vocab.transform(spans).items()

    # Dense: one float32 vector per trace (default; byte-identical to what TR reads today).
    _DENSE_FEATURES = hf_datasets.Features({
        "trace_id": hf_datasets.Value("string"),
        # float32 (not the float64 a bare `arr.tolist()` would infer) halves the store; the model
        # reads float32 anyway (collate casts).
        "inputs": hf_datasets.Sequence(hf_datasets.Value("float32")),
    })
    # Sparse: only the present (index, value) pairs per trace - for very wide vocabs (dim~199k)
    # whose dense store overflows disk. decode densifies back to the identical dense vector on read.
    _SPARSE_FEATURES = hf_datasets.Features({
        "trace_id": hf_datasets.Value("string"),
        "indices": hf_datasets.Sequence(hf_datasets.Value("int32")),
        "values": hf_datasets.Sequence(hf_datasets.Value("float32")),
    })

    def _features(self) -> "hf_datasets.Features":
        return self._SPARSE_FEATURES if self._sparse_storage else self._DENSE_FEATURES

    def persist(self, samples: Iterator[tuple[str, "np.ndarray"]], cache_dir: Path) -> None:
        # STREAM the vectors straight into the target Arrow file in small batches. list(samples) +
        # from_dict would hold the whole (shard's) 199k-wide vectors in RAM (~80GB/shard) and OOM the
        # node when W build workers run concurrently; ArrowWriter buffers only _PERSIST_BATCH rows and
        # writes directly to the final dir (no from_dict copy, no save_to_disk 2x-disk copy).
        out = cache_dir / "traces"
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        fname = "data-00000-of-00001.arrow"
        writer = ArrowWriter(features=self._features(), path=str(out / fname), writer_batch_size=_PERSIST_BATCH)
        batch: list[dict] = []

        def _flush():
            if batch:
                writer.write_batch({k: [r[k] for r in batch] for k in batch[0]})
                batch.clear()

        for tid, arr in samples:
            batch.append(self._encode_row(tid, arr))
            if len(batch) >= _PERSIST_BATCH:
                _flush()
        _flush()
        writer.finalize()
        writer.close()
        self._write_arrow_dir_metadata(out, [fname], self._features())

    def _encode_row(self, tid: str, arr: "np.ndarray") -> dict:
        """One persisted row: dense ``{trace_id, inputs}`` or, when ``sparse_storage``, only the
        non-sentinel entries ``{trace_id, indices, values}`` (``arr != ABSENT``); decode restores the
        dropped ABSENT fills, so the densified vector is identical either way."""
        arr = np.asarray(arr, dtype=np.float32)
        if not self._sparse_storage:
            return {"trace_id": tid, "inputs": arr}
        idx = np.nonzero(arr != ABSENT)[0].astype(np.int32)
        return {"trace_id": tid, "indices": idx, "values": arr[idx]}

    # merge_shards + the Arrow-dir metadata writer are inherited from TraceDataset (shared with
    # language; both persist via datasets.save_to_disk). Graph overrides with its SQLite merge.

    def write_manifest(self, cache_dir: Path) -> None:
        (cache_dir / "vector_manifest.json").write_text(json.dumps({
            "encoder_type": self.encoder_type,
            "cache_fingerprint": self.cache_fingerprint(),
            "input_dim": self._vocab.dim if self._vocab is not None else None,
        }))

    def save_state(self, cache_dir: Path) -> None:
        self._vocab.save(cache_dir / self.state_filename)

    def cache_fingerprint(self) -> str:
        # Append the sparse marker ONLY when on, so the dense default's fingerprint (and TR's cache
        # path) stays byte-identical to before this flag existed.
        sparse = ":sparse" if self._sparse_storage else ""
        if self._vocab_cls is HandcraftedFeaturiser:
            # Source feature_set from the vocab instance when fitted/loaded (load() does not thread
            # vocab_kwargs), and from the ctor kwargs at build time before the vocab exists.
            fs = self._vocab.feature_set if self._vocab is not None else self._vocab_kwargs["feature_set"]
            return f":vocab=handcrafted:feature_set={fs}{sparse}"
        if self._vocab_cls is NoiseFeaturiser:
            d = self._vocab.dim if self._vocab is not None else self._vocab_kwargs["dim"]
            return f":vocab=noise:dim={d}{sparse}"
        if self._vocab_cls is ZeroFeaturiser:
            d = self._vocab.dim if self._vocab is not None else self._vocab_kwargs["dim"]
            return f":vocab=zero:dim={d}{sparse}"
        vocab = "scpv" if self._vocab_cls is SCPVVocabulary else "stv"
        return f":vocab={vocab}:normalize={self._normalize}{sparse}"

    @property
    def cache_label(self) -> str:
        return f"vector_{self._vocab_name()}"

    def _vocab_name(self) -> str:
        if self._vocab_cls is HandcraftedFeaturiser:
            return "handcrafted"
        if self._vocab_cls is NoiseFeaturiser:
            return "noise"
        if self._vocab_cls is ZeroFeaturiser:
            return "zero"
        return "scpv" if self._vocab_cls is SCPVVocabulary else "stv"

    # -- read-time (ABC default attach + get_by_id; Arrow row -> "inputs") --
    def load_state(self, path: Path) -> None:
        self._vocab_cls = _vocab_cls_for(path)
        self._vocab = self._vocab_cls.load(path)

    @property
    def state_is_split_dependent(self) -> bool:
        """True for a fitted vocabulary (STV/SCPV index and z-score stats come from TRAIN traces).

        The handcrafted featuriser fits nothing, so its stored values are independent of the split.
        """
        return self._vocab_cls is not HandcraftedFeaturiser

    def model_input_spec(self) -> dict[str, Any]:
        return {"input_dim": self._vocab.dim}

    def decode(self, raw_row: Any) -> "np.ndarray":
        # Format-detect from the row's columns (not the write flag), so a sparse cache reads back the
        # IDENTICAL dense vector regardless of this instance's sparse_storage setting. Dense rows
        # (default / TR) pass straight through, unchanged.
        if "inputs" in raw_row:
            return raw_row["inputs"]
        vec = np.full(self._vocab.dim, ABSENT, dtype=np.float32)
        vec[np.asarray(raw_row["indices"], dtype=np.int64)] = np.asarray(raw_row["values"], dtype=np.float32)
        return vec

    def _get_row(self, idx: int) -> Any:
        return self._trace_ds[idx]

    def _dense_matrix(self):
        """The whole dense table as one array, or None when sparse or over the RAM budget."""
        if self._matrix is not None:
            return self._matrix
        if self._matrix_checked or self._trace_ds is None:
            return None
        self._matrix_checked = True
        cols = self._trace_ds.column_names
        if "inputs" not in cols:
            return None
        if len(self._trace_ds) * self._vocab.dim * 4 > self._MATERIALISE_MAX_BYTES:
            return None
        self._matrix = np.asarray(self._trace_ds.with_format("numpy")["inputs"], dtype=np.float32)
        return self._matrix

    # Materialise the whole dense table in RAM below this, and serve gathers as numpy fancy-indexing.
    # A handcrafted 9-dim cache over 2M traces is ~70MB, while a 199k-dim STV one would be terabytes,
    # so the budget decides rather than the encoder name.
    _MATERIALISE_MAX_BYTES = 2 * 1024 ** 3

    def get_many(self, trace_ids: list[str], augment: bool = False) -> list["np.ndarray"]:
        """One bulk gather for the whole chunk. Per-row indexing costs a Python round trip each,
        which dominates an epoch once a cell holds hundreds of thousands of traces."""
        if not trace_ids:
            return []
        matrix = self._dense_matrix()
        if matrix is not None:
            samples = list(matrix[self._rows_to_indices(trace_ids)])
            return [self._apply_augment(s) for s in samples] if augment else samples
        rows = self._trace_ds[self._rows_to_indices(trace_ids)]
        if "inputs" in rows:
            samples = list(np.asarray(rows["inputs"], dtype=np.float32))
        else:
            # Sparse cache: densify from the already-gathered columns rather than N Arrow reads.
            out = np.full((len(trace_ids), self._vocab.dim), ABSENT, dtype=np.float32)
            for i, (indices, values) in enumerate(zip(rows["indices"], rows["values"])):
                out[i, np.asarray(indices, dtype=np.int64)] = np.asarray(values, dtype=np.float32)
            samples = list(out)
        return [self._apply_augment(s) for s in samples] if augment else samples

    def empty(self) -> "np.ndarray":
        # Zero vector matching the built embedding (np.ndarray, like build()) for padding.
        return np.zeros(self._vocab.dim, dtype=np.float32)

    def collate(
        self, samples: list[TraceSample | None], dense_keep: frozenset[str] | None = None
    ) -> TraceBatch:
        # dense_keep is graph-only (no dense struct here); accepted for the uniform collate contract.
        resolved = [s if s is not None else self.empty() for s in samples]
        return torch.tensor(np.array(resolved), dtype=torch.float32)


def _vocab_cls_for(path: Path) -> type:
    """STV / SCPV / handcrafted / noise / zero from the saved vocab's ``type`` field.

    This dispatcher, not the configured model_name, decides what reads a store back. A featuriser
    registered in _VOCAB_CLS but missing here loads as STV and dies on STV's own state keys.
    """
    data = json.loads(Path(path).read_text())
    vtype = data.get("type")
    if vtype == "handcrafted":
        return HandcraftedFeaturiser
    if vtype == "noise":
        return NoiseFeaturiser
    if vtype == "zero":
        return ZeroFeaturiser
    return SCPVVocabulary if vtype == "scpv" else STVVocabulary
