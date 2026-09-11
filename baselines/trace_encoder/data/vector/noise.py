from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


class NoiseFeaturiser:
    """A vector featuriser emitting `dim` random features per trace, seeded by the trace id.

    The null control for a trace encoder. Placed here rather than as a block substitution in the
    model so it travels the SAME path as any real encoder, per-trace features then the set pool then
    the cross-cell, and lands as exceedance fractions rather than as a raw gaussian block.
    """

    type = "noise"

    def __init__(self, *, dim: int = 25) -> None:
        self._dim = int(dim)

    @property
    def dim(self) -> int:
        return self._dim

    def transform(self, spans: pd.DataFrame) -> dict[str, np.ndarray]:
        """One float32 vector per trace, deterministic in the trace id.

        Deterministic and not drawn per call, so a trace carries the same vector at every epoch and
        at evaluation.
        """
        out: dict[str, np.ndarray] = {}
        for tid in pd.unique(spans["trace_id"]):
            seed = int.from_bytes(hashlib.blake2b(str(tid).encode(), digest_size=8).digest(), "big")
            rng = np.random.default_rng(seed)
            out[tid] = rng.standard_normal(self._dim, dtype=np.float32)
        return out

    # -- fit protocol (no-ops: nothing is fitted) ---------------------------
    def fit(self, spans: pd.DataFrame, train_ids: set[str]) -> "NoiseFeaturiser":
        return self

    def fit_streaming(self, span_frames: Iterable[pd.DataFrame]) -> "NoiseFeaturiser":
        return self

    @staticmethod
    def fit_partial(span_frames: Iterable[pd.DataFrame]) -> None:
        return None

    @classmethod
    def fit_merge(cls, partials: list, *, dim: int = 25) -> "NoiseFeaturiser":
        return cls(dim=dim)

    # -- persistence --------------------------------------------------------
    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"type": self.type, "dim": self._dim}))

    @classmethod
    def load(cls, path: Path) -> "NoiseFeaturiser":
        return cls(dim=json.loads(Path(path).read_text())["dim"])
