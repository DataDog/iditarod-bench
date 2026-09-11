from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


class ZeroFeaturiser:
    """All-zero analogue of ``NoiseFeaturiser``, injected at the per-trace stage."""

    type = "zero"

    def __init__(self, *, dim: int = 25) -> None:
        self._dim = int(dim)

    @property
    def dim(self) -> int:
        return self._dim

    def transform(self, spans: pd.DataFrame) -> dict[str, np.ndarray]:
        """One float32 zero vector per distinct trace id."""
        return {
            tid: np.zeros(self._dim, dtype=np.float32)
            for tid in pd.unique(spans["trace_id"])
        }

    def fit(self, spans: pd.DataFrame, train_ids: set[str]) -> "ZeroFeaturiser":
        return self

    def fit_streaming(self, span_frames: Iterable[pd.DataFrame]) -> "ZeroFeaturiser":
        return self

    @staticmethod
    def fit_partial(span_frames: Iterable[pd.DataFrame]) -> None:
        return None

    @classmethod
    def fit_merge(cls, partials: list, *, dim: int = 25) -> "ZeroFeaturiser":
        return cls(dim=dim)

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"type": self.type, "dim": self._dim}))

    @classmethod
    def load(cls, path: Path) -> "ZeroFeaturiser":
        return cls(dim=json.loads(Path(path).read_text())["dim"])
