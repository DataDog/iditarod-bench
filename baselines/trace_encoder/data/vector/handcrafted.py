from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from baselines.trace_encoder.data.vector.features.second_order import second_order_features
from baselines.trace_encoder.data.vector.features.topo_composition import topo_composition_features
from baselines.trace_encoder.data.vector.features.typed import TYPE_VOCAB

DEPTH_SHARES = ("depthshare_d0", "depthshare_d1", "depthshare_d2", "depthshare_d3", "depthshare_d4p")

# Every `type` value present in the v0.7.0 FD-1m TRAIN split, descending by span frequency,
# measured over all 931 train instances and 266,870,901 spans.
# Shares: None .729, Type1 .154, Type6 .047, Type3 .022, Type2 .016, Type7 .011, Type4 .009,
# Type13 .006, then eleven values under .003 down to Type27 at 9 spans.
# Two things this measurement contradicts in TYPE_VOCAB, which was derived on earlier data: it is not
# frequency-ordered on v0.7.0 (Type1 outranks Type6, and it keeps Type4 while dropping the MORE frequent
# Type7), and its 6 values cover 97.78% of span mass rather than >99%.
TYPE_VOCAB_FULL: tuple[str, ...] = (
    "None", "Type1", "Type6", "Type3", "Type2", "Type7", "Type4", "Type13", "Type11", "Type8",
    "Type12", "Type9", "Type15", "Type10", "Type18", "Type17", "Type16", "Type21", "Type27",
)


@dataclass(frozen=True)
class FeatureSet:
    """Columns plus the span-type vocabulary they are computed under.

    The two travel together because the vocabulary decides which ``so_edge_from_*`` columns exist at
    all, so a column list on its own could ask for a column nobody computed. ``type_vocab=None`` keeps
    the default ``TYPE_VOCAB``, the frozen 6-value subset.
    """

    columns: tuple[str, ...]
    type_vocab: tuple[str, ...] | None = None


BASE_FEATURE_SETS: dict[str, FeatureSet] = {
    # The shipped set: 4 of the 7 span-type buckets, dropping None (unset, drifts train to test),
    # Type6 and other. Column ORDER is load-bearing for reproducing earlier runs, so leave it alone.
    "soedge18": FeatureSet(DEPTH_SHARES + (
        "so_edge_from_Type1", "so_edge_from_Type3", "so_edge_from_Type4", "so_edge_from_Type2",
    )),
    # Every bucket the default vocabulary defines, so nothing is dropped at selection time.
    "soedge24": FeatureSet(DEPTH_SHARES + tuple(
        f"so_edge_from_{v}" for v in (*TYPE_VOCAB, "other")
    )),
    # No bucketing at all: one column per train value. "other" still exists and catches test-only
    # values, which is what keeps the layout fixed across the split.
    "soedge50": FeatureSet(
        DEPTH_SHARES + tuple(f"so_edge_from_{v}" for v in (*TYPE_VOCAB_FULL, "other")),
        type_vocab=TYPE_VOCAB_FULL,
    ),
}


class HandcraftedFeaturiser:
    """Fit-free vocab for ``VectorTraceDataset``: spans -> one dense per-trace vector of handcrafted,
    vocabulary-free shape/error features (no train-fitted entity vocabulary, so it transfers across a
    service-disjoint split). ``feature_set`` selects the columns, reusing the featurisers verbatim."""

    type = "handcrafted"

    def __init__(self, *, feature_set: str = "soedge18") -> None:
        if feature_set not in BASE_FEATURE_SETS:
            raise ValueError(f"unknown feature_set {feature_set!r}; known: {sorted(BASE_FEATURE_SETS)}")
        self.feature_set = feature_set
        self._spec = BASE_FEATURE_SETS[feature_set]
        self._base = self._spec.columns

    @property
    def dim(self) -> int:
        return len(self._base)

    def transform(self, spans: pd.DataFrame) -> dict[str, np.ndarray]:
        """One float32 vector per trace. ``service``/``target_version`` only set the dropped ``is_new``
        bookkeeping, so the feature VALUES are computed service-agnostically and are bit-identical."""
        topo = topo_composition_features(spans, "", "")
        if topo.empty:
            return {}
        so = second_order_features(spans, "", "", type_vocab=self._spec.type_vocab)
        merged = topo.merge(so.drop(columns=["t_start_s", "is_new"]), on="trace_id", how="inner")
        mat = merged[list(self._base)].to_numpy(dtype=np.float32)
        return {tid: mat[i] for i, tid in enumerate(merged["trace_id"].to_numpy())}

    # -- fit protocol (no-ops: nothing is fitted) ---------------------------
    def fit(self, spans: pd.DataFrame, train_ids: set[str]) -> "HandcraftedFeaturiser":
        return self

    def fit_streaming(self, span_frames: Iterable[pd.DataFrame]) -> "HandcraftedFeaturiser":
        return self

    @staticmethod
    def fit_partial(span_frames: Iterable[pd.DataFrame]) -> None:
        return None

    @classmethod
    def fit_merge(cls, partials: list, *, feature_set: str = "soedge18") -> "HandcraftedFeaturiser":
        return cls(feature_set=feature_set)

    # -- persistence --------------------------------------------------------
    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"type": self.type, "feature_set": self.feature_set}))

    @classmethod
    def load(cls, path: Path) -> "HandcraftedFeaturiser":
        data = json.loads(Path(path).read_text())
        return cls(feature_set=data["feature_set"])
