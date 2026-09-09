"""Vector trace featurizers: STV and SCPV vocabularies (fit on train traces, transform any trace).

STV (Service Trace Vector): each dimension = a unique call path (root -> span) by service-name
sequence; values are duration-based. Ref: Liu et al., "Unsupervised Detection of Microservice Trace
Anomalies through Service-Level Deep Bayesian Networks", ISSRE 2020.

SCPV (Service Critical Path Vector): like STV but only **critical-path** spans, valued by **exclusive
time** (self-time on the CP) rather than total duration.
Zhang et al., "CRISP: Critical Path Analysis of Large-Scale Microservice Architectures", USENIX ATC 2022.

Both produce ``{trace_id: vector}`` and are consumed by ``data/vector/dataset.py``'s ``VectorTraceDataset``.
"""

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Literal, TypedDict

import numpy as np
import pandas as pd
from tqdm import tqdm

logger = logging.getLogger(__name__)

ABSENT: float = -1.0


class FitPartial(TypedDict):
    """Picklable, mergeable accumulator produced by :meth:`STVVocabulary.fit_partial` (one per fit
    shard) and reduced by :meth:`STVVocabulary.fit_merge`."""
    stats: dict[str, list[float]]  # path -> [n_present, sum, sumsq] over PRESENT values
    n_traces: int

# How much spans may overlap (as a fraction of parent duration) before
# being considered parallel rather than sequential.  From CRISP paper.
_OVERLAP_TOLERANCE = 0.01


class STVVocabulary:
    """Builds and applies an STV encoding from trace span DataFrames."""

    def __init__(self, normalize: Literal["zscore", "log1p"] = "zscore") -> None:
        self._paths: list[str] = []
        self._path_to_idx: dict[str, int] = {}
        self._normalize = normalize
        # Per-dimension stats for z-score (computed during fit, ignored for log1p)
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None

    @property
    def dim(self) -> int:
        """Total vector dimensionality: one per known path + one unknown column."""
        return len(self._paths) + 1

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(self, traces_df: pd.DataFrame, train_trace_ids: set[str]) -> "STVVocabulary":
        """Build vocabulary (and z-score stats if needed) from train traces only."""
        train_spans = traces_df[traces_df["trace_id"].isin(train_trace_ids)]
        n_traces = train_spans["trace_id"].nunique()
        logger.info("%s fit: extracting paths from %d train traces…", type(self).__name__, n_traces)
        all_paths: set[str] = set()
        for _tid, group in tqdm(train_spans.groupby("trace_id"), total=n_traces, desc=f"{type(self).__name__} fit"):
            paths_values = self._extract_features(group)
            all_paths.update(paths_values.keys())

        self._paths = sorted(all_paths)
        self._path_to_idx = {p: i for i, p in enumerate(self._paths)}
        logger.info("%s: %d unique paths from %d train traces (dim=%d)",
                     type(self).__name__, len(self._paths), n_traces, self.dim)

        if self._normalize == "zscore":
            # Second pass: build raw vectors to compute mean/std
            raw_vectors: list[np.ndarray] = []
            unknown_idx = len(self._paths)
            for _tid, group in tqdm(
                train_spans.groupby("trace_id"), total=n_traces,
                desc=f"{type(self).__name__} fit (stats)",
            ):
                vec = np.full(self.dim, ABSENT, dtype=np.float64)
                for path, value in self._extract_features(group).items():
                    idx = self._path_to_idx.get(path, unknown_idx)
                    if vec[idx] == ABSENT:
                        vec[idx] = value
                    else:
                        vec[idx] += value  # accumulate OOV
                raw_vectors.append(vec)

            stacked = np.stack(raw_vectors)  # (N, dim)
            # Compute mean/std only over present values per dimension
            present = stacked != ABSENT
            self._mean = np.zeros(self.dim, dtype=np.float64)
            self._std = np.ones(self.dim, dtype=np.float64)
            for d in range(self.dim):
                vals = stacked[present[:, d], d]
                if len(vals) > 1:
                    self._mean[d] = vals.mean()
                    self._std[d] = vals.std()
                    if self._std[d] < 1e-8:
                        self._std[d] = 1.0
                elif len(vals) == 1:
                    self._mean[d] = vals[0]
            self._mean = self._mean.astype(np.float32)
            self._std = self._std.astype(np.float32)

        return self

    def fit_streaming(self, span_frames: Iterable[pd.DataFrame]) -> "STVVocabulary":
        """Streaming counterpart of :meth:`fit`: accumulate per-path ``(n, sum, sumsq)`` over PRESENT
        values across an iterator of per-instance TRAIN span frames. Peak RAM holds one instance at a
        time (never the whole train split) and only ``O(vocab)`` stats (never the per-trace vectors).
        Equivalent to ``fit`` up to float error: per-dim mean/std over present values == per-path
        stats, since in a single fit every train path is in-vocab (no OOV collisions into one dim).

        Single-shard case of the map-reduce fit: literally ``_finalize(fit_partial(frames))`` so the
        sequential and parallel (``fit_merge``) paths share one accumulator + one finalize."""
        partial = self.fit_partial(span_frames)
        return self._finalize(partial["stats"], partial["n_traces"])

    def fit_partial(self, span_frames: Iterable[pd.DataFrame]) -> FitPartial:
        """Map step of the parallel fit (one call per shard): accumulate per-path ``[n, sum, sumsq]``
        over PRESENT values across a SHARD of TRAIN frames, returning a picklable partial. Sets no
        state (a fresh throwaway vocab computes it per worker); :meth:`fit_merge` reduces the N
        partials into the fitted vocab."""
        stats: dict[str, list[float]] = {}  # path -> [n_present, sum, sumsq]
        n_traces = 0
        for frame in span_frames:
            for _tid, group in frame.groupby("trace_id"):
                n_traces += 1
                self._update_feature_stats(stats, group)
        return {"stats": stats, "n_traces": n_traces}

    def _update_feature_stats(self, stats: dict[str, list[float]], group: pd.DataFrame) -> None:
        """Accumulate one trace in feature extraction order (also used by SCPV)."""
        for path, value in self._extract_features(group).items():
            v = float(value)
            s = stats.get(path)
            if s is None:
                stats[path] = [1.0, v, v * v]
            else:
                s[0] += 1.0
                s[1] += v
                s[2] += v * v

    @classmethod
    def fit_merge(
        cls, partials: list[FitPartial], normalize: Literal["zscore", "log1p"] = "zscore",
    ) -> "STVVocabulary":
        """Reduce step of the parallel fit (one call, over all shards): merge the worker
        :meth:`fit_partial` partials (in the given deterministic order) into one fitted vocab. Summing
        per-path ``[n, sum, sumsq]`` and ``n_traces`` is associative, so ``_paths`` is
        partition-invariant (bit-exact) and mean/std equal the sequential fit up to float-summation
        order."""
        stats: dict[str, list[float]] = {}
        n_traces = 0
        for part in partials:
            n_traces += part["n_traces"]
            for path, (n, sm, sq) in part["stats"].items():
                s = stats.get(path)
                if s is None:
                    stats[path] = [n, sm, sq]
                else:
                    s[0] += n
                    s[1] += sm
                    s[2] += sq
        return cls(normalize=normalize)._finalize(stats, n_traces)

    def _finalize(self, stats: dict[str, list[float]], n_traces: int) -> "STVVocabulary":
        """Shared finalize for the streaming fit (sequential and parallel): sorted vocab +, for
        zscore, per-path mean/std from the accumulated ``[n, sum, sumsq]``. Sets state, returns self."""
        self._paths = sorted(stats)
        self._path_to_idx = {p: i for i, p in enumerate(self._paths)}
        logger.info("%s fit (streaming): %d unique paths from %d train traces (dim=%d)",
                     type(self).__name__, len(self._paths), n_traces, self.dim)

        if self._normalize == "zscore":
            self._mean = np.zeros(self.dim, dtype=np.float64)
            self._std = np.ones(self.dim, dtype=np.float64)
            for p, i in self._path_to_idx.items():
                n, sm, sq = stats[p]
                if n > 1:
                    mean = sm / n
                    self._mean[i] = mean
                    std = max(sq / n - mean * mean, 0.0) ** 0.5
                    self._std[i] = std if std >= 1e-8 else 1.0
                elif n == 1:
                    self._mean[i] = sm
            self._mean = self._mean.astype(np.float32)
            self._std = self._std.astype(np.float32)
        return self

    def transform(self, traces_df: pd.DataFrame) -> dict[str, np.ndarray]:
        """Convert all traces to vectors.

        Absent paths = -1. Unknown (OOV) paths accumulate into the last dim.
        """
        if not self._paths:
            raise RuntimeError(f"{type(self).__name__} not fitted — call fit() first")

        unknown_idx = len(self._paths)  # last dimension
        n_traces = traces_df["trace_id"].nunique()
        logger.info("%s transform: encoding %d traces (dim=%d)…",
                     type(self).__name__, n_traces, self.dim)
        result: dict[str, np.ndarray] = {}

        for trace_id, group in tqdm(
            traces_df.groupby("trace_id"), total=n_traces,
            desc=f"{type(self).__name__} transform",
        ):
            vec = np.full(self.dim, ABSENT, dtype=np.float32)
            paths_values = self._extract_features(group)
            for path, value in paths_values.items():
                idx = self._path_to_idx.get(path, unknown_idx)
                if vec[idx] == ABSENT:
                    vec[idx] = value
                else:
                    vec[idx] += value  # accumulate OOV
            result[str(trace_id)] = self._apply_norm(vec)

        return result

    def save(self, path: Path) -> None:
        data: dict = {"type": "stv", "paths": self._paths, "normalize": self._normalize}
        if self._mean is not None:
            data["mean"] = self._mean.tolist()
            data["std"] = self._std.tolist()
        path.write_text(json.dumps(data))

    @classmethod
    def load(cls, path: Path) -> "STVVocabulary":
        data = json.loads(path.read_text())
        vocab = cls(normalize=data.get("normalize", "zscore"))
        vocab._paths = data["paths"]
        vocab._path_to_idx = {p: i for i, p in enumerate(vocab._paths)}
        if "mean" in data:
            vocab._mean = np.array(data["mean"], dtype=np.float32)
            vocab._std = np.array(data["std"], dtype=np.float32)
        return vocab

    # ------------------------------------------------------------------
    # Internal (override _extract_features in subclasses)
    # ------------------------------------------------------------------

    def _extract_features(self, group: pd.DataFrame) -> dict[str, float]:
        """Extract per-path values from a single trace's spans.

        Returns ``{call_path: value}``. Override in subclasses to change
        what paths and values are extracted (e.g. critical-path exclusive time).
        """
        return _extract_paths(group)

    def _apply_norm(self, vec: np.ndarray) -> np.ndarray:
        present = vec != ABSENT
        if self._normalize == "zscore" and self._mean is not None:
            vec[present] = (vec[present] - self._mean[present]) / self._std[present]
        else:  # log1p
            np.log1p(vec, out=vec, where=present)
        return vec


class SCPVVocabulary(STVVocabulary):
    """STV subclass that extracts only critical-path features."""

    def _extract_features(self, group: pd.DataFrame) -> dict[str, float]:
        return _extract_cp_features(group)

    def save(self, path: Path) -> None:
        data: dict = {"type": "scpv", "paths": self._paths, "normalize": self._normalize}
        if self._mean is not None:
            data["mean"] = self._mean.tolist()
            data["std"] = self._std.tolist()
        path.write_text(json.dumps(data))


# ------------------------------------------------------------------
# STV path extraction
# ------------------------------------------------------------------


def _extract_paths(group: pd.DataFrame) -> dict[str, float]:
    """Extract call paths and mean durations from a single trace's spans.

    Returns {path_string: mean_duration_ns} for each unique path.
    Siblings with the same service under the same parent are aggregated by mean.
    """
    span_rows = {row["span_id"]: row for _, row in group.iterrows()}
    children: dict[str, list[str]] = defaultdict(list)
    roots: list[str] = []

    for sid, row in span_rows.items():
        pid = row["parent_id"]
        # Root = parent_id is missing OR doesn't reference a span in this trace
        if pd.isna(pid) or pid == "" or pid is None or str(pid)=="0":
            roots.append(sid)
        else:
            children[str(pid)].append(sid)

    # Sort children by start_time for deterministic ordering
    for pid in children:
        children[pid].sort(key=lambda sid: span_rows[sid]["start_time"])

    # DFS to build paths and collect durations per path
    path_durations: dict[str, list[float]] = defaultdict(list)

    def _walk(span_id: str, parent_path: str) -> None:
        row = span_rows[span_id]
        service = str(row["service"])
        path = f"{parent_path}/{service}" if parent_path else service
        path_durations[path].append(float(row["duration"]))
        for child_id in children.get(span_id, []):
            _walk(child_id, path)

    for root_id in roots:
        _walk(root_id, "")

    # Mean-aggregate duplicate paths
    return {path: np.mean(durs) for path, durs in path_durations.items()}


# ------------------------------------------------------------------
# SCPV critical-path feature extraction
# ------------------------------------------------------------------


def _extract_cp_features(group: pd.DataFrame) -> dict[str, float]:
    """Extract critical-path call paths with exclusive times from one trace.

    Returns ``{call_path: exclusive_time_ns}``.
    """
    spans, children, roots, parent_of = _build_tree(group)
    if not roots:
        return {}

    _sanitize_children(spans, children, roots)

    # Collect CP spans from all roots
    cp_ids: list[str] = []
    for rid in roots:
        cp_ids.extend(_critical_path(rid, spans, children))

    if not cp_ids:
        return {}

    # Exclusive time: span duration minus CP-children durations
    cp_set = set(cp_ids)
    exclusive: dict[str, float] = {}
    for sid in cp_ids:
        child_cp_dur = sum(
            spans[cid]["duration"] for cid in children.get(sid, []) if cid in cp_set
        )
        exclusive[sid] = max(0.0, spans[sid]["duration"] - child_cp_dur)

    # Build call paths (service1/service2/...) and aggregate
    path_values: dict[str, list[float]] = defaultdict(list)
    for sid in cp_ids:
        parts: list[str] = []
        cur: str | None = sid
        while cur is not None:
            parts.append(spans[cur]["service"])
            cur = parent_of.get(cur)
        parts.reverse()
        path_values["/".join(parts)].append(exclusive[sid])

    return {p: float(np.mean(v)) for p, v in path_values.items()}


# ------------------------------------------------------------------
# Tree construction
# ------------------------------------------------------------------


def _build_tree(
    group: pd.DataFrame,
) -> tuple[dict, dict[str, list[str]], list[str], dict[str, str | None]]:
    """Parse a single trace's spans into dicts for CP computation.

    Returns ``(spans, children, roots, parent_of)`` where:
    - spans: ``{sid: {start, duration, end, service}}``
    - children: ``{sid: [child_sid, ...]}`` sorted by start time
    - roots: list of root span ids
    - parent_of: ``{sid: parent_sid | None}``
    """
    spans: dict[str, dict] = {}
    children: dict[str, list[str]] = defaultdict(list)
    roots: list[str] = []
    parent_of: dict[str, str | None] = {}

    for _, row in group.iterrows():
        sid = row["span_id"]
        pid = row["parent_id"]
        start = int(row["start_time"])
        dur = int(row["duration"])

        spans[sid] = {
            "start": start,
            "duration": dur,
            "end": start + dur,
            "service": str(row["service"]),
        }

        is_root = pd.isna(pid) or pid is None or pid == "" or str(pid) == "0"
        if is_root:
            roots.append(sid)
            parent_of[sid] = None
        else:
            children[str(pid)].append(sid)
            parent_of[sid] = str(pid)

    for pid in children:
        children[pid].sort(key=lambda s: spans[s]["start"])

    return spans, children, roots, parent_of


# ------------------------------------------------------------------
# Overflow sanitization (4 cases from CRISP)
# ------------------------------------------------------------------


def _sanitize_children(
    spans: dict, children: dict[str, list[str]], roots: list[str],
) -> None:
    """Clamp child spans to parent bounds, drop those entirely outside."""
    for rid in roots:
        _sanitize_subtree(rid, spans, children)


def _sanitize_subtree(sid: str, spans: dict, children: dict[str, list[str]]) -> None:
    p_start = spans[sid]["start"]
    p_end = spans[sid]["end"]
    drop: list[str] = []

    for cid in children.get(sid, []):
        c = spans[cid]
        c_start, c_end = c["start"], c["end"]

        if c_start >= p_start and c_end <= p_end:
            # Case 1: child within parent — OK
            pass
        elif c_start < p_start and c_end > p_start and c_end <= p_end:
            # Case 2: child starts before parent — truncate start
            shrunk = p_start - c_start
            c["start"] = p_start
            c["duration"] -= shrunk
        elif c_start >= p_start and c_start < p_end and c_end > p_end:
            # Case 3: child ends after parent — truncate end
            shrunk = c_end - p_end
            c["duration"] -= shrunk
            c["end"] = p_end
        else:
            # Case 4: child entirely outside parent — drop
            drop.append(cid)
            continue

        _sanitize_subtree(cid, spans, children)

    for cid in drop:
        children[sid].remove(cid)


# ------------------------------------------------------------------
# Critical path algorithm (Listing 1 from CRISP paper)
# ------------------------------------------------------------------


def _critical_path(root_id: str, spans: dict, children: dict[str, list[str]]) -> list[str]:
    """Return ordered list of span IDs on the critical path."""
    cp = [root_id]
    kids = children.get(root_id, [])
    if not kids:
        return cp

    # Sort by end time descending
    kids_by_end = sorted(kids, key=lambda s: spans[s]["end"], reverse=True)

    # Last-finishing child is always on the CP
    lfc = kids_by_end[0]
    cp.extend(_critical_path(lfc, spans, children))

    for cid in kids_by_end[1:]:
        if _happens_before(cid, lfc, root_id, spans, kids_by_end):
            cp.extend(_critical_path(cid, spans, children))
            lfc = cid

    return cp


def _happens_before(
    before: str, later: str, parent: str,
    spans: dict, siblings: list[str],
) -> bool:
    """Check if span *before* finishes before span *later* starts.

    Allows a 1% overlap of parent duration to accommodate clock skew.
    """
    b, l = spans[before], spans[later]

    if b["end"] < l["start"]:
        return True

    p_dur = spans[parent]["duration"]
    if p_dur <= 0:
        return False

    # Allow small overlap if: before ends before later ends, before starts
    # before later starts, and overlap < 1% of parent duration.
    overlap = b["end"] - l["start"]
    if (b["end"] < l["end"]
            and b["start"] < l["start"]
            and overlap / p_dur < _OVERLAP_TOLERANCE):
        # Check exactly 2 sync events in the overlap window
        n_events = _count_events_in_window(siblings, l["start"], b["end"], spans)
        if n_events == 2:
            return True

    return False


def _count_events_in_window(
    siblings: list[str], win_start: int, win_end: int, spans: dict,
) -> int:
    """Count span start/end events within [win_start, win_end]."""
    n = 0
    for sid in siblings:
        s = spans[sid]
        if win_start <= s["start"] <= win_end:
            n += 1
        if win_start <= s["end"] <= win_end:
            n += 1
    return n
