from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import pandas as pd

from baselines.fd.data.splits import BASELINE_POST, BASELINE_PRE, CELL_INDEX, NEW_POST
from iditarod.config import (
    FD_VARIATE_NAMES,
    FD_TIME_SERIES_INTERVAL_SECONDS,
    FD_SUBTASKS,
    FD_W_PRE_SECONDS,
)

N_CHANNELS = len(FD_VARIATE_NAMES)
HITS_IDX = FD_VARIATE_NAMES.index("hits")
ERRORS_IDX = FD_VARIATE_NAMES.index("errors")
_COUNT_IDX = (HITS_IDX, ERRORS_IDX)
_LATENCY_IDX = tuple(i for i in range(N_CHANNELS) if i not in _COUNT_IDX)


@dataclass
class TimeSeriesCells:
    """Version-contrast 3-cell time-series representation for a set of instances, row-aligned. Cells are
    (version, phase): baseline_pre / baseline_post (incumbent fleet pooled) and new_post. There is
    no new_pre, since T0 is the first sight of the target version. Arrays are (N, C, n_pre|n_post)
    over 5 channels (hits, errors, p50, p95, p99), present is (N, 3), labels is (N,)."""

    instance_ids: list[str]
    baseline_pre: np.ndarray
    baseline_post: np.ndarray
    new_post: np.ndarray
    present: np.ndarray
    labels: np.ndarray
    n_pre: int
    n_post: int

    def error_rate(self, cell: str, smoothing: float = 1.0) -> np.ndarray:
        """Pooled error rate per instance for a cell: sum(errors)/sum(hits) over time, Laplace
        smoothed so tiny windows (e.g. FD-30s) do not divide by ~0. NaN where the cell is absent."""
        arr = getattr(self, cell)  # (N, C, T)
        hits = np.nansum(arr[:, HITS_IDX, :], axis=1)
        errors = np.nansum(arr[:, ERRORS_IDX, :], axis=1)
        rate = (errors + smoothing) / (hits + 2.0 * smoothing)
        col = CELL_INDEX[cell]
        rate[~self.present[:, col]] = np.nan
        return rate


CHANNEL_MODES = ("all", "hits_errors", "error_rate")


def apply_channels(cells: TimeSeriesCells, mode: str = "all") -> TimeSeriesCells:
    """Project the 5-channel cells onto a channel subset for the encoder input. ``all`` = hits,
    errors, p50, p95, p99. ``hits_errors`` = counts only. ``error_rate`` = one derived
    ``errors/hits`` channel, NaN where there is no traffic so the encoder masks it."""
    if mode == "all":
        return cells
    if mode not in CHANNEL_MODES:
        raise ValueError(f"Unknown channel mode {mode!r}; expected one of {CHANNEL_MODES}")

    def project(arr: np.ndarray) -> np.ndarray:  # (N, C, T) -> (N, C', T)
        if mode == "hits_errors":
            return arr[:, [HITS_IDX, ERRORS_IDX], :]
        hits, errors = arr[:, HITS_IDX, :], arr[:, ERRORS_IDX, :]
        rate = np.where(hits > 0, errors / np.maximum(hits, 1e-9), np.nan)
        return rate[:, None, :].astype(np.float32)

    return dataclasses.replace(
        cells,
        baseline_pre=project(cells.baseline_pre),
        baseline_post=project(cells.baseline_post),
        new_post=project(cells.new_post),
    )


# =============================================================================
# Scalar engineered features (per-instance), computed on the full 5-channel cells
# =============================================================================


def version_error_delta(cells: TimeSeriesCells, smoothing: float = 1.0) -> np.ndarray:
    """e(new_post) - e(baseline_post): target-version error rate minus the concurrent incumbent
    fleet, falling back to e(baseline_pre)."""
    new_post = cells.error_rate(NEW_POST, smoothing)
    base_post = cells.error_rate(BASELINE_POST, smoothing)
    base_pre = cells.error_rate(BASELINE_PRE, smoothing)
    baseline = np.where(np.isnan(base_post), base_pre, base_post)
    return np.nan_to_num(new_post - baseline, nan=0.0)


def pre_error_rate(cells: TimeSeriesCells, smoothing: float = 1.0) -> np.ndarray:
    """Pre-deploy error rate of the incumbent fleet (``baseline_pre``)."""
    return np.nan_to_num(cells.error_rate(BASELINE_PRE, smoothing), nan=0.0)


SCALAR_FEATURES = {
    "version_error_delta": version_error_delta,
    "pre_error_rate": pre_error_rate,
}


def build_scalar_features(cells: TimeSeriesCells, names: tuple[str, ...] | None = None) -> np.ndarray:
    """Stack the requested per-instance scalar features into ``(N, k)``. Must be computed on the
    full 5-channel cells (before ``apply_channels``), since the builders read hits and errors."""
    n = len(cells.instance_ids)
    if not names:
        return np.zeros((n, 0), dtype=np.float32)
    cols = []
    for name in names:
        try:
            fn = SCALAR_FEATURES[name]
        except KeyError:
            raise ValueError(f"Unknown scalar feature {name!r}; expected one of {sorted(SCALAR_FEATURES)}") from None
        cols.append(fn(cells).reshape(-1, 1))
    return np.concatenate(cols, axis=1).astype(np.float32)


def post_buckets(subtask: str) -> int:
    return round(FD_SUBTASKS[subtask] / FD_TIME_SERIES_INTERVAL_SECONDS)


def default_pre_buckets() -> int:
    return round(FD_W_PRE_SECONDS / FD_TIME_SERIES_INTERVAL_SECONDS)


def build_time_series_cells(
    labels_df: pd.DataFrame,
    time_series_df: pd.DataFrame,
    subtask: str,
    n_pre: int | None = None,
) -> TimeSeriesCells:
    """Build the version-contrast 3-cell time-series representation for every labelled instance.
    ``n_pre`` caps the pre-window to its last ``n_pre`` buckets before T0 (e.g. 90 = last 15min),
    ``None`` uses the full W_pre."""
    n_pre = n_pre or default_pre_buckets()
    n_post = post_buckets(subtask)

    target_version = dict(zip(labels_df["instance_id"], labels_df["target_version"]))
    # sort=False: row order comes from labels_df below, so skip pandas' group-key sort.
    grouped = {iid: g for iid, g in time_series_df.groupby("instance_id", sort=False)}

    instance_ids = labels_df["instance_id"].tolist()
    n = len(instance_ids)
    baseline_pre = np.zeros((n, N_CHANNELS, n_pre), dtype=np.float32)
    baseline_post = np.zeros((n, N_CHANNELS, n_post), dtype=np.float32)
    new_post = np.zeros((n, N_CHANNELS, n_post), dtype=np.float32)
    present = np.zeros((n, 3), dtype=bool)

    for i, iid in enumerate(instance_ids):
        group = grouped.get(iid)
        if group is None:
            continue
        tv = target_version[iid]
        is_new = group["version"] == tv
        t0_index = int(group["t0_index"].iloc[0])
        # Pooling stacks versions by position and slices at one t0_index, which is valid only if
        # every version of the instance shares the same T0 offset (same fetch window + pre-T0 fill).
        if (group["t0_index"] != t0_index).any():
            raise ValueError(
                f"{iid}: versions have differing t0_index "
                f"{sorted(group['t0_index'].unique())}; cell pooling assumes a shared T0 grid."
            )

        new_rows = [_to_2d(t) for t in group.loc[is_new, "target"]]
        base_rows = [_to_2d(t) for t in group.loc[~is_new, "target"]]

        if base_rows:
            base = _pool_versions(base_rows)
            baseline_pre[i] = _slice_pre(base, t0_index, n_pre)
            present[i, 0] = True
            if n_post > 0:
                baseline_post[i] = _slice_post(base, t0_index, n_post)
                present[i, 1] = True
        if new_rows and n_post > 0:
            new = _pool_versions(new_rows)
            new_post[i] = _slice_post(new, t0_index, n_post)
            present[i, 2] = True

    labels = labels_df["label"].astype(int).to_numpy()
    return TimeSeriesCells(
        instance_ids=instance_ids,
        baseline_pre=baseline_pre,
        baseline_post=baseline_post,
        new_post=new_post,
        present=present,
        labels=labels,
        n_pre=n_pre,
        n_post=n_post,
    )


# =============================================================================
# Internal
# =============================================================================


def _to_2d(target: object) -> np.ndarray:
    """Released ``target`` (object array of C channel-sequences) -> ``(C, T)`` float array."""
    return np.vstack([np.asarray(channel, dtype=np.float32) for channel in target])


def _pool_versions(rows: list[np.ndarray]) -> np.ndarray:
    """Pool ``(C, T)`` version series into one, summing counts and hits-weighting latency.
    Lengths may differ by a bucket, so align on index 0 (T0-anchored) by padding to the max."""
    t_max = max(r.shape[1] for r in rows)
    stacked = np.full((len(rows), N_CHANNELS, t_max), np.nan, dtype=np.float32)
    for v, r in enumerate(rows):
        stacked[v, :, : r.shape[1]] = r

    pooled = np.zeros((N_CHANNELS, t_max), dtype=np.float32)
    for c in _COUNT_IDX:
        pooled[c] = np.nansum(stacked[:, c, :], axis=0)

    hits = stacked[:, HITS_IDX, :]  # (V, T) weights for latency pooling
    weight = np.where(np.isnan(hits), 0.0, hits)
    total_weight = weight.sum(axis=0)  # (T,)
    for c in _LATENCY_IDX:
        vals = np.where(np.isnan(stacked[:, c, :]), 0.0, stacked[:, c, :])
        with np.errstate(invalid="ignore", divide="ignore"):
            avg = (vals * weight).sum(axis=0) / total_weight
        pooled[c] = np.where(total_weight > 0, avg, np.nan)
    return pooled


def _slice_pre(series: np.ndarray, t0_index: int, n_pre: int) -> np.ndarray:
    """Last ``n_pre`` buckets before T0, right-aligned (zero/NaN-padded on the left)."""
    out = _empty_window(n_pre)
    start = max(0, t0_index - n_pre)
    chunk = series[:, start:t0_index]
    if chunk.shape[1]:
        out[:, n_pre - chunk.shape[1]:] = chunk
    return out


def _slice_post(series: np.ndarray, t0_index: int, n_post: int) -> np.ndarray:
    """First ``n_post`` buckets from T0, left-aligned (zero/NaN-padded on the right)."""
    out = _empty_window(n_post)
    chunk = series[:, t0_index : t0_index + n_post]
    if chunk.shape[1]:
        out[:, : chunk.shape[1]] = chunk
    return out


def _empty_window(n: int) -> np.ndarray:
    """Empty cell window: counts 0-filled, latencies NaN-filled."""
    out = np.zeros((N_CHANNELS, n), dtype=np.float32)
    for c in _LATENCY_IDX:
        out[c] = np.nan
    return out
