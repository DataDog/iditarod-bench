from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = (
    "n_spans", "depth", "width_ratio", "n_services",
    "max_branch", "mean_branch", "max_sib_repeat",
    "n_err", "err_frac", "has_err", "root_err", "swallowed",
    "err_depth_min", "err_depth_max", "err_leaf_frac", "n_err_branches",
    "log_root_dur", "log_span_dur_p50", "log_span_dur_max", "child_dur_share",
    "dep_span_frac", "dep_depth_mean", "n_err_dep", "n_err_other",
    "err_other_frac", "err_strictly_downstream", "log_dep_dur_max",
)

_NS_PER_S = 1e9
_MAX_DEPTH = 64  # traversal cap; deeper spans keep the depth of their last resolved ancestor


def trace_features(spans: pd.DataFrame, service: str, target_version: str) -> pd.DataFrame:
    """One row per trace: vocabulary-free features plus ``trace_id, t_start_s, is_new`` bookkeeping.
    ``service`` / ``target_version`` set ``is_new`` (the version-contrast axis) only, never a feature.
    """
    df = _prepare(spans)
    if df.empty:
        return pd.DataFrame(columns=["trace_id", "t_start_s", "is_new", *FEATURES])

    g = df.groupby("tix", sort=True)
    roots = df[~df.has_parent].groupby("tix", sort=True)
    out = pd.DataFrame({"trace_id": g["trace_id"].first()})
    out["t_start_s"] = g["start_time"].min() / _NS_PER_S
    out["is_new"] = _is_new(df, service, target_version)

    _shape_features(df, g, out)
    _error_features(df, g, roots, out)
    _latency_features(df, g, roots, out)
    _dependency_features(df, g, out, service)

    return out.reset_index(drop=True)


# =============================================================================
# Feature groups
# =============================================================================


def _shape_features(df: pd.DataFrame, g, out: pd.DataFrame) -> None:
    """Size, depth and branching. Service identity enters only as a count / a sibling equality."""
    out["n_spans"] = g.size()
    out["depth"] = g["depth"].max()
    out["width_ratio"] = out["n_spans"] / out["depth"].clip(lower=1)
    out["n_services"] = g["service"].nunique()

    # Branching factor over the spans that HAVE children (parents only), per trace.
    kids = df[df.has_parent].groupby(["tix", "parent_id"], sort=False).size()
    kids_by_trace = kids.groupby(level=0)
    out["max_branch"] = kids_by_trace.max().reindex(out.index, fill_value=0)
    out["mean_branch"] = kids_by_trace.mean().reindex(out.index, fill_value=0.0)

    # Retry proxy: the largest number of same-service siblings under one parent. Uses only equality
    # between service names inside a trace, so it is independent of which services those are.
    sib = df[df.has_parent].groupby(["tix", "parent_id", "service"], sort=False).size()
    out["max_sib_repeat"] = sib.groupby(level=0).max().reindex(out.index, fill_value=0)


def _error_features(df: pd.DataFrame, g, roots, out: pd.DataFrame) -> None:
    """Error topology: prevalence, where in the tree, how clustered.
    ``swallowed`` = root OK but an error below, invisible to any root-level error-rate signal.
    """
    out["n_err"] = g["is_err"].sum()
    out["err_frac"] = out["n_err"] / out["n_spans"]
    out["has_err"] = (out["n_err"] > 0).astype(np.float32)
    out["root_err"] = roots["is_err"].max().reindex(out.index, fill_value=False).astype(np.float32)
    out["swallowed"] = ((out["root_err"] == 0) & (out["n_err"] > 0)).astype(np.float32)

    err = df[df.is_err]
    if err.empty:
        for c in ("err_depth_min", "err_depth_max", "err_leaf_frac", "n_err_branches"):
            out[c] = 0.0
        return
    eg = err.groupby("tix", sort=False)
    depth = out["depth"].clip(lower=1)
    out["err_depth_min"] = (eg["depth"].min().reindex(out.index) / depth).fillna(0.0)
    out["err_depth_max"] = (eg["depth"].max().reindex(out.index) / depth).fillna(0.0)
    out["err_leaf_frac"] = eg["is_leaf"].mean().reindex(out.index).fillna(0.0)
    # Independent failure branches: distinct depth-1 ancestors carrying an error. Separates one deep
    # cascade from several unrelated leaf failures at the same error count.
    out["n_err_branches"] = eg["branch"].nunique().reindex(out.index).fillna(0.0)


def _latency_features(df: pd.DataFrame, g, roots, out: pd.DataFrame) -> None:
    """Latency structure: log1p'd durations (heavy-tailed ns) and a scale-free child-duration share.
    Being log/ratio-based, none of these is a service-scale fingerprint the way a raw duration is.
    """
    root_dur = roots["duration"].max().reindex(out.index, fill_value=0.0).clip(lower=0)
    out["log_root_dur"] = np.log1p(root_dur)
    out["log_span_dur_p50"] = np.log1p(g["duration"].median().clip(lower=0))
    out["log_span_dur_max"] = np.log1p(g["duration"].max().clip(lower=0))
    child = df[df.has_parent].groupby("tix", sort=False)["duration"].sum().reindex(out.index, fill_value=0.0)
    out["child_dur_share"] = (child / root_dur.where(root_dur > 0)).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _dependency_features(df: pd.DataFrame, g, out: pd.DataFrame, service: str) -> None:
    """Split the error mass by whether it falls on the deployed service's own spans or a dependency.
    ``err_strictly_downstream`` isolates dependency errors that never reach the deployed service's own
    error signal, using only the predicate "is this the deployed service", never its identity.
    """
    is_dep = (df["service"].astype(str) == str(service))
    dep = df[is_dep]
    n_spans = out["n_spans"]
    out["dep_span_frac"] = g.apply(lambda _s: 0.0) if dep.empty else (
        dep.groupby("tix").size().reindex(out.index, fill_value=0) / n_spans)
    if dep.empty:
        for c in ("dep_depth_mean", "n_err_dep", "log_dep_dur_max"):
            out[c] = 0.0
    else:
        dg = dep.groupby("tix", sort=True)
        out["dep_depth_mean"] = dg["depth"].mean().reindex(out.index, fill_value=0.0)
        out["n_err_dep"] = dg["is_err"].sum().reindex(out.index, fill_value=0.0)
        out["log_dep_dur_max"] = np.log1p(dg["duration"].max().reindex(out.index, fill_value=0.0).clip(lower=0))
    out["dep_span_frac"] = out["dep_span_frac"].fillna(0.0)
    out["n_err_other"] = (out["n_err"] - out["n_err_dep"]).clip(lower=0)
    out["err_other_frac"] = (out["n_err_other"] / out["n_err"].where(out["n_err"] > 0)).fillna(0.0)
    out["err_strictly_downstream"] = ((out["n_err_dep"] == 0) & (out["n_err_other"] > 0)).astype(np.float32)


# =============================================================================
# Internal
# =============================================================================


def _prepare(spans: pd.DataFrame) -> pd.DataFrame:
    """Normalise dtypes, resolve roots, and attach per-span depth / leaf / depth-1-branch columns."""
    df = spans.copy()
    df["duration"] = pd.to_numeric(df["duration"], errors="coerce").fillna(0.0)
    df["start_time"] = pd.to_numeric(df["start_time"], errors="coerce").fillna(0.0)
    df["is_err"] = (df["status"].astype(str) == "error")
    df["tix"] = df["trace_id"].astype("category").cat.codes

    # A span is a root when its parent_id is absent or points outside the trace (same rule as
    # baselines/trace_encoder/data/vector/vocab.py, so the tree matches what the encoders saw).
    pid = df["parent_id"].astype("string")
    pid = pid.where(~pid.isin(["", "0"]))
    key = df["tix"].astype(str) + "|" + df["span_id"].astype(str)
    parent_key = df["tix"].astype(str) + "|" + pid
    # Row index of each span's parent (-1 for roots); the whole tree as one integer array.
    uniq = pd.Index(key)
    parent_row = uniq.get_indexer(parent_key.where(pid.notna(), other="\x00"))
    df["has_parent"] = parent_row >= 0
    df["parent_id"] = pid.where(df["has_parent"])
    df["is_leaf"] = ~np.isin(np.arange(len(df)), parent_row[parent_row >= 0])

    df["depth"], df["branch"] = _depth_and_branch(parent_row)
    return df


def _depth_and_branch(parent_row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-span depth (root = 0) and depth-1 ancestor, by climbing parent pointers.
    Vectorised integer gathers: each round lifts every still-parented span one level toward its root.
    """
    n = len(parent_row)
    cur = np.arange(n)
    last = np.arange(n)          # last node before the root == the depth-1 ancestor
    depth = np.zeros(n, dtype=np.int32)
    for _ in range(_MAX_DEPTH):
        nxt = parent_row[cur]
        active = nxt >= 0
        if not active.any():
            break
        last[active] = cur[active]
        cur = np.where(active, nxt, cur)
        depth += active
    return depth, last


def _is_new(df: pd.DataFrame, service: str, target_version: str) -> pd.Series:
    """Version-contrast axis: a trace is ``new`` iff a span of the deployed service runs the target
    version."""
    dep = df[df["service"].astype(str) == str(service)]
    if dep.empty:
        return pd.Series(False, index=sorted(df.tix.unique()))
    hit = dep.assign(_m=dep["version"].astype(str) == str(target_version)).groupby("tix")["_m"].max()
    return hit.reindex(sorted(df.tix.unique()), fill_value=False)
