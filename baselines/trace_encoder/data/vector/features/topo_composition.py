from __future__ import annotations

import numpy as np
import pandas as pd

DEPTH_BUCKETS = (0, 1, 2, 3)          # plus a 4+ catch-all
FAN_BUCKETS = (0, 1, 2)               # plus a 3+ catch-all

FEATURES = tuple(
    [f"depthshare_d{b}" for b in DEPTH_BUCKETS] + ["depthshare_d4p"]
    + [f"fanshare_f{b}" for b in FAN_BUCKETS] + ["fanshare_f3p"]
    + ["durshare_hi", "durshare_mid", "durshare_lo"]
    + [f"errdepthshare_d{b}" for b in DEPTH_BUCKETS] + ["errdepthshare_d4p"]
)

_NS_PER_S = 1e9
_MAX_DEPTH = 64


def topo_composition_features(spans: pd.DataFrame, service: str, target_version: str) -> pd.DataFrame:
    """One row per trace; every column is a share of that trace's spans, so all are dense and bounded."""
    df = _prepare(spans)
    if df.empty:
        return pd.DataFrame(columns=["trace_id", "t_start_s", "is_new", *FEATURES])

    g = df.groupby("tix", sort=True)
    out = pd.DataFrame({"trace_id": g["trace_id"].first()})
    out["t_start_s"] = g["start_time"].min() / _NS_PER_S
    out["is_new"] = _is_new(df, service, target_version)
    n_spans = g.size().reindex(out.index).replace(0, np.nan)

    _share(df, out, "depth_b", [f"d{b}" for b in DEPTH_BUCKETS] + ["d4p"], "depthshare_", n_spans)
    _share(df, out, "fan_b", [f"f{b}" for b in FAN_BUCKETS] + ["f3p"], "fanshare_", n_spans)
    _share(df, out, "dur_b", ["hi", "mid", "lo"], "durshare_", n_spans)
    _share(df[df.is_err], out, "depth_b", [f"d{b}" for b in DEPTH_BUCKETS] + ["d4p"],
           "errdepthshare_", n_spans)
    return out.fillna(0.0).reset_index(drop=True)


def _share(src: pd.DataFrame, out: pd.DataFrame, col: str, vocab: list[str], prefix: str,
           denom: pd.Series) -> None:
    """Pivot ``col`` into one share-of-total-spans column per bucket.
    ``denom`` is always the trace's total span count, so a bucket absent from a trace gets a defined 0.
    """
    if src.empty:
        for v in vocab:
            out[f"{prefix}{v}"] = 0.0
        return
    wide = (src.groupby(["tix", col], sort=False).size().unstack(col)
            .reindex(index=out.index, columns=vocab).fillna(0.0))
    for v in vocab:
        out[f"{prefix}{v}"] = (wide[v] / denom).fillna(0.0).to_numpy()


def _prepare(spans: pd.DataFrame) -> pd.DataFrame:
    """Resolve the tree and assign each span to its depth, fan-out and duration bucket."""
    df = spans.copy()
    df["duration"] = pd.to_numeric(df["duration"], errors="coerce").fillna(0.0)
    df["start_time"] = pd.to_numeric(df["start_time"], errors="coerce").fillna(0.0)
    df["is_err"] = df["status"].astype(str) == "error"
    df["tix"] = df["trace_id"].astype("category").cat.codes

    pid = df["parent_id"].astype("string")
    pid = pid.where(~pid.isin(["", "0"]))
    key = df["tix"].astype(str) + "|" + df["span_id"].astype(str)
    parent_key = df["tix"].astype(str) + "|" + pid
    parent_row = pd.Index(key).get_indexer(parent_key.where(pid.notna(), other="\x00"))
    df["has_parent"] = parent_row >= 0
    n_children = pd.Series(parent_row[parent_row >= 0]).value_counts().reindex(
        range(len(df)), fill_value=0).to_numpy()

    depth = _depth(parent_row)
    df["depth_b"] = np.where(depth >= 4, "d4p", np.char.add("d", depth.astype(str)))
    df["fan_b"] = np.where(n_children >= 3, "f3p", np.char.add("f", n_children.astype(str)))

    # Duration relative to the trace's OWN root span, so this is scale-free per service.
    root_dur = (df[~df.has_parent].groupby("tix")["duration"].max()
                .reindex(df["tix"].to_numpy()).to_numpy())
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(root_dur > 0, df["duration"].to_numpy() / root_dur, 0.0)
    df["dur_b"] = np.where(frac > 0.5, "hi", np.where(frac > 0.1, "mid", "lo"))
    return df


def _depth(parent_row: np.ndarray) -> np.ndarray:
    cur = np.arange(len(parent_row))
    depth = np.zeros(len(parent_row), dtype=np.int32)
    for _ in range(_MAX_DEPTH):
        nxt = parent_row[cur]
        active = nxt >= 0
        if not active.any():
            break
        cur = np.where(active, nxt, cur)
        depth += active
    return depth


def _is_new(df: pd.DataFrame, service: str, target_version: str) -> pd.Series:
    dep = df[df["service"].astype(str) == str(service)]
    idx = sorted(df.tix.unique())
    if dep.empty:
        return pd.Series(False, index=idx)
    hit = dep.assign(_m=dep["version"].astype(str) == str(target_version)).groupby("tix")["_m"].max()
    return hit.reindex(idx, fill_value=False)
