from __future__ import annotations

import numpy as np
import pandas as pd

from baselines.trace_encoder.data.vector.features.typed import TYPE_VOCAB

_TYPES = (*TYPE_VOCAB, "other")

FEATURES = tuple(
    [f"so_edge_from_{v}" for v in _TYPES]
    + ["so_edge_same_type"]
    + [f"so_leaf_{v}" for v in _TYPES]
    + [f"so_fanout_{v}" for v in _TYPES]
    + [f"so_erredge_from_{v}" for v in _TYPES]
    + ["so_pair_entropy", "so_pair_top_share"]
)

FAMILY_COLUMNS = {
    "so_edge_type": tuple([f"so_edge_from_{v}" for v in _TYPES] + ["so_edge_same_type"]),
    "so_leaf": tuple(f"so_leaf_{v}" for v in _TYPES),
    "so_fanout": tuple(f"so_fanout_{v}" for v in _TYPES),
    "so_err_edge": tuple(f"so_erredge_from_{v}" for v in _TYPES),
    "so_pair_div": ("so_pair_entropy", "so_pair_top_share"),
}


def feature_columns(type_vocab: tuple[str, ...] | None = None) -> tuple[str, ...]:
    """The emitted column names for a given type vocabulary. ``None`` is the default ``TYPE_VOCAB``."""
    types = _bucket_list(type_vocab)
    return tuple(
        [f"so_edge_from_{v}" for v in types]
        + ["so_edge_same_type"]
        + [f"so_leaf_{v}" for v in types]
        + [f"so_fanout_{v}" for v in types]
        + [f"so_erredge_from_{v}" for v in types]
        + ["so_pair_entropy", "so_pair_top_share"]
    )


def second_order_features(spans: pd.DataFrame, service: str, target_version: str,
                          type_vocab: tuple[str, ...] | None = None) -> pd.DataFrame:
    """One row per trace. Shares of edges or of spans, plus two scalars.

    ``type_vocab`` widens or narrows the span-type buckets. Values outside it always fold into
    ``"other"``, whatever its size, so the layout stays fixed and an unseen test value has a home.
    ``None`` keeps the default ``TYPE_VOCAB`` and is bit-identical to the single-vocabulary version.
    """
    types = _bucket_list(type_vocab)
    df = _prepare(spans, types)
    if df.empty:
        return pd.DataFrame(columns=["trace_id", "t_start_s", "is_new", *feature_columns(type_vocab)])

    g = df.groupby("tix", sort=True)
    out = pd.DataFrame({"trace_id": g["trace_id"].first()})
    out["t_start_s"] = g["start_time"].min() / 1e9
    out["is_new"] = _is_new(df, service, target_version)

    edges = df[df.has_parent]
    n_edges = edges.groupby("tix").size().reindex(out.index).replace(0, np.nan)

    _share_by(edges, out, "parent_type", "so_edge_from_", n_edges, types)
    same = edges[edges.parent_type == edges._type]
    out["so_edge_same_type"] = ((same.groupby("tix").size().reindex(out.index).fillna(0.0)
                                 / n_edges).fillna(0.0).to_numpy())

    _leaf_share_within_type(df, out, types)
    _fanout_within_type(df, out, g, types)
    _share_by(edges[edges.is_err], out, "parent_type", "so_erredge_from_", n_edges, types)
    _pair_diversity(edges, out)
    return out.fillna(0.0).reset_index(drop=True)


def _bucket_list(type_vocab: tuple[str, ...] | None) -> tuple[str, ...]:
    """The vocabulary plus the catch-all, which is always last and always present."""
    return (*(type_vocab if type_vocab is not None else TYPE_VOCAB), "other")


def _share_by(src: pd.DataFrame, out: pd.DataFrame, col: str, prefix: str,
              denom: pd.Series, types: tuple[str, ...]) -> None:
    """Share of ``denom`` falling in each bucket of ``col``. An absent bucket gets a defined 0."""
    if src.empty:
        for v in types:
            out[f"{prefix}{v}"] = 0.0
        return
    wide = (src.groupby(["tix", col], sort=False).size().unstack(col)
            .reindex(index=out.index, columns=list(types)).fillna(0.0))
    for v in types:
        out[f"{prefix}{v}"] = (wide[v] / denom).fillna(0.0).to_numpy()


def _leaf_share_within_type(df: pd.DataFrame, out: pd.DataFrame, types: tuple[str, ...]) -> None:
    """Share of each type's spans that are leaves, denominated by that type's own span count.
    A type absent from a trace gets 0, so every column stays defined for every row.
    """
    tot = df.groupby(["tix", "_type"], sort=False).size().unstack("_type").reindex(
        index=out.index, columns=list(types))
    leaf = (df[df.n_children == 0].groupby(["tix", "_type"], sort=False).size()
            .unstack("_type").reindex(index=out.index, columns=list(types)))
    for v in types:
        out[f"so_leaf_{v}"] = (leaf[v] / tot[v].replace(0, np.nan)).fillna(0.0).to_numpy()


def _fanout_within_type(df: pd.DataFrame, out: pd.DataFrame, g, types: tuple[str, ...]) -> None:
    """Mean child count per type, divided by the trace's own mean fan-out so it is scale-free."""
    trace_mean = g["n_children"].mean().reindex(out.index).replace(0, np.nan)
    wide = (df.groupby(["tix", "_type"], sort=False)["n_children"].mean()
            .unstack("_type").reindex(index=out.index, columns=list(types)))
    for v in types:
        out[f"so_fanout_{v}"] = (wide[v] / trace_mean).fillna(0.0).to_numpy()


def _pair_diversity(edges: pd.DataFrame, out: pd.DataFrame) -> None:
    """Normalised entropy of the (parent type, child type) distribution, and its top-pair share.
    Entropy near 0 means one pair dominates the call graph, near 1 means call types mix freely.
    """
    if edges.empty:
        out["so_pair_entropy"] = 0.0
        out["so_pair_top_share"] = 0.0
        return
    cnt = edges.groupby(["tix", "parent_type", "_type"], sort=False).size().rename("n").reset_index()
    tot = cnt.groupby("tix")["n"].transform("sum")
    p = (cnt.n / tot).to_numpy()
    contrib = np.where(p > 0, -p * np.log(np.where(p > 0, p, 1.0)), 0.0)
    ent = pd.Series(contrib, index=cnt.tix.to_numpy()).groupby(level=0).sum()
    n_pairs = cnt.groupby("tix").size().clip(lower=2)
    out["so_pair_entropy"] = (ent / np.log(n_pairs)).reindex(out.index).fillna(0.0).to_numpy()
    out["so_pair_top_share"] = (pd.Series(p, index=cnt.tix.to_numpy()).groupby(level=0).max()
                                .reindex(out.index).fillna(0.0).to_numpy())


def _prepare(spans: pd.DataFrame, types: tuple[str, ...]) -> pd.DataFrame:
    """Resolve the tree, attach each span's child count and its PARENT's type bucket."""
    df = spans.copy()
    df["start_time"] = pd.to_numeric(df["start_time"], errors="coerce").fillna(0.0)
    df["is_err"] = df["status"].astype(str) == "error"
    df["tix"] = df["trace_id"].astype("category").cat.codes
    df["_type"] = _bucket(df["type"], types)

    pid = df["parent_id"].astype("string")
    pid = pid.where(~pid.isin(["", "0"]))
    key = df["tix"].astype(str) + "|" + df["span_id"].astype(str)
    parent_key = df["tix"].astype(str) + "|" + pid
    parent_row = pd.Index(key).get_indexer(parent_key.where(pid.notna(), other="\x00"))
    df["has_parent"] = parent_row >= 0
    df["n_children"] = pd.Series(parent_row[parent_row >= 0]).value_counts().reindex(
        range(len(df)), fill_value=0).to_numpy()
    # The parent's type, gathered by row index. This is the whole point of the module.
    types = df["_type"].to_numpy()
    df["parent_type"] = np.where(parent_row >= 0, types[np.maximum(parent_row, 0)], "None")
    return df


def _bucket(values: pd.Series, vocab: tuple[str, ...]) -> pd.Series:
    s = values.astype("string").fillna("None")
    s = s.where(s != "", "None")
    return s.where(s.isin(vocab), "other")


def _is_new(df: pd.DataFrame, service: str, target_version: str) -> pd.Series:
    dep = df[df["service"].astype(str) == str(service)]
    idx = sorted(df.tix.unique())
    if dep.empty:
        return pd.Series(False, index=idx)
    hit = dep.assign(_m=dep["version"].astype(str) == str(target_version)).groupby("tix")["_m"].max()
    return hit.reindex(idx, fill_value=False)
