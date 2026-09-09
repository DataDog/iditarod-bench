from __future__ import annotations

import numpy as np
import pandas as pd

# Derived on pre-v0.7.0 data and FROZEN, because every published FD trace number was measured on it.
# Re-measured on v0.7.0 FD-1m train it is neither
# frequency-ordered nor >99% coverage: Type1 (.154) outranks Type6 (.047), and Type7 (.011) is more
# frequent than the Type4 (.009) kept here. These 6 cover 97.78% of span mass, and 8 would be needed
# for >99%. See TYPE_VOCAB_FULL in the handcrafted featuriser for the measured 19-value list.
# Everything outside the vocabulary folds into "other".
TYPE_VOCAB = ("None", "Type6", "Type1", "Type3", "Type4", "Type2")
KIND_VOCAB = ("None", "SpanKind4", "SpanKind1", "SpanKind2")

FEATURES = tuple(
    [f"err_type_{v}" for v in (*TYPE_VOCAB, "other")]
    + [f"frac_type_{v}" for v in (*TYPE_VOCAB, "other")]
    + [f"err_kind_{v}" for v in (*KIND_VOCAB, "other")]
    + ["n_err_typed"]
)

_NS_PER_S = 1e9


def typed_features(spans: pd.DataFrame, service: str, target_version: str) -> pd.DataFrame:
    """One row per trace: error counts and span shares by span type and span kind. ``service`` /
    ``target_version`` set ``is_new`` only, matching ``summary.trace_features`` (blocks join on trace_id).
    """
    df = spans.copy()
    if df.empty:
        return pd.DataFrame(columns=["trace_id", "t_start_s", "is_new", *FEATURES])
    df["is_err"] = df["status"].astype(str) == "error"
    df["tix"] = df["trace_id"].astype("category").cat.codes
    df["_type"] = _bucket(df["type"], TYPE_VOCAB)
    df["_kind"] = _bucket(df["span_kind"], KIND_VOCAB)

    g = df.groupby("tix", sort=True)
    out = pd.DataFrame({"trace_id": g["trace_id"].first()})
    out["t_start_s"] = g["start_time"].min() / _NS_PER_S
    out["is_new"] = _is_new(df, service, target_version)

    n_spans = g.size()
    _counts(df, out, "_type", (*TYPE_VOCAB, "other"), "err_type_", errors_only=True)
    _counts(df, out, "_type", (*TYPE_VOCAB, "other"), "frac_type_", errors_only=False, denom=n_spans)
    _counts(df, out, "_kind", (*KIND_VOCAB, "other"), "err_kind_", errors_only=True)
    out["n_err_typed"] = g["is_err"].sum()
    return out.fillna(0.0).reset_index(drop=True)


def _counts(df: pd.DataFrame, out: pd.DataFrame, col: str, vocab: tuple[str, ...],
            prefix: str, errors_only: bool, denom: pd.Series | None = None) -> None:
    """Pivot per-trace counts of ``col`` into one column per vocabulary value."""
    src = df[df.is_err] if errors_only else df
    if src.empty:
        for v in vocab:
            out[f"{prefix}{v}"] = 0.0
        return
    wide = src.groupby(["tix", col], sort=False).size().unstack(col).reindex(
        index=out.index, columns=list(vocab)).fillna(0.0)
    if denom is not None:
        wide = wide.div(denom.reindex(out.index).clip(lower=1), axis=0)
    for v in vocab:
        out[f"{prefix}{v}"] = wide[v].to_numpy()


def _bucket(s: pd.Series, vocab: tuple[str, ...]) -> pd.Series:
    """Map a categorical column onto a fixed vocabulary, folding unseen values into ``other``."""
    v = s.astype(str)
    return v.where(v.isin(vocab), "other")


def _is_new(df: pd.DataFrame, service: str, target_version: str) -> pd.Series:
    dep = df[df["service"].astype(str) == str(service)]
    idx = sorted(df.tix.unique())
    if dep.empty:
        return pd.Series(False, index=idx)
    hit = dep.assign(_m=dep["version"].astype(str) == str(target_version)).groupby("tix")["_m"].max()
    return hit.reindex(idx, fill_value=False)
