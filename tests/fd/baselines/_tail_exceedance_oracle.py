import pandas as pd

from baselines.trace_encoder.data.vector.features.summary import FEATURES

# Verbatim copy of the pandas implementation that produced the published soedge18 numbers, kept as the
# independent ORACLE that baselines/fd/models/cross_cell/tail_exceedance.py is checked bit-exact against. It lives
# in the test tree because it is not on any runtime path. Do not "clean it up": its value is being the
# original, so any edit weakens the comparison.


def baseline_relative(windowed: pd.DataFrame, features: tuple[str, ...] = FEATURES,
                      q: float = 0.95, pseudocount: float = 0.0) -> pd.DataFrame:
    """Per-instance exceedance rates: where does the new version sit in the INCUMBENT's own spread?"""
    ref = (windowed[windowed.cell == "baseline_pre"]
           .groupby("instance_id")[list(features)].quantile(q))
    out = []
    for cell, suffix in (("new_post", "exc_new"), ("baseline_post", "exc_base")):
        bag = windowed[windowed.cell == cell]
        if bag.empty:
            continue
        thr = ref.reindex(bag.instance_id.to_numpy())
        over = pd.DataFrame(bag[list(features)].to_numpy() > thr.to_numpy(),
                            index=bag.instance_id.to_numpy(), columns=list(features))
        rate = _shrunk_rate(over, q, pseudocount)
        out.append(rate.add_suffix(f"__{suffix}"))
    exc = pd.concat(out, axis=1).reindex(ref.index)
    for f in features:
        if f"{f}__exc_new" in exc and f"{f}__exc_base" in exc:
            exc[f"{f}__exc_did"] = exc[f"{f}__exc_new"] - exc[f"{f}__exc_base"]
    return exc


def _shrunk_rate(over: pd.DataFrame, q: float, pseudocount: float) -> pd.DataFrame:
    """Bag exceedance rate, optionally Beta-shrunk toward its own null value ``1 - q``."""
    if pseudocount <= 0:
        return over.groupby(level=0).mean()
    k = over.groupby(level=0).sum()
    n = over.groupby(level=0).size()
    return (k.add(pseudocount * (1.0 - q))).div(n + pseudocount, axis=0)
