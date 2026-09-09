"""The span-type vocabulary is now a knob, so the control arm has to be pinned against it.

`soedge18` is the arm every earlier FD number was measured on. Widening the vocabulary must not move
its values, only add columns beside them, otherwise the vocabulary comparison is confounded by a
change in the control.
"""
import numpy as np
import pandas as pd
import pytest

from baselines.trace_encoder.data.vector.features.second_order import (
    FEATURES,
    feature_columns,
    second_order_features,
)
from baselines.trace_encoder.data.vector.features.typed import TYPE_VOCAB
from baselines.trace_encoder.data.vector.handcrafted import BASE_FEATURE_SETS, HandcraftedFeaturiser

# Two rare values that the default vocabulary folds into "other", which is what a wider vocabulary
# has to be able to split back out.
RARE = ("Type9", "Type11")


def _spans(seed: int = 0, n_traces: int = 6, per_trace: int = 9) -> pd.DataFrame:
    """A small forest with a mix of default-vocabulary and out-of-vocabulary span types."""
    rng = np.random.default_rng(seed)
    types = (*TYPE_VOCAB, *RARE)
    rows = []
    for t in range(n_traces):
        for s in range(per_trace):
            rows.append({
                "trace_id": f"t{t}",
                "span_id": f"s{s}",
                # A chain plus branching, so every trace has edges and several depths.
                "parent_id": "" if s == 0 else f"s{max(0, (s - 1) // 2)}",
                "start_time": float(1_000_000_000 * (t + 1) + s),
                "duration": float(rng.integers(1, 5000)),
                "status": "error" if rng.random() < 0.25 else "ok",
                "type": str(rng.choice(types)),
                "span_kind": "SpanKind1",
                "service": "svc",
                "version": "v1",
            })
    return pd.DataFrame(rows)


def test_the_default_vocabulary_is_the_same_whether_it_is_named_or_left_implicit():
    spans = _spans()
    implicit = second_order_features(spans, "", "")
    explicit = second_order_features(spans, "", "", type_vocab=TYPE_VOCAB)
    pd.testing.assert_frame_equal(implicit, explicit)
    assert feature_columns() == FEATURES


def test_widening_the_selection_does_not_move_the_control_arms_values():
    """soedge24 selects all 7 buckets under the SAME vocabulary, so the 4 columns soedge18 keeps must
    come out bit-identical. If they moved, the vocabulary comparison would be measuring a moved
    control rather than a wider vocabulary."""
    spans = _spans(seed=1)
    narrow = HandcraftedFeaturiser(feature_set="soedge18")
    wide = HandcraftedFeaturiser(feature_set="soedge24")
    a, b = narrow.transform(spans), wide.transform(spans)
    assert set(a) == set(b) and a
    shared = [BASE_FEATURE_SETS["soedge24"].columns.index(c)
              for c in BASE_FEATURE_SETS["soedge18"].columns]
    for tid in a:
        assert np.array_equal(a[tid], b[tid][shared]), tid


def test_the_full_bucket_set_conserves_the_whole_edge_mass():
    """What "nothing is dropped" means numerically: with every bucket selected the edge shares sum to
    1 for any trace that has an edge. soedge18 cannot make that claim, and that is the gap being tested."""
    spans = _spans(seed=2)
    so = second_order_features(spans, "", "")
    cols = [f"so_edge_from_{v}" for v in (*TYPE_VOCAB, "other")]
    total = so[cols].sum(axis=1).to_numpy()
    assert np.allclose(total, 1.0), total
    # And the 4 shipped columns really do leave mass on the table, so the arms are not equivalent.
    shipped = so[[f"so_edge_from_{v}" for v in ("Type1", "Type3", "Type4", "Type2")]].sum(axis=1)
    assert (shipped < 1.0 - 1e-9).any()


def test_a_wider_vocabulary_splits_mass_out_of_the_other_bucket():
    """The point of the no-bucketing arm: a value the default vocabulary hides inside "other" gets its
    own column, and the total is conserved rather than created."""
    spans = _spans(seed=3)
    narrow = second_order_features(spans, "", "")
    wide = second_order_features(spans, "", "", type_vocab=(*TYPE_VOCAB, *RARE))
    assert (narrow["so_edge_from_other"] > 0).any(), "fixture must exercise the catch-all"
    assert wide["so_edge_from_other"].sum() < narrow["so_edge_from_other"].sum()
    for v in RARE:
        assert f"so_edge_from_{v}" in wide.columns
    moved = sum(wide[f"so_edge_from_{v}"] for v in RARE)
    np.testing.assert_allclose(
        (wide["so_edge_from_other"] + moved).to_numpy(),
        narrow["so_edge_from_other"].to_numpy(), atol=1e-12)


def test_every_declared_feature_set_asks_only_for_columns_that_get_computed():
    """A column list and a vocabulary that disagree would fail at transform time on real data only,
    so check the pairing here for every declared set."""
    spans = _spans(seed=4)
    for name, spec in BASE_FEATURE_SETS.items():
        emitted = set(feature_columns(spec.type_vocab))
        missing = [c for c in spec.columns
                   if c.startswith("so_") and c not in emitted]
        assert not missing, f"{name} asks for uncomputed columns: {missing}"
        out = HandcraftedFeaturiser(feature_set=name).transform(spans)
        assert out and all(v.shape == (len(spec.columns),) for v in out.values()), name


def test_an_unknown_feature_set_fails_loudly():
    with pytest.raises(ValueError, match="unknown feature_set"):
        HandcraftedFeaturiser(feature_set="nope")


# Column means over the `_spans(0)` fixture, frozen the day the span-type vocabulary became a knob and
# verified bit-identical against the pre-refactor single-vocabulary code on 12 fixtures and 34 columns.
# soedge18 is the arm every published FD trace number was measured on, so if these move, the comparison
# is measuring a moved control rather than a wider vocabulary. A mean per column localises the drift.
GOLDEN = {
    "soedge18": [0.11111111, 0.22222222, 0.44444445, 0.22222222, 0.00000000, 0.08333334, 0.20833331,
                 0.20833331, 0.08333334],
    "soedge24": [0.11111111, 0.22222222, 0.44444445, 0.22222222, 0.00000000, 0.12500000, 0.08333334,
                 0.08333334, 0.20833331, 0.20833331, 0.08333334, 0.20833331],
    "soedge50": [0.11111111, 0.22222222, 0.44444445, 0.22222222, 0.00000000, 0.12500000, 0.08333334,
                 0.08333334, 0.20833331, 0.08333334, 0.00000000, 0.20833331, 0.00000000, 0.16666667,
                 0.00000000, 0.00000000, 0.04166667, 0.00000000, 0.00000000, 0.00000000, 0.00000000,
                 0.00000000, 0.00000000, 0.00000000, 0.00000000],
}


@pytest.mark.parametrize("feature_set", sorted(GOLDEN))
def test_feature_values_match_the_frozen_reference(feature_set):
    spans = _spans(0)
    out = HandcraftedFeaturiser(feature_set=feature_set).transform(spans)
    got = np.stack([out[t] for t in sorted(out)]).mean(axis=0)
    np.testing.assert_allclose(got, GOLDEN[feature_set], atol=1e-7)
