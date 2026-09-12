from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baselines.fd.data.time_series_cells import (
    ERRORS_IDX,
    HITS_IDX,
    TimeSeriesCells,
    pre_error_rate,
    version_error_delta,
)
from baselines.fd.data.splits import CELLS

logger = logging.getLogger(__name__)

def version_error_delta_predict(cells: TimeSeriesCells, smoothing: float = 1.0) -> pd.DataFrame:
    """Score = ``version_error_delta``."""
    return pd.DataFrame({"instance_id": cells.instance_ids, "score": version_error_delta(cells, smoothing)})


def pre_error_rate_predict(cells: TimeSeriesCells, smoothing: float = 1.0) -> pd.DataFrame:
    """Score = ``pre_error_rate``."""
    return pd.DataFrame({"instance_id": cells.instance_ids, "score": pre_error_rate(cells, smoothing)})


def lightgbm_predict(
    train_cells: TimeSeriesCells,
    eval_cells: TimeSeriesCells,
    val_cells: TimeSeriesCells | None = None,
    params: dict | None = None,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """Train a LightGBM classifier on the selected feature groups and predict on ``eval_cells``.
    ``features`` names the ``_FEATURE_BUILDERS`` groups to concatenate, defaulting to the raw
    ``cells`` series. Drop ``cells`` from the list for engineered features only."""
    from lightgbm import LGBMClassifier, early_stopping, log_evaluation

    x_train = _features(train_cells, features)
    x_eval = _features(eval_cells, features)

    default_params = dict(
        n_estimators=500, learning_rate=0.05, num_leaves=31,
        subsample=0.8, colsample_bytree=0.8, class_weight="balanced",
        random_state=42, n_jobs=-1, verbosity=-1,
    )
    default_params.update(params or {})
    model = LGBMClassifier(**default_params)

    fit_kwargs: dict = {}
    if val_cells is not None:
        fit_kwargs = dict(
            eval_set=[(_features(val_cells, features), val_cells.labels)],
            eval_metric="average_precision",
            callbacks=[early_stopping(50, verbose=False), log_evaluation(0)],
        )
    model.fit(x_train, train_cells.labels, **fit_kwargs)

    score = model.predict_proba(x_eval)[:, 1]
    return pd.DataFrame({"instance_id": eval_cells.instance_ids, "score": score})


def logreg_predict(
    train_cells: TimeSeriesCells,
    eval_cells: TimeSeriesCells,
    val_cells: TimeSeriesCells | None = None,
    params: dict | None = None,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """Logistic regression on the selected feature groups: impute(median) + standardize + logistic.
    ``params`` takes a fixed ``C`` or a ``C_grid`` tuned on ``val_cells`` by average precision,
    plus ``l1_ratio`` (0=L2, 1=L1, between=elasticnet)."""
    params = dict(params or {})
    l1_ratio = params.get("l1_ratio", 0.0)
    c_grid = [params["C"]] if "C" in params else params.get("C_grid", [1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0])

    x_train = _features(train_cells, features)
    x_eval = _features(eval_cells, features)

    def build(c: float):
        if l1_ratio == 0.0:  # L2 uses lbfgs, saga only when sparsity is requested
            clf = LogisticRegression(class_weight="balanced", max_iter=5000, C=c)
        else:
            clf = LogisticRegression(
                solver="saga", l1_ratio=l1_ratio, class_weight="balanced", max_iter=5000, C=c,
            )
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), clf)

    best_c = c_grid[0]
    if val_cells is not None and len(c_grid) > 1:
        x_val = _features(val_cells, features)
        best_ap = -1.0
        for c in c_grid:
            m = build(c).fit(x_train, train_cells.labels)
            ap = average_precision_score(val_cells.labels, m.predict_proba(x_val)[:, 1])
            if ap > best_ap:
                best_ap, best_c = ap, c

    model = build(best_c).fit(x_train, train_cells.labels)
    score = model.predict_proba(x_eval)[:, 1]
    return pd.DataFrame({"instance_id": eval_cells.instance_ids, "score": score})


# =============================================================================
# Feature builders
# =============================================================================

_DEFAULT_FEATURES = ("cells",)


def _raw_cells(cells: TimeSeriesCells) -> np.ndarray:
    """Every cell flattened to one column per (channel, time bucket), full-resolution.
    NaNs (empty latency buckets) are kept - LightGBM handles them natively."""
    parts = [cells.baseline_pre, cells.baseline_post, cells.new_post]
    return np.concatenate([p.reshape(p.shape[0], -1) for p in parts], axis=1)


def _cell_error_rates(cells: TimeSeriesCells) -> np.ndarray:
    """Per-cell error rate, ``(N, 3)`` (baseline_pre, baseline_post, new_post), NaN where absent."""
    return np.column_stack([cells.error_rate(c) for c in CELLS])


def _cells_error_rate(cells: TimeSeriesCells) -> np.ndarray:
    """Per-bucket error rate ``errors[t]/hits[t]`` as a univariate series per cell, concatenated.
    NaN where a bucket has no traffic (hits == 0). No latency, no raw counts."""
    parts = []
    for arr in (cells.baseline_pre, cells.baseline_post, cells.new_post):
        hits, errors = arr[:, HITS_IDX, :], arr[:, ERRORS_IDX, :]
        parts.append(np.where(hits > 0, errors / np.maximum(hits, 1e-9), np.nan))
    return np.concatenate(parts, axis=1)


def _cells_hits_errors(cells: TimeSeriesCells) -> np.ndarray:
    """Raw hits + errors count series per cell, flattened (no latency channels)."""
    parts = [arr[:, [HITS_IDX, ERRORS_IDX], :].reshape(arr.shape[0], -1)
             for arr in (cells.baseline_pre, cells.baseline_post, cells.new_post)]
    return np.concatenate(parts, axis=1)


# Composable feature groups, concatenated in the order requested.
_FEATURE_BUILDERS = {
    "cells": _raw_cells,
    "cells_hits_errors": _cells_hits_errors,
    "cells_error_rate": _cells_error_rate,
    "error_rate": _cell_error_rates,
    "version_error_delta": lambda c: version_error_delta(c).reshape(-1, 1),
    "pre_error_rate": lambda c: pre_error_rate(c).reshape(-1, 1),
}


def _features(cells: TimeSeriesCells, features: list[str] | None = None) -> np.ndarray:
    """Concatenate the requested feature groups (``None`` -> raw ``cells``)."""
    cols = []
    for name in features or _DEFAULT_FEATURES:
        try:
            builder = _FEATURE_BUILDERS[name]
        except KeyError:
            raise ValueError(f"Unknown feature {name!r}; expected one of {sorted(_FEATURE_BUILDERS)}") from None
        cols.append(builder(cells))
    return np.concatenate(cols, axis=1).astype(np.float32)
