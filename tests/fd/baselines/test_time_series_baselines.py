import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from baselines.fd.data.time_series_cells import (
    TimeSeriesCells,
    apply_channels,
    pre_error_rate,
    version_error_delta,
)
from baselines.fd.models.baselines import (
    _features,
    lightgbm_predict,
    logreg_predict,
    pre_error_rate_predict,
    version_error_delta_predict,
)


def _cells():
    labels = np.arange(16) % 2
    pre = np.ones((16, 5, 2), dtype=np.float32)
    pre[:, 0, :] = 10
    pre[:, 1, :] = 1
    post = pre.copy()
    new = pre.copy()
    new[:, 1, :] = labels[:, None] * 8
    return TimeSeriesCells(
        instance_ids=[f"deployment-{i}" for i in range(16)],
        baseline_pre=pre,
        baseline_post=post,
        new_post=new,
        present=np.ones((16, 3), dtype=bool),
        labels=labels,
        n_pre=2,
        n_post=2,
    )


def test_time_series_features_keep_cell_channel_and_scalar_order():
    cells = _cells()
    features = _features(cells, ["cells", "version_error_delta", "pre_error_rate"])
    expected = np.concatenate(
        [
            cells.baseline_pre.reshape(16, -1),
            cells.baseline_post.reshape(16, -1),
            cells.new_post.reshape(16, -1),
            version_error_delta(cells)[:, None],
            pre_error_rate(cells)[:, None],
        ],
        axis=1,
    )
    np.testing.assert_array_equal(features, expected)
    rates = apply_channels(cells, "error_rate")
    np.testing.assert_array_equal(
        rates.new_post[:, 0], cells.new_post[:, 1] / cells.new_post[:, 0]
    )


@pytest.mark.parametrize(
    "predict,score",
    [
        (pre_error_rate_predict, pre_error_rate),
        (version_error_delta_predict, version_error_delta),
    ],
)
def test_time_series_heuristics_preserve_ids_and_scores(predict, score):
    cells = _cells()
    predictions = predict(cells)
    assert predictions.instance_id.tolist() == cells.instance_ids
    np.testing.assert_array_equal(predictions.score, score(cells))


@pytest.mark.parametrize(
    "predict,params",
    [
        (lightgbm_predict, {"n_estimators": 3, "n_jobs": 1, "min_child_samples": 1}),
        (logreg_predict, {"C_grid": [0.1, 1.0]}),
    ],
)
def test_classical_time_series_predictors_fit_validate_and_preserve_ids(predict, params):
    cells = _cells()
    predictions = predict(
        cells,
        cells,
        val_cells=cells,
        params=params,
        features=["cells_error_rate", "version_error_delta"],
    )
    assert predictions.instance_id.tolist() == cells.instance_ids
    assert np.isfinite(predictions.score).all()
    assert predictions.score.between(0, 1).all()
    assert (
        predictions.score[cells.labels == 1].mean()
        > predictions.score[cells.labels == 0].mean()
    )


@pytest.mark.parametrize("error_type", ["ModuleNotFoundError", "OSError"])
def test_fd_import_and_other_time_series_predictions_without_lightgbm(error_type, tmp_path):
    root = Path(__file__).resolve().parents[3]
    script = """
import builtins
import importlib.abc
import runpy
import socket
import sys

unavailable = getattr(builtins, sys.argv[2])('LightGBM unavailable in this fixture')
attempts = []
class BlockLightGBM(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'lightgbm' or fullname.startswith('lightgbm.'):
            attempts.append(fullname)
            raise unavailable
sys.meta_path.insert(0, BlockLightGBM())
def no_network(*args, **kwargs):
    raise AssertionError('Network disabled for lazy-import fixture')
socket.socket.connect = no_network

import baselines.fd.train
fixtures = runpy.run_path(sys.argv[1])
fixtures['test_time_series_features_keep_cell_channel_and_scalar_order']()
for predict, score in [
    ('pre_error_rate_predict', 'pre_error_rate'),
    ('version_error_delta_predict', 'version_error_delta'),
]:
    fixtures['test_time_series_heuristics_preserve_ids_and_scores'](
        fixtures[predict], fixtures[score])
fixtures['test_classical_time_series_predictors_fit_validate_and_preserve_ids'](
    fixtures['logreg_predict'], {'C_grid': [0.1, 1.0]})
assert attempts == []
assert 'lightgbm' not in sys.modules

cells = fixtures['_cells']()
try:
    fixtures['lightgbm_predict'](cells, cells)
except type(unavailable) as error:
    assert error is unavailable
else:
    raise AssertionError('LightGBM must be imported when its baseline is selected')
assert attempts == ['lightgbm']
print('FD import and non-LightGBM predictions passed, LightGBM failure propagated')
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, str(Path(__file__).resolve()), error_type],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE="1"),
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "LightGBM failure propagated" in result.stdout
