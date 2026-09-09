import ast
import importlib.util
import os
from pathlib import Path
import pkgutil
import subprocess
import sys

import iditarod


def test_iditarod_has_no_baseline_namespace_or_reverse_imports():
    root = Path(iditarod.__file__).resolve().parent
    assert not list(root.rglob("baselines"))
    for module in pkgutil.walk_packages(iditarod.__path__, prefix="iditarod."):
        assert "baselines" not in module.name.split("."), module.name
    for path in root.rglob("*.py"):
        package = ".".join(("iditarod", *path.relative_to(root).parts[:-1]))
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            imported = []
            if isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if node.level:
                    module = importlib.util.resolve_name("." * node.level + module, package)
                imported = [module, *(f"{module}.{alias.name}" for alias in node.names)]
            for name in imported:
                assert "baselines" not in name.split("."), (path, node.lineno, name)


def test_naive_baselines_cold_import_and_predict_without_training_stack(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    script = """
import importlib.abc
import runpy
import socket
import sys
from pathlib import Path
class BlockTraining(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        blocked = ('torch', 'lightning', 'pytorch_lightning', 'transformers', 'peft',
                   'torch_geometric', 'datasets', 'ray', 'mlflow', 'boto3', 'botocore',
                   'baselines.fd.train', 'baselines.tr.train', 'baselines.intrinsic.train')
        if any(fullname == name or fullname.startswith(name + '.') for name in blocked):
            raise AssertionError('Unexpected training dependency: ' + fullname)
sys.meta_path.insert(0, BlockTraining())
def no_network(*args, **kwargs):
    raise AssertionError('No model or network access allowed')
socket.socket.connect = no_network
root = Path(sys.argv[1])
fd = runpy.run_path(str(root / 'tests/fd/baselines/test_fd_naive.py'))
fd['test_fd_naive_preserves_priors_seed_and_eval_row_order']()
tr = runpy.run_path(str(root / 'tests/tr/test_tr_naive.py'))
tr['test_tr_random_predict_preserves_pairs_and_seed']()
tr['test_tr_serialize_traces_keeps_json_format_group_and_span_order']()
tr['test_tr_bm25_keeps_qrels_population_group_order_and_scores']()
intrinsic = runpy.run_path(str(root / 'tests/intrinsic/test_intrinsic_naive.py'))
for classes in intrinsic['TASK_CLASSES']:
    intrinsic['test_intrinsic_naive_priors_random_and_canonical_probability_order'](classes)
    for predict, feature_predict, feature in [
        ('max_duration_predict', 'max_duration_feature_predict', 'duration'),
        ('num_spans_predict', 'num_spans_feature_predict', 'spans'),
        ('num_errors_predict', 'num_errors_feature_predict', 'errors'),
    ]:
        intrinsic['test_intrinsic_scalar_naive_raw_and_aggregated_fit_parity'](
            classes, intrinsic[predict], intrinsic[feature_predict], feature)
assert not any(name.split('.')[0] in {'torch', 'lightning', 'transformers'} for name in sys.modules)
print('cold baseline predictions passed')
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, str(repo)],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(repo), PYTHONDONTWRITEBYTECODE="1"),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cold baseline predictions passed" in result.stdout
