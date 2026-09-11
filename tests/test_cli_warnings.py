"""CLI and run_utils warning policy, using fresh interpreters and real emitters."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


def run_warning_script(tmp_path, entrypoint, script):
    script += r'''
from pathlib import Path
import sys
root = Path(sys.argv[2]).resolve()
assert Path(sys.modules[sys.argv[1]].__file__).resolve().is_relative_to(root)
assert Path(sys.modules["baselines.run_utils"].__file__).resolve() == root / "baselines/run_utils.py"
if sys.argv[1] == "baselines.run_utils":
    assert "baselines.__main__" not in sys.modules
print("import origins passed:", root)
'''
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
    env.pop("CUBLAS_WORKSPACE_CONFIG", None)
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, entrypoint, str(ROOT)],
        cwd=tmp_path,
        env=env,
        capture_output=True, text=True, timeout=60,
    )
    (tmp_path / "warnings.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "warning checks passed" in result.stdout


@pytest.mark.parametrize("entrypoint", ["baselines.__main__", "baselines.run_utils"])
def test_import_filters_real_compile_time_dependency_syntax_warnings(tmp_path, entrypoint):
    run_warning_script(tmp_path, entrypoint, r'''
import importlib.abc
import os
from pathlib import Path
import socket
import sys
import sysconfig
import warnings

site = Path(sysconfig.get_path("purelib"))
sources = [site / "einops/einops.py", site / "ranx/data_structures/report.py"]
# Recompile the installed sources without touching their files/bytecode caches.
for source in sources:
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        compile(source.read_bytes(), str(source), "exec")
        assert seen, source
        assert all(w.category is SyntaxWarning and
                   str(w.message).startswith("invalid escape sequence") for w in seen)

checked = []
class CheckBeforeEagerImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "lightning":
            return
        assert "baselines.run_utils" in sys.modules
        assert getattr(warnings.showwarning, "_iditarod_mps_once", False)
        expected_workspace = ":4096:8" if sys.argv[1] == "baselines.__main__" else None
        assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == expected_workspace
        with warnings.catch_warnings(record=True) as seen:
            for source in sources:
                compile(source.read_bytes(), str(source), "exec")
            warnings.warn_explicit(
                "`isinstance(treespec, LeafSpec)` is deprecated, use "
                "`isinstance(treespec, TreeSpec) and treespec.is_leaf()` instead.",
                FutureWarning, "_pytree.py", 1,
                module="lightning.pytorch.utilities._pytree",
            )
            warnings.warn("barrier cannot select device under current context", UserWarning)
            assert not seen, seen
            # Same escape in our code/another dependency, and different syntax in
            # a filtered file, must remain visible.
            compile(r'x = "\s"', "/tmp/baselines/fixture.py", "exec")
            compile(r'x = "\s"', "/tmp/other/report.py", "exec")
            compile("x = 1 is 2", str(sources[0]), "exec")
            assert len(seen) == 3, seen
            assert all(w.category is SyntaxWarning for w in seen)
        checked.append(fullname)

sys.meta_path.insert(0, CheckBeforeEagerImports())
def no_network(*args, **kwargs):
    raise AssertionError("Unexpected network access")
socket.socket.connect = no_network
importlib.import_module(sys.argv[1])
assert checked == ["lightning"]
expected_workspace = ":4096:8" if sys.argv[1] == "baselines.__main__" else None
assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == expected_workspace
print("compile-time warning checks passed")
''')


@pytest.mark.parametrize("entrypoint", ["baselines.__main__", "baselines.run_utils"])
def test_import_filters_actual_lightning_advice_not_other_warnings_or_errors(tmp_path, entrypoint):
    run_warning_script(tmp_path, entrypoint, r'''
import importlib
import socket
import sys
import warnings
from types import SimpleNamespace

def no_network(*args, **kwargs):
    raise AssertionError("Unexpected network access")
socket.socket.connect = no_network
importlib.import_module(sys.argv[1])
import torch
from torch.utils.data import DataLoader
from lightning.fabric.utilities.exceptions import MisconfigurationException
from lightning.pytorch.trainer.connectors import data_connector
from lightning.pytorch.utilities import _pytree, data

with warnings.catch_warnings(record=True) as seen:
    _pytree._tree_flatten(1)  # Real LeafSpec FutureWarning, emitted from Lightning.
    assert data.extract_batch_size([torch.zeros(2), torch.zeros(3)]) == 2
    data_connector.suggested_max_num_workers = lambda devices: 8
    for name in ("train_dataloader", "val_dataloader", "predict_dataloader"):
        data_connector._worker_check(SimpleNamespace(num_devices=1), DataLoader([1]), name)
    warnings.warn("barrier cannot select device under current context", RuntimeWarning)
    assert not seen, seen

    warnings.warn_explicit("unrelated Lightning advice", UserWarning,
                          "data.py", 1, module="lightning.pytorch.utilities.data")
    warnings.warn_explicit("Trying to infer the `batch_size` from an ambiguous collection.",
                          UserWarning, "ours.py", 1, module="baselines.ours")
    warnings.warn_explicit("Trying to infer the `batch_size` from an ambiguous collection.",
                          RuntimeWarning, "data.py", 2,
                          module="lightning.pytorch.utilities.data")
    warnings.warn_explicit("another deprecation", FutureWarning, "_pytree.py", 1,
                          module="lightning.pytorch.utilities._pytree")
    warnings.warn("OpenMP library loading conflict", RuntimeWarning)
    warnings.warn("barrier with unrelated advice", UserWarning)
    assert len(seen) == 6, seen

try:
    data.extract_batch_size(object())
except MisconfigurationException as error:
    assert "could not infer the batch_size" in str(error)
else:
    raise AssertionError("Batch inference exceptions must propagate")
try:
    raise OSError("OpenMP library failed to load")
except OSError as error:
    assert "OpenMP" in str(error)
print("Lightning warning checks passed")
''')


@pytest.mark.parametrize("entrypoint", ["baselines.__main__", "baselines.run_utils"])
def test_import_mps_warnings_once_across_contexts_and_preserves_existing_handler(tmp_path, entrypoint):
    run_warning_script(tmp_path, entrypoint, r'''
import importlib
import io
import socket
import sys
import warnings

emitted = []
def previous(message, category, filename, lineno, file=None, line=None):
    emitted.append((message, category, filename, lineno, file, line))
warnings.showwarning = previous

def no_network(*args, **kwargs):
    raise AssertionError("Unexpected network access")
socket.socket.connect = no_network
entrypoint = importlib.import_module(sys.argv[1])
from baselines import run_utils
handler = warnings.showwarning
filter_count = len(warnings.filters)
run_utils._install_mps_warning_filter()
importlib.reload(run_utils)
importlib.reload(entrypoint)
assert warnings.showwarning is handler
assert len(warnings.filters) == filter_count
emitted.clear()

messages = [op + " does not have a deterministic implementation, but warn_only=True."
            for op in ("scatter_reduce_mps", "index_put_with_accumulate_mps")]
messages.append(messages[0] + " Distinct detail.")
for batch in range(4):
    # Lightning/Torch contexts invalidate the standard 'once' warning registry.
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        for message in messages:
            warnings.warn(message, UserWarning)
    # Reload/setup must retain the wrapper and its already-seen full messages.
    run_utils._install_mps_warning_filter()
    importlib.reload(run_utils)
    importlib.reload(entrypoint)
    assert warnings.showwarning is handler
    assert len(warnings.filters) == filter_count
assert [str(w[0]) for w in emitted] == messages

# Recording contexts intentionally collect rather than display warnings. Leave
# their capture semantics intact and resume display deduplication on exit.
with warnings.catch_warnings(record=True) as recorded:
    warnings.simplefilter("always")
    for batch in range(2):
        warnings.warn(messages[0], UserWarning)
    assert len(recorded) == 2
assert warnings.showwarning is handler
with warnings.catch_warnings():
    warnings.simplefilter("always")
    warnings.warn(messages[0], UserWarning)
assert [str(w[0]) for w in emitted] == messages

# Do not swallow the same text under another category or unrelated operations.
for batch in range(2):
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.warn(messages[0], RuntimeWarning)
        warnings.warn("other_mps does not have a deterministic implementation", UserWarning)
        warnings.warn("scatter_reduce_mps failed to load", UserWarning)
assert len(emitted) == 9

# Forward the original warning object and every argument to the existing handler.
message = UserWarning("unrelated exact forwarding")
stream = io.StringIO()
handler(message, UserWarning, "fixture.py", 17, file=stream, line="source line")
assert emitted[-1] == (message, UserWarning, "fixture.py", 17, stream, "source line")
assert emitted[-1][0] is message

# Presentation-only suppression must not downgrade warning-as-error behavior.
with warnings.catch_warnings():
    warnings.simplefilter("error")
    try:
        warnings.warn(messages[0], UserWarning)
    except UserWarning:
        pass
    else:
        raise AssertionError("Warnings configured as errors must propagate")
print("MPS warning checks passed")
''')
