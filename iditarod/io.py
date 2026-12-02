"""Local and Hugging Face Hub dataset I/O, separate from task decoding.

``data_root`` contains local task prefixes such as ``TraceRetrieval/v0.2.3``.
Parquet reads prefer manual local files, otherwise project columns directly
from the Hugging Face dataset repository without persisting raw files.
"""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import pandas as pd

from iditarod.config import (
    DEFAULT_DATA_ROOT,
    HF_DATASET_REPOS,
    TASK_PREFIXES,
)


def data_root_key(data_root: str | Path | None) -> str:
    """Scope reusable preprocessing by resolved source tree, not just released IDs.

    Different local copies may contain different data with identical version/IDs.
    Symlink and relative aliases of the same source intentionally share a cache.
    """
    root = Path(data_root) if data_root is not None else DEFAULT_DATA_ROOT
    return hashlib.sha256(str(root.expanduser().resolve()).encode()).hexdigest()[:16]


def dataset_path(
    task: str,
    *parts: str,
    data_root: str | Path | None = None,
    version: str | None = None,
) -> Path:
    """Local path under ``data_root/<Task>/v<ver>/``, without any I/O."""
    prefix = _task_prefix(task, version)
    _validate_parts(parts)
    root = (
        Path(data_root) if data_root is not None else DEFAULT_DATA_ROOT
    ).expanduser()
    path = root.joinpath(prefix, *parts)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Dataset path must stay inside data_root")
    return path


def hf_dataset_uri(
    task: str,
    *parts: str,
    revision: str | None = None,
) -> str:
    """Hugging Face Hub URI for one released Parquet object."""
    try:
        repo = HF_DATASET_REPOS[task]
    except KeyError:
        raise ValueError(
            f"Unknown public task {task!r}, expected one of {sorted(HF_DATASET_REPOS)}"
        ) from None
    _validate_parts(parts)
    base = f"hf://datasets/{repo}"
    if revision is not None:
        _validate_parts((revision,))
        base = f"{base}@{revision}"
    if not parts:
        return base
    return "/".join((base, *parts))


def read_parquet(
    task: str,
    *parts: str,
    data_root: str | Path | None = None,
    version: str | None = None,
    download: bool = True,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Read one local or Hugging Face Parquet object, without a raw disk cache.

    ``download`` permits remote reads for compatibility with task-loader options.
    When false, a missing local file raises before any filesystem/network setup.
    Column projection is passed to Arrow for both local and remote reads.
    """
    path = dataset_path(task, *parts, data_root=data_root, version=version)
    if path.is_file():
        return pd.read_parquet(path, engine="pyarrow", columns=columns)
    if not download:
        raise FileNotFoundError(path)
    uri = hf_dataset_uri(task, *parts)
    return _read_remote_parquet(uri, columns=columns)


def atomic_json_write(path: Path, data: dict) -> None:
    """Write local JSON atomically without importing private storage helpers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as output:
            json.dump(data, output, indent=2)
            output.flush()
            os.fsync(output.fileno())
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise


def _read_remote_parquet(
    uri: str,
    *,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    return pd.read_parquet(uri, engine="pyarrow", columns=columns)


def _task_prefix(task: str, version: str | None) -> str:
    try:
        prefix = TASK_PREFIXES[task]
    except KeyError:
        raise ValueError(
            f"Unknown public task {task!r}, expected one of {sorted(TASK_PREFIXES)}"
        ) from None
    if version is not None:
        _validate_parts((version,))
        prefix = f"{prefix.split('/')[0]}/v{version}"
    return prefix


def _validate_parts(parts: tuple[str, ...]) -> None:
    if any(
        not part or part in {".", ".."} or "/" in part or "\\" in part for part in parts
    ):
        raise ValueError("Dataset path components must be nonempty names, not paths")
