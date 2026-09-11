from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from baselines.fd.data.splits import BASELINE_POST, BASELINE_PRE, NEW_POST
from iditarod.fd.data import load_instance_traces

logger = logging.getLogger(__name__)

_NS_PER_S = 1e9
_LOG_EVERY = 20  # instances between progress logs during the per-instance load loop


@dataclass
class TraceCells:
    """Version-contrast trace-set cells for a set of instances, row-aligned. Holds only the kept
    namespaced (``"{instance_id}/{trace_id}"``) trace ids per cell, not the spans - those are
    reloaded on demand via :func:`iter_instance_spans` so the build never pools the whole dataset.
    """

    instance_ids: list[str]
    labels: np.ndarray
    present: np.ndarray
    cell_tids: list[dict[str, list[str]]]
    cell_names: tuple[str, ...]


def assign_cells(traces: pd.DataFrame, service: str, target_version: str, t0: float) -> dict[str, str | None]:
    """``post`` iff the trace's earliest span starts at/after T0 (per-trace ``min(start_time)`` in ns
    vs ``t0`` in s), ``new`` iff any deployed-service span runs ``target_version``. Returns ``None``
    for the non-existent ``new_pre`` case and omits traces with no deployed-service span."""
    min_start_s = traces.groupby("trace_id")["start_time"].min() / _NS_PER_S
    dep = traces[traces["service"] == service]
    is_new = dep.groupby("trace_id")["version"].apply(lambda v: bool((v == target_version).any()))

    out: dict[str, str | None] = {}
    for tid, start_s in min_start_s.items():
        if tid not in is_new.index:
            continue  # no deployed-service span -> can't place on the version axis
        post = bool(start_s >= t0)
        new = bool(is_new[tid])
        if new and not post:
            out[tid] = None  # new_pre never exists
        elif new:
            out[tid] = NEW_POST
        elif post:
            out[tid] = BASELINE_POST
        else:
            out[tid] = BASELINE_PRE
    return out


def build_trace_cells(
    labels_df: pd.DataFrame,
    subtask: str,
    version: str | None,
    cell_names: tuple[str, ...],
    cap: int | None = None,
    rng: np.random.Generator | None = None,
    *,
    data_root: str | Path | None = None,
    download: bool = True,
) -> TraceCells:
    """Assign every labelled instance's traces to version-contrast cells (metadata only), capping to
    ``cap`` per active cell (``None`` = all). Records only the kept namespaced ids, so this pass
    never pools the whole dataset. Spans are reloaded on demand by :func:`iter_instance_spans`."""
    instance_ids = labels_df["instance_id"].tolist()
    n = len(instance_ids)
    labels = labels_df["label"].astype(int).to_numpy()
    present = np.zeros((n, len(cell_names)), dtype=bool)
    cell_tids: list[dict[str, list[str]]] = [{c: [] for c in cell_names} for _ in range(n)]
    n_kept = 0
    t_start = time.monotonic()
    logger.info("build_trace_cells: assigning cells for %d instances (%s)...", n, subtask)

    for i, (_, row) in enumerate(labels_df.iterrows()):
        iid = row["instance_id"]
        traces = load_instance_traces(subtask, iid, version, data_root=data_root, download=download)
        traces["trace_id"] = iid + "/" + traces["trace_id"].astype(str)

        # trace_id was namespaced on the line above, so assign_cells returns namespaced ids.
        tid2cell = assign_cells(traces, row["service"], row["target_version"], float(row["t0"]))
        for c in cell_names:
            members = [t for t, cell in tid2cell.items() if cell == c]
            members = _sample(members, cap, rng)
            if members:
                cell_tids[i][c] = members
                present[i, cell_names.index(c)] = True
                n_kept += len(members)

        if (i + 1) % _LOG_EVERY == 0 or (i + 1) == n:
            logger.info(
                "build_trace_cells: %d/%d instances, %d traces kept (%.0fs elapsed)",
                i + 1, n, n_kept, time.monotonic() - t_start,
            )

    return TraceCells(
        instance_ids=instance_ids,
        labels=labels,
        present=present,
        cell_tids=cell_tids,
        cell_names=cell_names,
    )


def iter_instance_spans(
    subtask: str,
    version: str | None,
    cells: TraceCells,
    columns: list[str] | None = None,
    log_label: str | None = None,
    *,
    data_root: str | Path | None = None,
    download: bool = True,
) -> Iterator[pd.DataFrame]:
    """Reload each instance's KEPT spans one at a time (bounded RAM), skipping instances with no
    kept traces. Each pass uses a manual local file if available, otherwise reads the selected
    instance remotely without creating a raw cache (or raises if download=False).
    ``columns`` enables parquet projection, which the fit pass uses to read feature columns only."""
    total = len(cells.instance_ids)
    t_start = time.monotonic()
    for i, (iid, kept) in enumerate(zip(cells.instance_ids, cells.cell_tids)):
        keep_tids = {tid for tids in kept.values() for tid in tids}
        if keep_tids:
            traces = load_instance_traces(subtask, iid, version, columns=columns, data_root=data_root, download=download)
            traces["trace_id"] = iid + "/" + traces["trace_id"].astype(str)
            yield traces[traces["trace_id"].isin(keep_tids)]
        if log_label and ((i + 1) % _LOG_EVERY == 0 or (i + 1) == total):
            logger.info("%s: %d/%d instances (%.0fs elapsed)", log_label, i + 1, total, time.monotonic() - t_start)


# =============================================================================
# Internal
# =============================================================================


def _sample(items: list[str], cap: int | None, rng: np.random.Generator | None) -> list[str]:
    """Up to ``cap`` items, randomly sampled without replacement (``None`` = all)."""
    if cap is None or len(items) <= cap:
        return items
    rng = rng or np.random.default_rng()
    idx = rng.choice(len(items), size=cap, replace=False)
    return [items[j] for j in idx]

