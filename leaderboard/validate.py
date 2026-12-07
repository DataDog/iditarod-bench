"""Offline validator and terminal previewer for Iditarod Leaderboard entries.

Usage:
    python leaderboard/validate.py leaderboard/encoders/<my-encoder>
    python leaderboard/validate.py leaderboard
"""

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

OFFICIAL_SEEDS: tuple[int, ...] = (13, 75, 142, 271, 404)
SLUG_PATTERN = re.compile(r"^[a-z0-9]+(?:[-_][a-z0-9]+)*$")

ENCODER_INPUT_FORMATS: tuple[str, ...] = ("Text", "DAG", "Graph", "Set", "Call-path")
INTRINSIC_SOURCES: tuple[str, ...] = ("datadog", "uber")
FD_TRACKS: tuple[str, ...] = ("trace_time_series", "trace_only")
FD_SUBTASKS: tuple[str, ...] = ("FD-30s", "FD-1m", "FD-5m", "FD-10m")

TASK_CSV_FILES: tuple[str, ...] = ("ep.csv", "lb.csv", "tr.csv", "fd.csv")
CANONICAL_OVERALL_UNITS: tuple[str, ...] = (
    "ep",
    "lb",
    "tr_b1",
    "fd_trace_time_series",
)

ENCODER_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "input_format",
        "subfamily",
        "pretrained",
        "params_count",
        "output_dim",
        "url",
        "config_summary",
        "deterministic",
    }
)
ENCODER_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "input_format",
        "subfamily",
        "pretrained",
        "params_count",
        "output_dim",
        "url",
    }
)
BASELINE_ALLOWED_KEYS: frozenset[str] = frozenset(
    {"name", "url", "config_summary", "deterministic"}
)
BASELINE_REQUIRED_KEYS: frozenset[str] = frozenset({"name", "url"})

EP_METRICS: tuple[str, ...] = (
    "accuracy_macro",
    "accuracy_micro",
    "f1_macro",
    "f1_micro",
    "recall_macro",
    "recall_micro",
    "precision_macro",
    "precision_micro",
    "auroc_macro",
    "auroc_micro",
    "auprc_macro",
    "auprc_micro",
)
EP_COLUMNS: tuple[str, ...] = ("train_source", "seed", "source", "n", *EP_METRICS)

LB_METRICS: tuple[str, ...] = (
    "auprc",
    "auroc",
    "precision",
    "recall",
    "f1",
    "accuracy",
    "balanced_accuracy",
)
LB_COLUMNS: tuple[str, ...] = ("train_source", "seed", "source", "n", *LB_METRICS)

TR_GRADED_METRICS: tuple[str, ...] = ("ndcg@5", "ndcg@10", "ndcg@20", "ndcg")
TR_BINARY_METRICS: tuple[str, ...] = (
    "precision@5",
    "precision@10",
    "precision@20",
    "recall@5",
    "recall@10",
    "recall@20",
    "mrr@5",
    "mrr@10",
    "mrr@20",
    "mrr",
    "map@5",
    "map@10",
    "map@20",
    "map",
)
TR_METRICS: tuple[str, ...] = (*TR_GRADED_METRICS, *TR_BINARY_METRICS)
TR_COLUMNS: tuple[str, ...] = (
    "B",
    "seed",
    "taxonomy",
    "n_queries",
    "n_binary_queries",
    *TR_METRICS,
)
TR_SUBTAXONOMIES: tuple[str, ...] = (
    "single-span",
    "logical",
    "structural",
    "hybrid",
    "trace-level",
)
TR_ALL_TAXONOMIES: tuple[str, ...] = ("All", *TR_SUBTAXONOMIES)

FD_METRICS: tuple[str, ...] = (
    "auprc",
    "auroc",
    "accuracy",
    "precision",
    "recall",
    "f1",
)
FD_COLUMNS: tuple[str, ...] = (
    "track",
    "subtask",
    "seed",
    "n",
    "n_pos",
    "threshold",
    *FD_METRICS,
)

EP_EXPECTED_COUNTS: dict[str, int] = {"datadog": 4000, "uber": 3800, "all": 7800}
LB_EXPECTED_COUNTS: dict[str, int] = {"datadog": 1947, "uber": 1204, "all": 3151}
TR_EXPECTED_COUNTS: dict[int, dict[str, tuple[int, int]]] = {
    1: {
        "All": (597, 292),
        "single-span": (273, 145),
        "logical": (163, 61),
        "structural": (82, 33),
        "hybrid": (38, 19),
        "trace-level": (41, 34),
    },
    3: {
        "All": (167, 128),
        "single-span": (44, 34),
        "logical": (38, 26),
        "structural": (31, 22),
        "hybrid": (23, 18),
        "trace-level": (31, 28),
    },
}
FD_EXPECTED_COUNTS: tuple[int, int] = (227, 36)


@dataclass(frozen=True)
class ValidatedEntry:
    """Validated encoder or baseline directory under ``leaderboard/``."""

    directory: Path
    slug: str
    role: str
    metadata: dict[str, Any]
    tables: dict[str, pd.DataFrame]
    covered_units: tuple[str, ...]

    @property
    def overall_eligible(self) -> bool:
        return self.role == "encoder" and all(
            unit in self.covered_units for unit in CANONICAL_OVERALL_UNITS
        )


def validate_target(
    target: str | Path,
    *,
    enforce_official_counts: bool = True,
) -> list[ValidatedEntry]:
    """Validate either a single entry folder or the ``leaderboard/`` root directory."""
    path = Path(target)
    if not path.is_dir():
        raise ValueError(f"Path does not exist or is not a directory: {path}")

    if (path / "metadata.yaml").is_file():
        role = "baseline" if path.resolve().parent.name == "baselines" else "encoder"
        return [
            validate_entry_dir(
                path, role=role, enforce_official_counts=enforce_official_counts
            )
        ]

    if path.name in ("encoders", "baselines"):
        role = "baseline" if path.name == "baselines" else "encoder"
        entries = _validate_group_dir(
            path, role=role, enforce_official_counts=enforce_official_counts
        )
        _check_unique_entries(entries)
        return entries

    encoders_dir = path / "encoders"
    baselines_dir = path / "baselines"
    if not encoders_dir.is_dir() and not baselines_dir.is_dir():
        raise ValueError(
            f"Missing metadata.yaml in {path} (expected an entry folder or the leaderboard/ root)"
        )

    entries = []
    if encoders_dir.is_dir():
        entries.extend(
            _validate_group_dir(
                encoders_dir,
                role="encoder",
                enforce_official_counts=enforce_official_counts,
            )
        )
    if baselines_dir.is_dir():
        entries.extend(
            _validate_group_dir(
                baselines_dir,
                role="baseline",
                enforce_official_counts=enforce_official_counts,
            )
        )
    if not entries:
        raise ValueError(f"No entries found under {path}")
    _check_unique_entries(entries)
    return entries


def validate_entry_dir(
    entry_dir: str | Path,
    *,
    role: str = "encoder",
    enforce_official_counts: bool = True,
) -> ValidatedEntry:
    """Validate ``metadata.yaml`` and per-task CSVs inside a single entry folder."""
    if role not in ("encoder", "baseline"):
        raise ValueError(f"Unknown entry role {role!r}")

    folder = Path(entry_dir)
    slug = folder.name
    if not SLUG_PATTERN.match(slug):
        raise ValueError(
            f"Invalid folder name {slug!r}: use lowercase ASCII letters, digits, '-' or '_'"
        )

    meta_path = folder / "metadata.yaml"
    if not meta_path.is_file():
        raise ValueError(f"Missing metadata.yaml in {folder}")

    allowed_files = {"metadata.yaml", *TASK_CSV_FILES}
    present_names = {p.name for p in folder.iterdir()}
    unexpected = sorted(present_names - allowed_files)
    if unexpected:
        raise ValueError(
            f"Unexpected file(s) {unexpected} in {folder}: "
            f"only metadata.yaml and {list(TASK_CSV_FILES)} are allowed"
        )
    for child in folder.iterdir():
        if not child.is_file():
            raise ValueError(f"Unexpected directory or non-file {child} in {folder}")

    raw_meta = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
    if not isinstance(raw_meta, dict):
        raise ValueError(f"{meta_path} must contain a YAML mapping")
    metadata = _validate_metadata(raw_meta, role=role, meta_path=meta_path)
    deterministic = bool(metadata["deterministic"])

    tables: dict[str, pd.DataFrame] = {}
    units: list[str] = []

    if (folder / "ep.csv").is_file():
        ep_df = _read_and_validate_intrinsic_csv(
            folder / "ep.csv",
            task="ep",
            deterministic=deterministic,
            enforce_official_counts=enforce_official_counts,
        )
        tables["ep"] = ep_df
        units.append("ep")

    if (folder / "lb.csv").is_file():
        lb_df = _read_and_validate_intrinsic_csv(
            folder / "lb.csv",
            task="lb",
            deterministic=deterministic,
            enforce_official_counts=enforce_official_counts,
        )
        tables["lb"] = lb_df
        units.append("lb")

    if (folder / "tr.csv").is_file():
        tr_df, budgets = _read_and_validate_tr_csv(
            folder / "tr.csv",
            deterministic=deterministic,
            enforce_official_counts=enforce_official_counts,
        )
        tables["tr"] = tr_df
        for b in budgets:
            units.append(f"tr_b{b}")

    if (folder / "fd.csv").is_file():
        fd_df, tracks = _read_and_validate_fd_csv(
            folder / "fd.csv",
            deterministic=deterministic,
            enforce_official_counts=enforce_official_counts,
        )
        tables["fd"] = fd_df
        for trk in tracks:
            units.append(f"fd_{trk}")

    if not tables:
        raise ValueError(
            f"Entry {folder} must include at least one task file from {list(TASK_CSV_FILES)}"
        )

    return ValidatedEntry(
        directory=folder,
        slug=slug,
        role=role,
        metadata=metadata,
        tables=tables,
        covered_units=tuple(units),
    )


def format_entry_preview(entry: ValidatedEntry) -> str:
    """Format a concise terminal preview of a validated entry's Leaderboard scores."""
    meta = entry.metadata
    lines = [f"Entry: {meta['name']} ({entry.slug})"]
    if entry.role == "encoder":
        lines.append(
            f"  Category:        Encoder | Format: {meta['input_format']} | Regime: {meta['training_regime']}"
        )
        lines.append(
            f"  Parameters:      {meta['params_label']} ({meta['params_count']:,}) | Output dim: {meta['output_dim']}"
        )
    else:
        lines.append("  Category:        Task baseline")
    lines.append(f"  Covered units:   {', '.join(entry.covered_units)}")
    lines.append(
        f"  Overall tab:     {'Eligible (covers all 4 canonical encoder units)' if entry.overall_eligible else 'Task tabs only'}"
    )
    lines.append("")

    if "ep" in entry.tables:
        ep_df = entry.tables["ep"]
        sub = ep_df[ep_df["source"].isin(INTRINSIC_SOURCES)]
        pair_means = sub.groupby(["train_source", "source"])["auprc_macro"].mean()
        f1_per_seed = sub.groupby("seed")["f1_macro"].mean().to_numpy(dtype=float)
        f1_m, f1_s = _mean_std(f1_per_seed)
        lines.append(
            f"  {'EP':<16s} 4-Pair Mean Macro AUPRC = {float(pair_means.mean()):.3f} | "
            f"Macro F1 = {f1_m:.3f} +/- {f1_s:.3f}"
        )

    if "lb" in entry.tables:
        lb_df = entry.tables["lb"]
        sub = lb_df[lb_df["source"].isin(INTRINSIC_SOURCES)]
        pair_means = sub.groupby(["train_source", "source"])["auprc"].mean()
        f1_per_seed = sub.groupby("seed")["f1"].mean().to_numpy(dtype=float)
        f1_m, f1_s = _mean_std(f1_per_seed)
        lines.append(
            f"  {'LB':<16s} 4-Pair Mean AUPRC       = {float(pair_means.mean()):.3f} | "
            f"F1       = {f1_m:.3f} +/- {f1_s:.3f}"
        )

    if "tr" in entry.tables:
        tr_df = entry.tables["tr"]
        for budget in sorted(tr_df["B"].unique().tolist()):
            b_df = tr_df[tr_df["B"] == budget]
            micro_vals = b_df[b_df["taxonomy"] == "All"]["map@10"].to_numpy(dtype=float)
            grouped_macros = _tr_grouped_macro_per_seed(b_df, metric="map@10")
            mac_m, mac_s = _mean_std(grouped_macros)
            mic_m, mic_s = _mean_std(micro_vals)
            label_tr = f"TR (B={budget})"
            lines.append(
                f"  {label_tr:<16s} Coarse Macro MAP@10     = {mac_m:.3f} +/- {mac_s:.3f} | "
                f"Micro MAP@10 = {mic_m:.3f} +/- {mic_s:.3f}"
            )

    if "fd" in entry.tables:
        fd_df = entry.tables["fd"]
        for track, label_fd in (
            ("trace_time_series", "FD (Trace+TS)"),
            ("trace_only", "FD (Trace-only)"),
        ):
            t_df = fd_df[fd_df["track"] == track]
            if t_df.empty:
                continue
            win_means = t_df.groupby("subtask")["auprc"].mean()
            f1_per_seed = t_df.groupby("seed")["f1"].mean().to_numpy(dtype=float)
            f1_m, f1_s = _mean_std(f1_per_seed)
            lines.append(
                f"  {label_fd:<16s} 4-Window Mean AUPRC     = {float(win_means.mean()):.3f} | "
                f"F1       = {f1_m:.3f} +/- {f1_s:.3f}"
            )

    width = max(len(line) for line in lines if line) + 2
    border = "=" * width
    return "\n".join(["", border, *lines, border])


def check_pr_changed_files(changed_files: Sequence[str], *, is_fork: bool) -> list[str]:
    """Classify PR diff paths and enforce single-encoder folder scope on fork PRs."""
    encoder_slugs: set[str] = set()
    non_encoder_files: list[str] = []
    for rel in changed_files:
        parts = Path(rel).parts
        if len(parts) == 4 and parts[0] == "leaderboard" and parts[1] == "encoders":
            encoder_slugs.add(parts[2])
        else:
            non_encoder_files.append(rel)

    if is_fork:
        if non_encoder_files:
            raise ValueError(
                "External leaderboard PRs may only modify files under "
                f"leaderboard/encoders/<slug>/, found: {non_encoder_files}"
            )
        if len(encoder_slugs) != 1:
            raise ValueError(
                "External leaderboard PRs must add or update exactly one encoder folder, "
                f"found: {sorted(encoder_slugs)}"
            )
    return sorted(encoder_slugs)


def format_params_label(params_count: int, *, role: str) -> str:
    """Format an integer backbone parameter count into the canonical Leaderboard label."""
    if role == "baseline":
        return "-"
    if params_count == 0:
        return "0"
    if params_count >= 1_000_000_000:
        val = params_count / 1_000_000_000
        return f"{int(val)}B" if val.is_integer() else f"{val:.2f}B"
    if params_count >= 500_000:
        val = params_count / 1_000_000
        if val >= 100 and val.is_integer():
            return f"{int(val)}M"
        if val >= 10:
            return f"{val:.1f}M"
        return f"{val:.2f}M"
    if params_count >= 1_000:
        val = params_count / 1_000
        return f"{val:.1f}K"
    return str(params_count)


# =============================================================================
# Internal validation helpers
# =============================================================================


def _validate_group_dir(
    group_dir: Path, *, role: str, enforce_official_counts: bool
) -> list[ValidatedEntry]:
    folders = sorted(
        p for p in group_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    for stray in group_dir.iterdir():
        if stray.is_file() and not stray.name.startswith("."):
            raise ValueError(f"Unexpected file {stray} inside {group_dir}")
    return [
        validate_entry_dir(
            folder, role=role, enforce_official_counts=enforce_official_counts
        )
        for folder in folders
    ]


def _check_unique_entries(entries: Sequence[ValidatedEntry]) -> None:
    seen_slugs: set[str] = set()
    seen_names: set[str] = set()
    for item in entries:
        model_name = str(item.metadata["name"])
        if item.slug in seen_slugs:
            raise ValueError(f"Duplicate entry slug {item.slug!r}")
        if model_name in seen_names:
            raise ValueError(f"Duplicate model display name {model_name!r}")
        seen_slugs.add(item.slug)
        seen_names.add(model_name)


def _validate_metadata(
    raw: Mapping[str, Any], *, role: str, meta_path: Path
) -> dict[str, Any]:
    allowed = ENCODER_ALLOWED_KEYS if role == "encoder" else BASELINE_ALLOWED_KEYS
    required = ENCODER_REQUIRED_KEYS if role == "encoder" else BASELINE_REQUIRED_KEYS

    unknown_keys = sorted(set(raw) - allowed)
    if unknown_keys:
        raise ValueError(
            f"Unknown field(s) {unknown_keys} in {meta_path}: allowed fields are {sorted(allowed)}"
        )
    missing_keys = sorted(required - set(raw))
    if missing_keys:
        raise ValueError(f"Missing required field(s) {missing_keys} in {meta_path}")

    name = _require_non_empty_str(raw.get("name"), field="name", meta_path=meta_path)
    if len(name) > 48:
        raise ValueError(f"Field 'name' in {meta_path} must be at most 48 characters")

    url = _require_non_empty_str(raw.get("url"), field="url", meta_path=meta_path)
    if not (url.startswith("https://") or url.startswith("http://")):
        raise ValueError(
            f"Field 'url' in {meta_path} must start with 'https://' or 'http://'"
        )

    raw_summary = raw.get("config_summary")
    if raw_summary is None:
        config_summary = ""
    elif isinstance(raw_summary, str):
        config_summary = raw_summary.strip()
    else:
        raise ValueError(f"Field 'config_summary' in {meta_path} must be a string")

    raw_det = raw.get("deterministic", False)
    if not isinstance(raw_det, bool):
        raise ValueError(f"Field 'deterministic' in {meta_path} must be a boolean")

    if role == "baseline":
        return {
            "name": name,
            "role": "baseline",
            "input_format": "Baseline",
            "subfamily": "Task Baseline",
            "pretrained": None,
            "training_regime": "Task baseline",
            "params_count": 0,
            "params_label": "-",
            "output_dim": 0,
            "url": url,
            "config_summary": config_summary,
            "deterministic": raw_det,
        }

    input_format = _require_non_empty_str(
        raw.get("input_format"), field="input_format", meta_path=meta_path
    )
    if input_format not in ENCODER_INPUT_FORMATS:
        raise ValueError(
            f"Invalid input_format {input_format!r} in {meta_path}, "
            f"expected one of {list(ENCODER_INPUT_FORMATS)}"
        )

    subfamily = _require_non_empty_str(
        raw.get("subfamily"), field="subfamily", meta_path=meta_path
    )

    pretrained = raw.get("pretrained")
    if not isinstance(pretrained, bool):
        raise ValueError(
            f"Field 'pretrained' in {meta_path} must be boolean (true or false)"
        )

    params_count = _require_non_neg_int(
        raw.get("params_count"), field="params_count", meta_path=meta_path
    )
    output_dim = _require_non_neg_int(
        raw.get("output_dim"), field="output_dim", meta_path=meta_path
    )

    return {
        "name": name,
        "role": "encoder",
        "input_format": input_format,
        "subfamily": subfamily,
        "pretrained": pretrained,
        "training_regime": "Pretrained" if pretrained else "Not pretrained",
        "params_count": params_count,
        "params_label": format_params_label(params_count, role="encoder"),
        "output_dim": output_dim,
        "url": url,
        "config_summary": config_summary,
        "deterministic": raw_det,
    }


def _read_and_validate_intrinsic_csv(
    csv_path: Path,
    *,
    task: str,
    deterministic: bool,
    enforce_official_counts: bool,
) -> pd.DataFrame:
    expected_cols = EP_COLUMNS if task == "ep" else LB_COLUMNS
    metric_cols = list(EP_METRICS if task == "ep" else LB_METRICS)
    expected_counts = EP_EXPECTED_COUNTS if task == "ep" else LB_EXPECTED_COUNTS
    acc_key = "accuracy_micro" if task == "ep" else "accuracy"

    df = pd.read_csv(csv_path, keep_default_na=False)
    if tuple(df.columns) != expected_cols:
        raise ValueError(
            f"{csv_path} columns {list(df.columns)} do not match expected {list(expected_cols)}"
        )
    df["train_source"] = df["train_source"].astype(str)
    df["source"] = df["source"].astype(str)
    df["seed"] = _parse_int_col(df["seed"], col="seed", csv_path=csv_path)
    df["n"] = _parse_int_col(df["n"], col="n", csv_path=csv_path)
    for m in metric_cols:
        df[m] = _parse_float_col(df[m], col=m, csv_path=csv_path, unit_interval=True)

    if df.duplicated(subset=["train_source", "seed", "source"]).any():
        raise ValueError(
            f"{csv_path} contains duplicate (train_source, seed, source) rows"
        )
    if set(df["train_source"]) != set(INTRINSIC_SOURCES):
        raise ValueError(
            f"{csv_path} must include both train_source values {list(INTRINSIC_SOURCES)}"
        )

    for train_src in INTRINSIC_SOURCES:
        src_df = df[df["train_source"] == train_src]
        _check_official_seeds(src_df["seed"], context=f"{csv_path} ({train_src})")
        for seed in OFFICIAL_SEEDS:
            s_df = src_df[src_df["seed"] == seed].set_index("source")
            if set(s_df.index) != {"datadog", "uber", "all"}:
                raise ValueError(
                    f"{csv_path} ({train_src}, seed={seed}) must have source rows datadog, uber, all"
                )
            for grp in ("datadog", "uber", "all"):
                got_n = int(s_df.loc[grp, "n"])
                if enforce_official_counts and got_n != expected_counts[grp]:
                    raise ValueError(
                        f"{csv_path} ({train_src}, seed={seed}, {grp}) has n={got_n}, "
                        f"expected {expected_counts[grp]}"
                    )
            n_dd = int(s_df.loc["datadog", "n"])
            n_ub = int(s_df.loc["uber", "n"])
            n_all = int(s_df.loc["all", "n"])
            if n_dd + n_ub != n_all:
                raise ValueError(
                    f"{csv_path} ({train_src}, seed={seed}) n mismatch: {n_dd} + {n_ub} != {n_all}"
                )
            expected_acc = (
                n_dd * float(s_df.loc["datadog", acc_key])
                + n_ub * float(s_df.loc["uber", acc_key])
            ) / n_all
            got_acc = float(s_df.loc["all", acc_key])
            if abs(got_acc - expected_acc) > 1e-4:
                raise ValueError(
                    f"{csv_path} ({train_src}, seed={seed}) failed pooled {acc_key} checksum: "
                    f"all={got_acc:.6f} vs weighted={expected_acc:.6f}"
                )

    if deterministic:
        _check_zero_seed_spread(
            df,
            group_cols=["train_source", "source"],
            metric_cols=metric_cols,
            csv_path=csv_path,
        )
    return df


def _read_and_validate_tr_csv(
    csv_path: Path,
    *,
    deterministic: bool,
    enforce_official_counts: bool,
) -> tuple[pd.DataFrame, list[int]]:
    df = pd.read_csv(csv_path, keep_default_na=False)
    if tuple(df.columns) != TR_COLUMNS:
        raise ValueError(
            f"{csv_path} columns {list(df.columns)} do not match expected {list(TR_COLUMNS)}"
        )
    df["B"] = _parse_int_col(df["B"], col="B", csv_path=csv_path)
    df["seed"] = _parse_int_col(df["seed"], col="seed", csv_path=csv_path)
    df["taxonomy"] = df["taxonomy"].astype(str).str.strip()
    df["n_queries"] = _parse_int_col(
        df["n_queries"], col="n_queries", csv_path=csv_path
    )
    df["n_binary_queries"] = _parse_int_col(
        df["n_binary_queries"], col="n_binary_queries", csv_path=csv_path
    )
    for m in TR_METRICS:
        df[m] = _parse_float_col(df[m], col=m, csv_path=csv_path, unit_interval=True)

    if df.duplicated(subset=["B", "seed", "taxonomy"]).any():
        raise ValueError(f"{csv_path} contains duplicate (B, seed, taxonomy) rows")

    budgets = sorted(set(df["B"].tolist()))
    if not budgets or not set(budgets).issubset({1, 3}):
        raise ValueError(
            f"{csv_path} B column must be a non-empty subset of [1, 3], got {budgets}"
        )

    for budget in budgets:
        b_df = df[df["B"] == budget]
        _check_official_seeds(b_df["seed"], context=f"{csv_path} (B={budget})")
        for seed in OFFICIAL_SEEDS:
            s_df = b_df[b_df["seed"] == seed].set_index("taxonomy")
            if set(s_df.index) != set(TR_ALL_TAXONOMIES):
                raise ValueError(
                    f"{csv_path} (B={budget}, seed={seed}) must have taxonomy rows "
                    f"{list(TR_ALL_TAXONOMIES)}, got {sorted(set(s_df.index))}"
                )
            for tax in TR_ALL_TAXONOMIES:
                got_pair = (
                    int(s_df.loc[tax, "n_queries"]),
                    int(s_df.loc[tax, "n_binary_queries"]),
                )
                if (
                    enforce_official_counts
                    and got_pair != TR_EXPECTED_COUNTS[budget][tax]
                ):
                    raise ValueError(
                        f"{csv_path} (B={budget}, seed={seed}, {tax}) has counts {got_pair}, "
                        f"expected {TR_EXPECTED_COUNTS[budget][tax]}"
                    )

            sum_nq = sum(int(s_df.loc[t, "n_queries"]) for t in TR_SUBTAXONOMIES)
            sum_nb = sum(int(s_df.loc[t, "n_binary_queries"]) for t in TR_SUBTAXONOMIES)
            if sum_nq != int(s_df.loc["All", "n_queries"]):
                raise ValueError(
                    f"{csv_path} (B={budget}, seed={seed}) n_queries sum != All"
                )
            if sum_nb != int(s_df.loc["All", "n_binary_queries"]):
                raise ValueError(
                    f"{csv_path} (B={budget}, seed={seed}) n_binary_queries sum != All"
                )

            for metric in TR_METRICS:
                w_col = (
                    "n_queries" if metric in TR_GRADED_METRICS else "n_binary_queries"
                )
                total_w = int(s_df.loc["All", w_col])
                if total_w > 0:
                    weighted = (
                        sum(
                            float(s_df.loc[t, metric]) * int(s_df.loc[t, w_col])
                            for t in TR_SUBTAXONOMIES
                        )
                        / total_w
                    )
                    got_all = float(s_df.loc["All", metric])
                    if abs(got_all - weighted) > 1e-4:
                        raise ValueError(
                            f"{csv_path} (B={budget}, seed={seed}, {metric}) failed All weighted-mean checksum: "
                            f"All={got_all:.6f} vs weighted={weighted:.6f}"
                        )

    if deterministic:
        _check_zero_seed_spread(
            df,
            group_cols=["B", "taxonomy"],
            metric_cols=list(TR_METRICS),
            csv_path=csv_path,
        )
    return df, budgets


def _read_and_validate_fd_csv(
    csv_path: Path,
    *,
    deterministic: bool,
    enforce_official_counts: bool,
) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(csv_path, keep_default_na=False)
    if tuple(df.columns) != FD_COLUMNS:
        raise ValueError(
            f"{csv_path} columns {list(df.columns)} do not match expected {list(FD_COLUMNS)}"
        )
    df["track"] = df["track"].astype(str)
    df["subtask"] = df["subtask"].astype(str)
    df["seed"] = _parse_int_col(df["seed"], col="seed", csv_path=csv_path)
    df["n"] = _parse_int_col(df["n"], col="n", csv_path=csv_path)
    df["n_pos"] = _parse_int_col(df["n_pos"], col="n_pos", csv_path=csv_path)
    df["threshold"] = _parse_float_col(
        df["threshold"], col="threshold", csv_path=csv_path, unit_interval=False
    )
    for m in FD_METRICS:
        df[m] = _parse_float_col(df[m], col=m, csv_path=csv_path, unit_interval=True)

    if df.duplicated(subset=["track", "subtask", "seed"]).any():
        raise ValueError(f"{csv_path} contains duplicate (track, subtask, seed) rows")

    present_tracks = [t for t in FD_TRACKS if t in set(df["track"])]
    unknown_tracks = set(df["track"]) - set(FD_TRACKS)
    if unknown_tracks or not present_tracks:
        raise ValueError(
            f"{csv_path} track column must be a non-empty subset of {list(FD_TRACKS)}"
        )

    for track in present_tracks:
        t_df = df[df["track"] == track]
        if set(t_df["subtask"]) != set(FD_SUBTASKS):
            raise ValueError(
                f"{csv_path} (track={track}) must cover all 4 subtasks {list(FD_SUBTASKS)}"
            )
        for subtask in FD_SUBTASKS:
            w_df = t_df[t_df["subtask"] == subtask]
            _check_official_seeds(
                w_df["seed"], context=f"{csv_path} ({track}, {subtask})"
            )
            for _, row in w_df.iterrows():
                got_counts = (int(row["n"]), int(row["n_pos"]))
                if enforce_official_counts and got_counts != FD_EXPECTED_COUNTS:
                    raise ValueError(
                        f"{csv_path} ({track}, {subtask}, seed={int(row['seed'])}) has "
                        f"(n, n_pos)={got_counts}, expected {FD_EXPECTED_COUNTS}"
                    )
                prec = float(row["precision"])
                rec = float(row["recall"])
                f1 = float(row["f1"])
                exp_f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
                if abs(f1 - exp_f1) > 1e-4:
                    raise ValueError(
                        f"{csv_path} ({track}, {subtask}, seed={int(row['seed'])}) failed F1 checksum: "
                        f"f1={f1:.6f} vs 2*P*R/(P+R)={exp_f1:.6f}"
                    )

    if deterministic:
        _check_zero_seed_spread(
            df,
            group_cols=["track", "subtask"],
            metric_cols=list(FD_METRICS),
            csv_path=csv_path,
        )
    return df, present_tracks


def _tr_grouped_macro_per_seed(b_df: pd.DataFrame, *, metric: str) -> np.ndarray:
    w_col = "n_queries" if metric in TR_GRADED_METRICS else "n_binary_queries"
    out = []
    for seed in OFFICIAL_SEEDS:
        s_df = b_df[b_df["seed"] == seed].set_index("taxonomy")
        w_ss = int(s_df.loc["single-span", w_col])
        w_lg = int(s_df.loc["logical", w_col])
        ns = (
            float(s_df.loc["single-span", metric]) * w_ss
            + float(s_df.loc["logical", metric]) * w_lg
        ) / (w_ss + w_lg)
        w_st = int(s_df.loc["structural", w_col])
        w_hy = int(s_df.loc["hybrid", w_col])
        st = (
            float(s_df.loc["structural", metric]) * w_st
            + float(s_df.loc["hybrid", metric]) * w_hy
        ) / (w_st + w_hy)
        tl = float(s_df.loc["trace-level", metric])
        out.append((ns + st + tl) / 3.0)
    return np.asarray(out, dtype=float)


def _check_official_seeds(seed_series: pd.Series, *, context: str) -> None:
    got = tuple(sorted(set(seed_series.tolist())))
    if got != OFFICIAL_SEEDS:
        raise ValueError(
            f"{context} must cover all 5 official seeds {list(OFFICIAL_SEEDS)}, got {list(got)}"
        )


def _check_zero_seed_spread(
    df: pd.DataFrame,
    *,
    group_cols: list[str],
    metric_cols: list[str],
    csv_path: Path,
) -> None:
    spread = df.groupby(group_cols)[metric_cols].std(ddof=1).fillna(0.0)
    if (spread.to_numpy(dtype=float) > 1e-9).any():
        raise ValueError(
            f"{csv_path} belongs to a deterministic=true entry, so all 5 seeds must match identically"
        )


def _parse_int_col(series: pd.Series, *, col: str, csv_path: Path) -> pd.Series:
    try:
        vals = series.astype(int)
    except ValueError as err:
        raise ValueError(f"Column {col!r} in {csv_path} must contain integers") from err
    if (vals.astype(str) != series.astype(str).str.strip()).any():
        raise ValueError(f"Column {col!r} in {csv_path} must contain exact integers")
    return vals


def _parse_float_col(
    series: pd.Series, *, col: str, csv_path: Path, unit_interval: bool
) -> pd.Series:
    try:
        vals = series.astype(float)
    except ValueError as err:
        raise ValueError(f"Column {col!r} in {csv_path} must be numeric") from err
    arr = vals.to_numpy(dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError(f"Column {col!r} in {csv_path} contains non-finite values")
    if unit_interval and ((arr < -1e-6) | (arr > 1.0 + 1e-6)).any():
        raise ValueError(f"Column {col!r} in {csv_path} must lie in [0, 1]")
    return vals


def _require_non_empty_str(val: Any, *, field: str, meta_path: Path) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Field {field!r} in {meta_path} must be a non-empty string")
    return val.strip()


def _require_non_neg_int(val: Any, *, field: str, meta_path: Path) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(
            f"Field {field!r} in {meta_path} must be a non-negative integer"
        )
    return val


def _mean_std(vals: np.ndarray) -> tuple[float, float]:
    mean_v = float(np.mean(vals))
    std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    if not math.isfinite(std_v) or abs(std_v) < 1e-12:
        std_v = 0.0
    return mean_v, std_v


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for ``leaderboard/validate.py``."""
    parser = argparse.ArgumentParser(
        description="Validate Iditarod Leaderboard submission folder(s) offline and print a score preview.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=str(Path(__file__).resolve().parent),
        help="Path to an entry directory (for example leaderboard/encoders/dagnn) or leaderboard/",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    entries = validate_target(args.path, enforce_official_counts=True)
    for entry in entries:
        print(format_entry_preview(entry))
    n_enc = sum(1 for e in entries if e.role == "encoder")
    n_base = sum(1 for e in entries if e.role == "baseline")
    print(
        f"\nValidated {len(entries)} entry folder(s) ({n_enc} encoder(s), {n_base} baseline(s))."
    )


if __name__ == "__main__":
    main()
