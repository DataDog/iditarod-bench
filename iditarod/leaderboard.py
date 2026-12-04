"""Leaderboard submission builder, offline validator, and Space CSV compiler."""

import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from iditarod.config import (
    FD_SUBTASKS,
    HF_DATASET_REVISIONS,
    INTRINSIC_SOURCES,
    OFFICIAL_SEEDS,
)
from iditarod.eval import evaluate_predictions_report, read_table

SCHEMA_VERSION = 1
SLUG_PATTERN = re.compile(r"^[a-z0-9]+(?:[-_][a-z0-9]+)*$")

SUBMISSION_UNITS: tuple[str, ...] = (
    "ep",
    "lb",
    "tr_b1",
    "tr_b3",
    "fd_trace_time_series",
    "fd_trace_only",
)
CANONICAL_OVERALL_UNITS: tuple[str, ...] = (
    "ep",
    "lb",
    "tr_b1",
    "fd_trace_time_series",
)

ALLOWED_ROLES: tuple[str, ...] = ("encoder", "baseline")
ENCODER_INPUT_FORMATS: tuple[str, ...] = ("Text", "DAG", "Graph", "Set", "Call-path")
ALLOWED_TRAINING_REGIMES: tuple[str, ...] = (
    "Pretrained",
    "Not pretrained",
    "Task baseline",
)

SEED_METRICS_COLUMNS: tuple[str, ...] = (
    "unit",
    "seed",
    "setting",
    "group",
    "n",
    "n_aux",
    "threshold",
    "metric",
    "value",
)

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
LB_METRICS: tuple[str, ...] = (
    "auprc",
    "auroc",
    "precision",
    "recall",
    "f1",
    "accuracy",
    "balanced_accuracy",
)
TR_RAW_TO_STORED_METRICS: dict[str, str] = {
    "ndcg@5": "ndcg_5",
    "ndcg@10": "ndcg_10",
    "ndcg@20": "ndcg_20",
    "ndcg": "ndcg",
    "precision@5": "precision_5",
    "precision@10": "precision_10",
    "precision@20": "precision_20",
    "recall@5": "recall_5",
    "recall@10": "recall_10",
    "recall@20": "recall_20",
    "mrr@5": "mrr_5",
    "mrr@10": "mrr_10",
    "mrr@20": "mrr_20",
    "mrr": "mrr",
    "map@5": "map_5",
    "map@10": "map_10",
    "map@20": "map_20",
    "map": "map",
}
TR_STORED_METRICS: tuple[str, ...] = tuple(TR_RAW_TO_STORED_METRICS.values())
TR_GRADED_METRICS: frozenset[str] = frozenset({"ndcg_5", "ndcg_10", "ndcg_20", "ndcg"})
TR_SPACE_METRICS: tuple[str, ...] = ("map_10", "ndcg_10", "mrr_10", "precision_10")
TR_SUBTAXONOMY_LABELS: tuple[tuple[str, str], ...] = (
    ("single-span", "Single-Span"),
    ("logical", "Logical"),
    ("structural", "Structural"),
    ("hybrid", "Hybrid"),
    ("trace-level", "Trace-Level"),
)
TR_GROUPS: tuple[str, ...] = (
    "all",
    *(raw for raw, _ in TR_SUBTAXONOMY_LABELS),
)
FD_METRICS: tuple[str, ...] = (
    "auprc",
    "auroc",
    "precision",
    "recall",
    "f1",
    "accuracy",
)
FD_WINDOWS: tuple[str, ...] = tuple(FD_SUBTASKS)

EP_EXPECTED_COUNTS: dict[str, int] = {"datadog": 4000, "uber": 3800, "all": 7800}
LB_EXPECTED_COUNTS: dict[str, int] = {"datadog": 1947, "uber": 1204, "all": 3151}
TR_EXPECTED_COUNTS: dict[int, dict[str, tuple[int, int]]] = {
    1: {
        "all": (597, 292),
        "single-span": (273, 145),
        "logical": (163, 61),
        "structural": (82, 33),
        "hybrid": (38, 19),
        "trace-level": (41, 34),
    },
    3: {
        "all": (167, 128),
        "single-span": (44, 34),
        "logical": (38, 26),
        "structural": (31, 22),
        "hybrid": (23, 18),
        "trace-level": (31, 28),
    },
}
FD_EXPECTED_COUNTS: tuple[int, int] = (227, 36)

PAIR_RENAME: dict[tuple[str, str], str] = {
    ("datadog", "datadog"): "Datadog -> Datadog",
    ("datadog", "uber"): "Datadog -> Uber",
    ("uber", "datadog"): "Uber -> Datadog",
    ("uber", "uber"): "Uber -> Uber",
}
MODELS_CSV_COLUMNS: tuple[str, ...] = (
    "model",
    "role",
    "input_format",
    "subfamily",
    "pretrained",
    "training_regime",
    "params_label",
    "params_count",
    "output_dim",
    "config_summary",
)


@dataclass(frozen=True)
class ValidatedSubmission:
    """Validated submission directory holding normalized metadata and per-seed metrics."""

    directory: Path
    slug: str
    metadata: dict[str, Any]
    seed_metrics: pd.DataFrame

    @property
    def covered_units(self) -> tuple[str, ...]:
        return tuple(self.metadata["covered_units"])

    @property
    def overall_eligible(self) -> bool:
        return self.metadata["role"] == "encoder" and all(
            unit in self.covered_units for unit in CANONICAL_OVERALL_UNITS
        )


@dataclass(frozen=True)
class CompiledLeaderboard:
    """Compiled Space CSV DataFrames produced from validated submission directories."""

    models: pd.DataFrame
    ep: pd.DataFrame
    lb: pd.DataFrame
    tr: pd.DataFrame
    fd: pd.DataFrame
    overall_ranks: pd.DataFrame


def build_submission(
    spec_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    data_root: str | Path | None = None,
    download: bool = True,
    enforce_official_counts: bool = True,
) -> ValidatedSubmission:
    """Evaluate local prediction files in strict mode and write a submission folder."""
    spec_file = Path(spec_path).resolve()
    raw_spec = yaml.safe_load(spec_file.read_text(encoding="utf-8"))
    if not isinstance(raw_spec, dict):
        raise ValueError(f"Submission spec {spec_file} must be a YAML mapping")

    model_block = raw_spec.get("model")
    meta_in = dict(model_block) if isinstance(model_block, dict) else dict(raw_spec)
    runs_spec = raw_spec.get("runs")
    if not isinstance(runs_spec, dict) or not runs_spec:
        raise ValueError(
            "Submission spec must include a non-empty 'runs' mapping of units to prediction paths"
        )

    unknown_units = set(runs_spec) - set(SUBMISSION_UNITS)
    if unknown_units:
        raise ValueError(
            f"Unknown submission unit(s) {sorted(unknown_units)}, "
            f"expected a subset of {list(SUBMISSION_UNITS)}"
        )

    raw_slug = meta_in.get("slug")
    if raw_slug:
        slug = str(raw_slug).strip()
    elif output_dir is not None:
        slug = Path(output_dir).name
    else:
        slug = _slugify(str(meta_in.get("name") or meta_in.get("model") or ""))
    if not slug or not SLUG_PATTERN.match(slug):
        raise ValueError(
            f"Invalid submission slug {slug!r}: use lowercase ASCII letters, digits, '-' or '_'"
        )
    target_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path("leaderboard") / "submissions" / slug
    )

    deterministic = bool(meta_in.get("deterministic", False))
    base_dir = spec_file.parent
    covered_units = [u for u in SUBMISSION_UNITS if u in runs_spec]

    records: list[dict[str, Any]] = []
    digests: dict[str, str] = {}

    for unit in covered_units:
        unit_spec = runs_spec[unit]
        if unit in ("ep", "lb"):
            _evaluate_intrinsic_unit(
                unit=unit,
                unit_spec=unit_spec,
                base_dir=base_dir,
                deterministic=deterministic,
                data_root=data_root,
                download=download,
                records=records,
                digests=digests,
            )
        elif unit in ("tr_b1", "tr_b3"):
            budget = 1 if unit == "tr_b1" else 3
            _evaluate_tr_unit(
                unit=unit,
                budget=budget,
                unit_spec=unit_spec,
                base_dir=base_dir,
                deterministic=deterministic,
                data_root=data_root,
                download=download,
                records=records,
                digests=digests,
            )
        else:
            _evaluate_fd_unit(
                unit=unit,
                unit_spec=unit_spec,
                base_dir=base_dir,
                deterministic=deterministic,
                data_root=data_root,
                download=download,
                records=records,
                digests=digests,
            )

    metadata = normalize_metadata(
        meta_in,
        slug=slug,
        covered_units=covered_units,
        input_sha256=digests,
    )
    seed_df = _finalize_seed_metrics_df(pd.DataFrame(records))
    write_submission_files(target_dir, metadata=metadata, seed_metrics=seed_df)
    return validate_submission_dir(
        target_dir, enforce_official_counts=enforce_official_counts
    )


def validate_submission_dir(
    submission_dir: str | Path,
    *,
    enforce_official_counts: bool = True,
) -> ValidatedSubmission:
    """Validate ``metadata.yaml`` and ``seed_metrics.csv`` offline with checksum invariants."""
    folder = Path(submission_dir)
    meta_path = folder / "metadata.yaml"
    csv_path = folder / "seed_metrics.csv"
    if not meta_path.is_file():
        raise ValueError(f"Missing metadata.yaml in {folder}")
    if not csv_path.is_file():
        raise ValueError(f"Missing seed_metrics.csv in {folder}")

    extra_files = sorted(
        p.name
        for p in folder.iterdir()
        if p.name not in ("metadata.yaml", "seed_metrics.csv")
    )
    if extra_files:
        raise ValueError(
            f"Unexpected file(s) {extra_files} in {folder}: only metadata.yaml and seed_metrics.csv are allowed"
        )

    raw_meta = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
    if not isinstance(raw_meta, dict):
        raise ValueError(f"{meta_path} must contain a YAML mapping")

    slug = str(raw_meta.get("slug", ""))
    if not slug or not SLUG_PATTERN.match(slug):
        raise ValueError(f"Invalid or missing slug {slug!r} in {meta_path}")
    if folder.name != slug:
        raise ValueError(
            f"Submission folder name {folder.name!r} must match metadata slug {slug!r}"
        )

    declared_units = raw_meta.get("covered_units")
    if not isinstance(declared_units, list) or not declared_units:
        raise ValueError(f"{meta_path} must declare a non-empty covered_units list")
    normalized_meta = normalize_metadata(
        raw_meta,
        slug=slug,
        covered_units=[str(u) for u in declared_units],
        input_sha256=raw_meta.get("input_sha256") or {},
    )

    seed_df = pd.read_csv(
        csv_path,
        dtype={
            "unit": str,
            "setting": str,
            "group": str,
            "n_aux": str,
            "threshold": str,
            "metric": str,
        },
        keep_default_na=False,
    )
    if tuple(seed_df.columns) != SEED_METRICS_COLUMNS:
        raise ValueError(
            f"{csv_path} columns {list(seed_df.columns)} do not match {list(SEED_METRICS_COLUMNS)}"
        )
    if seed_df.empty:
        raise ValueError(f"{csv_path} cannot be empty")

    seed_df["seed"] = seed_df["seed"].astype(int)
    seed_df["n"] = seed_df["n"].astype(int)
    seed_df["value"] = seed_df["value"].astype(float)
    if not np.isfinite(seed_df["value"].to_numpy(dtype=float)).all():
        raise ValueError(f"{csv_path} contains non-finite metric values")

    dup_mask = seed_df.duplicated(subset=["unit", "seed", "setting", "group", "metric"])
    if dup_mask.any():
        raise ValueError(
            f"{csv_path} contains duplicate (unit, seed, setting, group, metric) rows"
        )

    present_units = [u for u in SUBMISSION_UNITS if u in set(seed_df["unit"])]
    unknown_csv_units = set(seed_df["unit"]) - set(SUBMISSION_UNITS)
    if unknown_csv_units:
        raise ValueError(f"Unknown unit(s) {sorted(unknown_csv_units)} in {csv_path}")
    if present_units != normalized_meta["covered_units"]:
        raise ValueError(
            f"Units in {csv_path} ({present_units}) do not match metadata covered_units "
            f"({normalized_meta['covered_units']})"
        )

    for unit in present_units:
        unit_df = seed_df[seed_df["unit"] == unit]
        _validate_unit_rows(
            unit,
            unit_df,
            deterministic=bool(normalized_meta["deterministic"]),
            enforce_official_counts=enforce_official_counts,
        )

    return ValidatedSubmission(
        directory=folder,
        slug=slug,
        metadata=normalized_meta,
        seed_metrics=seed_df,
    )


def discover_submissions(
    target: str | Path,
    *,
    enforce_official_counts: bool = True,
) -> list[ValidatedSubmission]:
    """Load and validate either a single submission folder or a root folder of submissions."""
    path = Path(target)
    if not path.is_dir():
        raise ValueError(f"Submission path does not exist: {path}")

    if (path / "metadata.yaml").is_file() or (path / "seed_metrics.csv").is_file():
        return [
            validate_submission_dir(
                path, enforce_official_counts=enforce_official_counts
            )
        ]

    folders = sorted(
        p for p in path.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    if not folders:
        raise ValueError(f"No submission directories found under {path}")

    validated = [
        validate_submission_dir(folder, enforce_official_counts=enforce_official_counts)
        for folder in folders
    ]
    seen_slugs: set[str] = set()
    seen_models: set[str] = set()
    for item in validated:
        model_name = str(item.metadata["model"])
        if item.slug in seen_slugs:
            raise ValueError(f"Duplicate submission slug {item.slug!r}")
        if model_name in seen_models:
            raise ValueError(f"Duplicate model display name {model_name!r}")
        seen_slugs.add(item.slug)
        seen_models.add(model_name)
    return validated


def compile_leaderboard_tables(
    submissions: str | Path | Sequence[ValidatedSubmission],
    output_dir: str | Path | None = None,
    *,
    enforce_official_counts: bool = True,
) -> CompiledLeaderboard:
    """Compile validated submissions into the five static Leaderboard CSV tables."""
    items = (
        discover_submissions(
            submissions, enforce_official_counts=enforce_official_counts
        )
        if isinstance(submissions, (str, Path))
        else list(submissions)
    )
    if not items:
        raise ValueError("Cannot compile leaderboard from an empty submission list")

    # Sort encoders ahead of baselines, preserving canonical alphabetical slug order within role.
    ordered = sorted(
        items,
        key=lambda s: (0 if s.metadata["role"] == "encoder" else 1, s.slug),
    )

    model_rows: list[dict[str, Any]] = []
    ep_rows: list[dict[str, Any]] = []
    lb_rows: list[dict[str, Any]] = []
    tr_rows: list[dict[str, Any]] = []
    fd_rows: list[dict[str, Any]] = []

    for sub in ordered:
        meta = sub.metadata
        model_name = str(meta["model"])
        pretrained_val = meta["pretrained"]
        pretrained_str = (
            ""
            if pretrained_val is None
            else ("true" if bool(pretrained_val) else "false")
        )
        model_rows.append(
            {
                "model": model_name,
                "role": meta["role"],
                "input_format": meta["input_format"],
                "subfamily": meta["subfamily"],
                "pretrained": pretrained_str,
                "training_regime": meta["training_regime"],
                "params_label": meta["params_label"],
                "params_count": int(meta["params_count"]),
                "output_dim": int(meta["output_dim"]),
                "config_summary": meta["config_summary"],
            }
        )

        df = sub.seed_metrics
        if "ep" in sub.covered_units:
            ep_rows.extend(
                _compile_intrinsic_model("ep", model_name, df[df["unit"] == "ep"])
            )
        if "lb" in sub.covered_units:
            lb_rows.extend(
                _compile_intrinsic_model("lb", model_name, df[df["unit"] == "lb"])
            )
        for unit, budget in (("tr_b1", 1), ("tr_b3", 3)):
            if unit in sub.covered_units:
                tr_rows.extend(
                    _compile_tr_model(model_name, budget, df[df["unit"] == unit])
                )
        for unit, track in (
            ("fd_trace_time_series", "trace_time_series"),
            ("fd_trace_only", "trace_only"),
        ):
            if unit in sub.covered_units:
                fd_rows.extend(
                    _compile_fd_model(model_name, track, df[df["unit"] == unit])
                )

    models_df = pd.DataFrame(model_rows, columns=MODELS_CSV_COLUMNS)
    ep_df = pd.DataFrame(
        ep_rows,
        columns=["model", "view", "setting", "metric", "mean", "std", "n_seeds"],
    )
    lb_df = pd.DataFrame(
        lb_rows,
        columns=["model", "view", "setting", "metric", "mean", "std", "n_seeds"],
    )
    tr_df = pd.DataFrame(
        tr_rows,
        columns=[
            "model",
            "budget",
            "taxonomy_view",
            "setting",
            "metric",
            "mean",
            "std",
            "n_seeds",
        ],
    )
    fd_df = pd.DataFrame(
        fd_rows,
        columns=[
            "model",
            "track",
            "view",
            "setting",
            "metric",
            "mean",
            "std",
            "n_seeds",
        ],
    )
    overall_ranks = _compute_overall_ranks(models_df, ep_df, lb_df, tr_df, fd_df)

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        models_df.to_csv(out / "models.csv", index=False, quoting=csv.QUOTE_MINIMAL)
        ep_df.to_csv(out / "ep.csv", index=False)
        lb_df.to_csv(out / "lb.csv", index=False)
        tr_df.to_csv(out / "tr.csv", index=False)
        fd_df.to_csv(out / "fd.csv", index=False)

    return CompiledLeaderboard(
        models=models_df,
        ep=ep_df,
        lb=lb_df,
        tr=tr_df,
        fd=fd_df,
        overall_ranks=overall_ranks,
    )


def format_submission_preview(submission: ValidatedSubmission) -> str:
    """Format a concise terminal preview of a validated submission's leaderboard scores."""
    compiled = compile_leaderboard_tables([submission], enforce_official_counts=False)
    meta = submission.metadata
    lines = [
        f"Submission: {meta['model']} ({submission.slug})",
        f"  Role:            {meta['role']} | Format: {meta['input_format']} | Regime: {meta['training_regime']}",
        f"  Parameters:      {meta['params_label']} ({meta['params_count']:,}) | Output dim: {meta['output_dim']}",
        f"  Covered units:   {', '.join(submission.covered_units)}",
        f"  Overall tab:     {'Eligible (covers all 4 canonical encoder units)' if submission.overall_eligible else 'Task tabs only'}",
        "",
    ]

    if not compiled.ep.empty:
        sub = compiled.ep[
            (compiled.ep["view"] == "source_pairs")
            & (compiled.ep["metric"] == "auprc_macro")
        ]
        pair_mean = float(sub["mean"].mean())
        f1_row = compiled.ep[
            (compiled.ep["view"] == "threshold_avg")
            & (compiled.ep["metric"] == "f1_macro")
        ].iloc[0]
        lines.append(
            f"  EP               4-Pair Mean Macro AUPRC = {pair_mean:.3f} | "
            f"Macro F1 = {f1_row['mean']:.3f} +/- {f1_row['std']:.3f}"
        )

    if not compiled.lb.empty:
        sub = compiled.lb[
            (compiled.lb["view"] == "source_pairs") & (compiled.lb["metric"] == "auprc")
        ]
        pair_mean = float(sub["mean"].mean())
        f1_row = compiled.lb[
            (compiled.lb["view"] == "threshold_avg") & (compiled.lb["metric"] == "f1")
        ].iloc[0]
        lines.append(
            f"  LB               4-Pair Mean AUPRC       = {pair_mean:.3f} | "
            f"F1       = {f1_row['mean']:.3f} +/- {f1_row['std']:.3f}"
        )

    for budget in (1, 3):
        sub = compiled.tr[
            (compiled.tr["budget"] == budget)
            & (compiled.tr["taxonomy_view"] == "grouped")
            & (compiled.tr["metric"] == "map_10")
        ]
        if not sub.empty:
            macro_r = sub[sub["setting"] == "Macro Avg."].iloc[0]
            micro_r = sub[sub["setting"] == "Micro Avg."].iloc[0]
            label_tr = f"TR (B={budget})"
            lines.append(
                f"  {label_tr:<16s} Grouped Macro MAP@10    = {macro_r['mean']:.3f} +/- {macro_r['std']:.3f} | "
                f"Micro MAP@10 = {micro_r['mean']:.3f} +/- {micro_r['std']:.3f}"
            )

    for track, label in (
        ("trace_time_series", "FD (Trace+TS)"),
        ("trace_only", "FD (Trace-only)"),
    ):
        sub = compiled.fd[
            (compiled.fd["track"] == track)
            & (compiled.fd["view"] == "windows")
            & (compiled.fd["metric"] == "auprc")
        ]
        if not sub.empty:
            win_mean = float(sub["mean"].mean())
            f1_row = compiled.fd[
                (compiled.fd["track"] == track)
                & (compiled.fd["view"] == "threshold_avg")
                & (compiled.fd["metric"] == "f1")
            ].iloc[0]
            lines.append(
                f"  {label:<16s} 4-Window Mean AUPRC     = {win_mean:.3f} | "
                f"F1       = {f1_row['mean']:.3f} +/- {f1_row['std']:.3f}"
            )

    width = max(len(line) for line in lines if line) + 2
    border = "=" * width
    return "\n".join(["", border, *lines, border])


def normalize_metadata(
    raw: Mapping[str, Any],
    *,
    slug: str,
    covered_units: Sequence[str],
    input_sha256: Mapping[str, str],
) -> dict[str, Any]:
    """Validate and normalize submission metadata fields and fairness attestations."""
    model_name = str(raw.get("model") or raw.get("name") or "").strip()
    if not model_name or len(model_name) > 48:
        raise ValueError(
            "Metadata must specify a non-empty 'model' display name (at most 48 characters)"
        )

    role = str(raw.get("role", "")).strip()
    if role not in ALLOWED_ROLES:
        raise ValueError(f"Invalid role {role!r}, expected one of {ALLOWED_ROLES}")

    input_format = str(raw.get("input_format", "")).strip()
    if role == "encoder":
        if input_format not in ENCODER_INPUT_FORMATS:
            raise ValueError(
                f"Encoder input_format {input_format!r} must be one of {ENCODER_INPUT_FORMATS}"
            )
        if "pretrained" not in raw or not isinstance(raw["pretrained"], bool):
            raise ValueError(
                "Encoder metadata must specify boolean 'pretrained' (true or false)"
            )
        pretrained: bool | None = bool(raw["pretrained"])
        expected_regime = "Pretrained" if pretrained else "Not pretrained"
    else:
        input_format = input_format or "Baseline"
        if input_format != "Baseline":
            raise ValueError("Baseline role must use input_format 'Baseline'")
        pretrained = None
        expected_regime = "Task baseline"

    training_regime = str(raw.get("training_regime") or expected_regime).strip()
    if (
        training_regime not in ALLOWED_TRAINING_REGIMES
        or training_regime != expected_regime
    ):
        raise ValueError(
            f"training_regime {training_regime!r} is inconsistent with role={role!r} and pretrained={pretrained!r} "
            f"(expected {expected_regime!r})"
        )

    subfamily = str(
        raw.get("subfamily") or ("Task Baseline" if role == "baseline" else "")
    ).strip()
    if not subfamily:
        raise ValueError("Metadata must specify a non-empty 'subfamily'")

    params_count = int(raw.get("params_count", 0))
    if params_count < 0:
        raise ValueError("params_count must be non-negative")
    params_label = str(
        raw.get("params_label") or _format_params_label(params_count, role=role)
    ).strip()

    output_dim = int(raw.get("output_dim", 0))
    if output_dim < 0:
        raise ValueError("output_dim must be non-negative")

    config_summary = str(raw.get("config_summary", "")).strip()
    if not config_summary:
        raise ValueError("Metadata must specify a concise 'config_summary'")

    code_url = str(raw.get("code_url") or "").strip()
    report_url = str(raw.get("report_url") or "").strip()
    weights_url = str(raw.get("weights_url") or "").strip()
    if not (code_url or report_url or weights_url):
        raise ValueError(
            "Metadata must provide at least one public reproducibility URL "
            "('code_url', 'report_url', or 'weights_url')"
        )

    attestations_in = raw.get("attestations")
    if isinstance(attestations_in, Mapping):
        no_leak = attestations_in.get("no_test_leakage")
        val_only = attestations_in.get("validation_only_selection")
    else:
        no_leak = raw.get("no_test_leakage", True)
        val_only = raw.get("validation_only_selection", True)
    if no_leak is not True or val_only is not True:
        raise ValueError(
            "Submission attestations 'no_test_leakage' and 'validation_only_selection' must both be true"
        )

    units_ordered = [u for u in SUBMISSION_UNITS if u in set(covered_units)]
    if set(covered_units) - set(SUBMISSION_UNITS) or not units_ordered:
        raise ValueError(
            f"covered_units must be a non-empty subset of {list(SUBMISSION_UNITS)}"
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "slug": slug,
        "model": model_name,
        "organization": str(raw.get("organization") or "").strip(),
        "role": role,
        "input_format": input_format,
        "subfamily": subfamily,
        "pretrained": pretrained,
        "training_regime": training_regime,
        "params_label": params_label,
        "params_count": params_count,
        "output_dim": output_dim,
        "config_summary": config_summary,
        "deterministic": bool(raw.get("deterministic", False)),
        "code_url": code_url,
        "report_url": report_url,
        "weights_url": weights_url,
        "covered_units": units_ordered,
        "attestations": {
            "no_test_leakage": True,
            "validation_only_selection": True,
        },
        "sdk_version": str(raw.get("sdk_version") or _installed_sdk_version()),
        "dataset_revisions": dict(raw.get("dataset_revisions") or HF_DATASET_REVISIONS),
        "input_sha256": {str(k): str(v) for k, v in sorted(input_sha256.items())},
    }


def write_submission_files(
    target_dir: Path,
    *,
    metadata: Mapping[str, Any],
    seed_metrics: pd.DataFrame,
) -> None:
    """Write ``metadata.yaml`` and ``seed_metrics.csv`` in canonical deterministic order."""
    target_dir.mkdir(parents=True, exist_ok=True)
    meta_text = yaml.safe_dump(dict(metadata), sort_keys=False, allow_unicode=True)
    (target_dir / "metadata.yaml").write_text(meta_text, encoding="utf-8")
    final_df = _finalize_seed_metrics_df(seed_metrics)
    final_df.to_csv(target_dir / "seed_metrics.csv", index=False)


# =============================================================================
# Internal: unit evaluation from per-run templates or flat tables
# =============================================================================


def _evaluate_intrinsic_unit(
    *,
    unit: str,
    unit_spec: Any,
    base_dir: Path,
    deterministic: bool,
    data_root: str | Path | None,
    download: bool,
    records: list[dict[str, Any]],
    digests: dict[str, str],
) -> None:
    pred_template = _extract_pred_spec(unit_spec)
    metrics_list = EP_METRICS if unit == "ep" else LB_METRICS
    threshold_str = "" if unit == "ep" else "0.5"

    if "{" not in pred_template:
        flat_path = _resolve_path(base_dir, pred_template)
        digests[f"{unit}:flat"] = _sha256_file(flat_path)
        flat_df = read_table(flat_path)
        if "train_source" not in flat_df.columns:
            raise ValueError(
                f"Flat {unit} prediction table {flat_path} must include a 'train_source' column"
            )
        has_seed = "seed" in flat_df.columns
        if not has_seed and not deterministic:
            raise ValueError(
                f"Flat {unit} prediction table {flat_path} must include a 'seed' column unless deterministic=true"
            )
        for train_source in INTRINSIC_SOURCES:
            src_df = flat_df[flat_df["train_source"].astype(str) == train_source]
            if src_df.empty:
                raise ValueError(
                    f"Flat {unit} prediction table {flat_path} has no rows for train_source={train_source!r}"
                )
            if has_seed:
                for seed in OFFICIAL_SEEDS:
                    seed_slice = src_df[src_df["seed"].astype(int) == seed].drop(
                        columns=["train_source", "seed"]
                    )
                    if seed_slice.empty:
                        raise ValueError(
                            f"Missing seed={seed} for train_source={train_source!r} in {flat_path}"
                        )
                    report = evaluate_predictions_report(
                        unit,
                        seed_slice,
                        sources=INTRINSIC_SOURCES,
                        strict=True,
                        data_root=data_root,
                        download=download,
                    )
                    _append_intrinsic_report(
                        records,
                        unit,
                        seed,
                        train_source,
                        threshold_str,
                        metrics_list,
                        report.metrics,
                    )
            else:
                report = evaluate_predictions_report(
                    unit,
                    src_df.drop(columns=["train_source"]),
                    sources=INTRINSIC_SOURCES,
                    strict=True,
                    data_root=data_root,
                    download=download,
                )
                for seed in OFFICIAL_SEEDS:
                    _append_intrinsic_report(
                        records,
                        unit,
                        seed,
                        train_source,
                        threshold_str,
                        metrics_list,
                        report.metrics,
                    )
        return

    seeds_to_eval = (
        (OFFICIAL_SEEDS[0],)
        if (deterministic and "{seed}" not in pred_template)
        else OFFICIAL_SEEDS
    )
    for train_source in INTRINSIC_SOURCES:
        for seed in seeds_to_eval:
            run_path = _resolve_path(
                base_dir, pred_template.format(train_source=train_source, seed=seed)
            )
            digests[f"{unit}:{train_source}:{seed}"] = _sha256_file(run_path)
            report = evaluate_predictions_report(
                unit,
                run_path,
                sources=INTRINSIC_SOURCES,
                strict=True,
                data_root=data_root,
                download=download,
            )
            target_seeds = OFFICIAL_SEEDS if len(seeds_to_eval) == 1 else (seed,)
            for out_seed in target_seeds:
                _append_intrinsic_report(
                    records,
                    unit,
                    out_seed,
                    train_source,
                    threshold_str,
                    metrics_list,
                    report.metrics,
                )


def _append_intrinsic_report(
    records: list[dict[str, Any]],
    unit: str,
    seed: int,
    train_source: str,
    threshold_str: str,
    metrics_list: Sequence[str],
    metrics_df: pd.DataFrame,
) -> None:
    for _, row in metrics_df.iterrows():
        group = str(row["source"]).lower()
        n_rows = int(row["n"])
        for metric in metrics_list:
            records.append(
                {
                    "unit": unit,
                    "seed": int(seed),
                    "setting": train_source,
                    "group": group,
                    "n": n_rows,
                    "n_aux": "",
                    "threshold": threshold_str,
                    "metric": metric,
                    "value": float(row[metric]),
                }
            )


def _evaluate_tr_unit(
    *,
    unit: str,
    budget: int,
    unit_spec: Any,
    base_dir: Path,
    deterministic: bool,
    data_root: str | Path | None,
    download: bool,
    records: list[dict[str, Any]],
    digests: dict[str, str],
) -> None:
    pred_template = _extract_pred_spec(unit_spec)
    setting_label = f"B{budget}"

    if "{" not in pred_template:
        flat_path = _resolve_path(base_dir, pred_template)
        digests[f"{unit}:flat"] = _sha256_file(flat_path)
        flat_df = read_table(flat_path)
        if "B" in flat_df.columns:
            flat_df = flat_df[flat_df["B"].astype(int) == budget].drop(columns=["B"])
        has_seed = "seed" in flat_df.columns
        if not has_seed and not deterministic:
            raise ValueError(
                f"Flat {unit} prediction table {flat_path} must include a 'seed' column unless deterministic=true"
            )
        if has_seed:
            for seed in OFFICIAL_SEEDS:
                seed_slice = flat_df[flat_df["seed"].astype(int) == seed].drop(
                    columns=["seed"]
                )
                if seed_slice.empty:
                    raise ValueError(f"Missing seed={seed} in {flat_path}")
                report = evaluate_predictions_report(
                    "tr",
                    seed_slice,
                    B=budget,
                    strict=True,
                    data_root=data_root,
                    download=download,
                )
                _append_tr_report(records, unit, seed, setting_label, report.metrics)
        else:
            report = evaluate_predictions_report(
                "tr",
                flat_df,
                B=budget,
                strict=True,
                data_root=data_root,
                download=download,
            )
            for seed in OFFICIAL_SEEDS:
                _append_tr_report(records, unit, seed, setting_label, report.metrics)
        return

    seeds_to_eval = (
        (OFFICIAL_SEEDS[0],)
        if (deterministic and "{seed}" not in pred_template)
        else OFFICIAL_SEEDS
    )
    for seed in seeds_to_eval:
        run_path = _resolve_path(base_dir, pred_template.format(B=budget, seed=seed))
        digests[f"{unit}:{seed}"] = _sha256_file(run_path)
        report = evaluate_predictions_report(
            "tr",
            run_path,
            B=budget,
            strict=True,
            data_root=data_root,
            download=download,
        )
        target_seeds = OFFICIAL_SEEDS if len(seeds_to_eval) == 1 else (seed,)
        for out_seed in target_seeds:
            _append_tr_report(records, unit, out_seed, setting_label, report.metrics)


def _append_tr_report(
    records: list[dict[str, Any]],
    unit: str,
    seed: int,
    setting_label: str,
    metrics_df: pd.DataFrame,
) -> None:
    for _, row in metrics_df.iterrows():
        raw_group = str(row["taxonomy"]).strip().lower()
        n_q = int(row["n_queries"])
        n_bin = int(row["n_binary_queries"])
        for raw_m, stored_m in TR_RAW_TO_STORED_METRICS.items():
            records.append(
                {
                    "unit": unit,
                    "seed": int(seed),
                    "setting": setting_label,
                    "group": raw_group,
                    "n": n_q,
                    "n_aux": str(n_bin),
                    "threshold": "",
                    "metric": stored_m,
                    "value": float(row[raw_m]),
                }
            )


def _evaluate_fd_unit(
    *,
    unit: str,
    unit_spec: Any,
    base_dir: Path,
    deterministic: bool,
    data_root: str | Path | None,
    download: bool,
    records: list[dict[str, Any]],
    digests: dict[str, str],
) -> None:
    pred_template = _extract_pred_spec(unit_spec)
    metrics_template = (
        unit_spec.get("metrics") if isinstance(unit_spec, Mapping) else None
    )
    thresholds_cfg = (
        unit_spec.get("thresholds") if isinstance(unit_spec, Mapping) else None
    )
    explicit_scalar = (
        unit_spec.get("threshold") if isinstance(unit_spec, Mapping) else None
    )
    track_name = "trace_time_series" if unit == "fd_trace_time_series" else "trace_only"

    if "{" not in pred_template:
        flat_path = _resolve_path(base_dir, pred_template)
        digests[f"{unit}:flat"] = _sha256_file(flat_path)
        flat_df = read_table(flat_path)
        if "track" in flat_df.columns:
            flat_df = flat_df[flat_df["track"].astype(str) == track_name].drop(
                columns=["track"]
            )
        if "subtask" not in flat_df.columns:
            raise ValueError(
                f"Flat {unit} prediction table {flat_path} must include a 'subtask' column"
            )
        has_seed = "seed" in flat_df.columns
        if not has_seed and not deterministic:
            raise ValueError(
                f"Flat {unit} prediction table {flat_path} must include a 'seed' column unless deterministic=true"
            )
        for subtask in FD_WINDOWS:
            sub_df = flat_df[flat_df["subtask"].astype(str) == subtask].drop(
                columns=["subtask"]
            )
            if sub_df.empty:
                raise ValueError(f"Missing subtask={subtask!r} in {flat_path}")
            seeds_iter = OFFICIAL_SEEDS if has_seed else (OFFICIAL_SEEDS[0],)
            for seed in seeds_iter:
                seed_slice = (
                    sub_df[sub_df["seed"].astype(int) == seed].drop(columns=["seed"])
                    if has_seed
                    else sub_df
                )
                if seed_slice.empty:
                    raise ValueError(
                        f"Missing seed={seed} for subtask={subtask!r} in {flat_path}"
                    )
                thr = _resolve_fd_threshold(
                    seed_slice,
                    subtask=subtask,
                    seed=seed,
                    explicit_scalar=explicit_scalar,
                    thresholds_cfg=thresholds_cfg,
                    metrics_path=None,
                )
                report = evaluate_predictions_report(
                    "fd",
                    seed_slice,
                    subtask=subtask,
                    threshold=thr,
                    strict=True,
                    data_root=data_root,
                    download=download,
                )
                target_seeds = OFFICIAL_SEEDS if not has_seed else (seed,)
                for out_seed in target_seeds:
                    _append_fd_report(records, unit, out_seed, subtask, report.metrics)
        return

    seeds_to_eval = (
        (OFFICIAL_SEEDS[0],)
        if (deterministic and "{seed}" not in pred_template)
        else OFFICIAL_SEEDS
    )
    for subtask in FD_WINDOWS:
        for seed in seeds_to_eval:
            run_path = _resolve_path(
                base_dir,
                pred_template.format(track=track_name, subtask=subtask, seed=seed),
            )
            digests[f"{unit}:{subtask}:{seed}"] = _sha256_file(run_path)
            run_df = read_table(run_path)
            m_path = (
                _resolve_path(
                    base_dir,
                    str(metrics_template).format(
                        track=track_name, subtask=subtask, seed=seed
                    ),
                )
                if metrics_template is not None
                else _sibling_metrics_file(run_path)
            )
            thr = _resolve_fd_threshold(
                run_df,
                subtask=subtask,
                seed=seed,
                explicit_scalar=explicit_scalar,
                thresholds_cfg=thresholds_cfg,
                metrics_path=m_path,
            )
            report = evaluate_predictions_report(
                "fd",
                run_df,
                subtask=subtask,
                threshold=thr,
                strict=True,
                data_root=data_root,
                download=download,
            )
            target_seeds = OFFICIAL_SEEDS if len(seeds_to_eval) == 1 else (seed,)
            for out_seed in target_seeds:
                _append_fd_report(records, unit, out_seed, subtask, report.metrics)


def _append_fd_report(
    records: list[dict[str, Any]],
    unit: str,
    seed: int,
    subtask: str,
    metrics_df: pd.DataFrame,
) -> None:
    row = metrics_df.iloc[0]
    n_rows = int(row["n"])
    n_pos = int(row["n_pos"])
    thr = float(row["threshold"])
    for metric in FD_METRICS:
        records.append(
            {
                "unit": unit,
                "seed": int(seed),
                "setting": subtask,
                "group": "all",
                "n": n_rows,
                "n_aux": str(n_pos),
                "threshold": f"{thr:.8f}",
                "metric": metric,
                "value": float(row[metric]),
            }
        )


def _resolve_fd_threshold(
    pred_df: pd.DataFrame,
    *,
    subtask: str,
    seed: int,
    explicit_scalar: Any,
    thresholds_cfg: Any,
    metrics_path: Path | None,
) -> float:
    if isinstance(thresholds_cfg, Mapping) and subtask in thresholds_cfg:
        sub_map = thresholds_cfg[subtask]
        if isinstance(sub_map, Mapping):
            val = sub_map.get(seed, sub_map.get(str(seed)))
            if val is not None:
                return _check_finite_threshold(
                    float(val), context=f"{subtask} seed={seed}"
                )
        elif sub_map is not None:
            return _check_finite_threshold(float(sub_map), context=f"{subtask}")

    if explicit_scalar is not None:
        return _check_finite_threshold(
            float(explicit_scalar), context=f"{subtask} seed={seed}"
        )

    if "threshold" in pred_df.columns:
        unique_thr = pred_df["threshold"].dropna().astype(float).unique()
        if len(unique_thr) != 1:
            raise ValueError(
                f"FD prediction table for {subtask} seed={seed} must have a single constant 'threshold' value, "
                f"got {unique_thr.tolist()}"
            )
        return _check_finite_threshold(
            float(unique_thr[0]), context=f"{subtask} seed={seed}"
        )

    if metrics_path is not None and metrics_path.is_file():
        if metrics_path.suffix.lower() == ".json":
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            if "threshold" in payload and payload["threshold"] is not None:
                return _check_finite_threshold(
                    float(payload["threshold"]), context=str(metrics_path)
                )
        else:
            m_df = read_table(metrics_path)
            if "threshold" in m_df.columns and not m_df.empty:
                return _check_finite_threshold(
                    float(m_df["threshold"].iloc[0]), context=str(metrics_path)
                )

    raise ValueError(
        f"Missing validation-calibrated FD threshold for {subtask} seed={seed}: "
        "provide a 'threshold' column in predictions, a sibling metrics.csv, or 'thresholds'/'threshold' in runs"
    )


def _check_finite_threshold(value: float, *, context: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"Non-finite FD threshold {value!r} for {context}")
    return value


def _sibling_metrics_file(run_path: Path) -> Path | None:
    for candidate in (
        run_path.parent / "metrics.csv",
        run_path.parent / "metrics.json",
    ):
        if candidate.is_file():
            return candidate
    return None


# =============================================================================
# Internal: offline validation and checksum invariants
# =============================================================================


def _validate_unit_rows(
    unit: str,
    unit_df: pd.DataFrame,
    *,
    deterministic: bool,
    enforce_official_counts: bool,
) -> None:
    if unit in ("ep", "lb"):
        expected_metrics = set(EP_METRICS if unit == "ep" else LB_METRICS)
        expected_counts = EP_EXPECTED_COUNTS if unit == "ep" else LB_EXPECTED_COUNTS
        acc_key = "accuracy_micro" if unit == "ep" else "accuracy"

        if set(unit_df["setting"]) != set(INTRINSIC_SOURCES):
            raise ValueError(
                f"Unit {unit} must cover both train_source settings {list(INTRINSIC_SOURCES)}, "
                f"got {sorted(set(unit_df['setting']))}"
            )
        for train_source in INTRINSIC_SOURCES:
            src_df = unit_df[unit_df["setting"] == train_source]
            _check_exact_seeds(unit, train_source, src_df)
            for seed in OFFICIAL_SEEDS:
                s_df = src_df[src_df["seed"] == seed]
                if set(s_df["group"]) != {"datadog", "uber", "all"}:
                    raise ValueError(
                        f"Unit {unit} ({train_source}, seed={seed}) must have groups datadog, uber, all"
                    )
                by_grp_metric = s_df.set_index(["group", "metric"])
                for grp in ("datadog", "uber", "all"):
                    grp_rows = s_df[s_df["group"] == grp]
                    if set(grp_rows["metric"]) != expected_metrics:
                        raise ValueError(
                            f"Unit {unit} ({train_source}, seed={seed}, group={grp}) missing metrics: "
                            f"{sorted(expected_metrics - set(grp_rows['metric']))}"
                        )
                    n_vals = set(grp_rows["n"].tolist())
                    if len(n_vals) != 1:
                        raise ValueError(
                            f"Inconsistent n in {unit} ({train_source}, seed={seed}, {grp})"
                        )
                    if (
                        enforce_official_counts
                        and next(iter(n_vals)) != expected_counts[grp]
                    ):
                        raise ValueError(
                            f"Unit {unit} ({train_source}, seed={seed}, {grp}) has n={next(iter(n_vals))}, "
                            f"expected {expected_counts[grp]}"
                        )
                vals = s_df["value"].to_numpy(dtype=float)
                if ((vals < -1e-6) | (vals > 1.0 + 1e-6)).any():
                    raise ValueError(f"Unit {unit} metric values must lie in [0, 1]")

                n_dd = int(by_grp_metric.loc[("datadog", acc_key), "n"])
                n_ub = int(by_grp_metric.loc[("uber", acc_key), "n"])
                n_all = int(by_grp_metric.loc[("all", acc_key), "n"])
                if n_dd + n_ub != n_all:
                    raise ValueError(
                        f"Unit {unit} count mismatch: {n_dd} + {n_ub} != {n_all}"
                    )
                acc_dd = float(by_grp_metric.loc[("datadog", acc_key), "value"])
                acc_ub = float(by_grp_metric.loc[("uber", acc_key), "value"])
                acc_all = float(by_grp_metric.loc[("all", acc_key), "value"])
                expected_acc = (n_dd * acc_dd + n_ub * acc_ub) / n_all
                if abs(acc_all - expected_acc) > 1e-4:
                    raise ValueError(
                        f"Unit {unit} ({train_source}, seed={seed}) failed pooled accuracy invariant: "
                        f"all={acc_all:.6f} vs weighted={expected_acc:.6f}"
                    )
        _check_determinism(unit, unit_df, deterministic=deterministic)
        return

    if unit in ("tr_b1", "tr_b3"):
        budget = 1 if unit == "tr_b1" else 3
        setting_label = f"B{budget}"
        if set(unit_df["setting"]) != {setting_label}:
            raise ValueError(f"Unit {unit} setting must be {setting_label!r}")
        _check_exact_seeds(unit, setting_label, unit_df)
        vals = unit_df["value"].to_numpy(dtype=float)
        if ((vals < -1e-6) | (vals > 1.0 + 1e-6)).any():
            raise ValueError(f"Unit {unit} metric values must lie in [0, 1]")

        for seed in OFFICIAL_SEEDS:
            s_df = unit_df[unit_df["seed"] == seed]
            if set(s_df["group"]) != set(TR_GROUPS):
                raise ValueError(
                    f"Unit {unit} (seed={seed}) must include groups {list(TR_GROUPS)}, "
                    f"got {sorted(set(s_df['group']))}"
                )
            counts_by_grp: dict[str, tuple[int, int]] = {}
            for grp in TR_GROUPS:
                grp_rows = s_df[s_df["group"] == grp]
                if set(grp_rows["metric"]) != set(TR_STORED_METRICS):
                    raise ValueError(
                        f"Unit {unit} (seed={seed}, group={grp}) missing TR metrics: "
                        f"{sorted(set(TR_STORED_METRICS) - set(grp_rows['metric']))}"
                    )
                n_q = int(grp_rows["n"].iloc[0])
                n_bin = int(grp_rows["n_aux"].iloc[0])
                counts_by_grp[grp] = (n_q, n_bin)
                if (
                    enforce_official_counts
                    and (n_q, n_bin) != TR_EXPECTED_COUNTS[budget][grp]
                ):
                    raise ValueError(
                        f"Unit {unit} (seed={seed}, group={grp}) has counts {(n_q, n_bin)}, "
                        f"expected {TR_EXPECTED_COUNTS[budget][grp]}"
                    )

            sub_names = [raw for raw, _ in TR_SUBTAXONOMY_LABELS]
            if sum(counts_by_grp[g][0] for g in sub_names) != counts_by_grp["all"][0]:
                raise ValueError(
                    f"Unit {unit} (seed={seed}) n_queries sum does not equal 'all'"
                )
            if sum(counts_by_grp[g][1] for g in sub_names) != counts_by_grp["all"][1]:
                raise ValueError(
                    f"Unit {unit} (seed={seed}) n_binary_queries sum does not equal 'all'"
                )

            piv = s_df.pivot(index="group", columns="metric", values="value")
            for metric in TR_STORED_METRICS:
                idx = 0 if metric in TR_GRADED_METRICS else 1
                total_w = counts_by_grp["all"][idx]
                if total_w > 0:
                    weighted = (
                        sum(
                            float(piv.loc[g, metric]) * counts_by_grp[g][idx]
                            for g in sub_names
                        )
                        / total_w
                    )
                    got_all = float(piv.loc["all", metric])
                    if abs(got_all - weighted) > 1e-4:
                        raise ValueError(
                            f"Unit {unit} (seed={seed}, metric={metric}) failed 'all' weighted-mean invariant: "
                            f"all={got_all:.6f} vs weighted={weighted:.6f}"
                        )
        _check_determinism(unit, unit_df, deterministic=deterministic)
        return

    if set(unit_df["setting"]) != set(FD_WINDOWS):
        raise ValueError(
            f"Unit {unit} must cover all 4 FD windows {list(FD_WINDOWS)}, "
            f"got {sorted(set(unit_df['setting']))}"
        )
    vals = unit_df["value"].to_numpy(dtype=float)
    if ((vals < -1e-6) | (vals > 1.0 + 1e-6)).any():
        raise ValueError(f"Unit {unit} metric values must lie in [0, 1]")

    for subtask in FD_WINDOWS:
        w_df = unit_df[unit_df["setting"] == subtask]
        _check_exact_seeds(unit, subtask, w_df)
        for seed in OFFICIAL_SEEDS:
            s_df = w_df[w_df["seed"] == seed]
            if set(s_df["group"]) != {"all"}:
                raise ValueError(
                    f"Unit {unit} ({subtask}, seed={seed}) group must be 'all'"
                )
            if set(s_df["metric"]) != set(FD_METRICS):
                raise ValueError(
                    f"Unit {unit} ({subtask}, seed={seed}) missing FD metrics: "
                    f"{sorted(set(FD_METRICS) - set(s_df['metric']))}"
                )
            n_rows = int(s_df["n"].iloc[0])
            n_pos = int(s_df["n_aux"].iloc[0])
            if enforce_official_counts and (n_rows, n_pos) != FD_EXPECTED_COUNTS:
                raise ValueError(
                    f"Unit {unit} ({subtask}, seed={seed}) has (n, n_pos)={(n_rows, n_pos)}, "
                    f"expected {FD_EXPECTED_COUNTS}"
                )
            thr_strs = set(s_df["threshold"].tolist())
            if len(thr_strs) != 1 or not next(iter(thr_strs)):
                raise ValueError(
                    f"Unit {unit} ({subtask}, seed={seed}) must record one explicit threshold"
                )
            _check_finite_threshold(
                float(next(iter(thr_strs))), context=f"{unit} {subtask} seed={seed}"
            )

            by_m = s_df.set_index("metric")["value"]
            prec = float(by_m["precision"])
            rec = float(by_m["recall"])
            f1 = float(by_m["f1"])
            exp_f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            if abs(f1 - exp_f1) > 1e-4:
                raise ValueError(
                    f"Unit {unit} ({subtask}, seed={seed}) failed F1 invariant: "
                    f"f1={f1:.6f} vs 2*P*R/(P+R)={exp_f1:.6f}"
                )
    _check_determinism(unit, unit_df, deterministic=deterministic)


def _check_exact_seeds(unit: str, setting: str, df: pd.DataFrame) -> None:
    got = tuple(sorted(set(df["seed"].tolist())))
    if got != OFFICIAL_SEEDS:
        raise ValueError(
            f"Unit {unit} ({setting}) must include all 5 official seeds {list(OFFICIAL_SEEDS)}, got {list(got)}"
        )


def _check_determinism(
    unit: str, unit_df: pd.DataFrame, *, deterministic: bool
) -> None:
    if not deterministic:
        return
    spread = (
        unit_df.groupby(["setting", "group", "metric"])["value"].std(ddof=1).fillna(0.0)
    )
    if (spread > 1e-9).any():
        raise ValueError(
            f"Unit {unit} is marked deterministic=true, so all 5 seed rows must have identical values"
        )


# =============================================================================
# Internal: compilation from per-seed raw metrics to Space CSVs
# =============================================================================


def _compile_intrinsic_model(
    task: str, model_name: str, unit_df: pd.DataFrame
) -> list[dict[str, Any]]:
    pair_metrics = (
        ("auprc_macro", "auroc_macro") if task == "ep" else ("auprc", "auroc")
    )
    thresh_metrics = (
        ("precision_macro", "recall_macro", "f1_macro", "accuracy_micro")
        if task == "ep"
        else ("precision", "recall", "f1", "accuracy")
    )
    pair_df = unit_df[unit_df["group"].isin(("datadog", "uber"))]
    rows: list[dict[str, Any]] = []

    for metric in pair_metrics:
        m_sub = pair_df[pair_df["metric"] == metric]
        for (train_src, test_src), pair_label in PAIR_RENAME.items():
            vals = m_sub[
                (m_sub["setting"] == train_src) & (m_sub["group"] == test_src)
            ]["value"].to_numpy(dtype=float)
            mean_v, std_v = _mean_std(vals)
            rows.append(
                {
                    "model": model_name,
                    "view": "source_pairs",
                    "setting": pair_label,
                    "metric": metric,
                    "mean": mean_v,
                    "std": std_v,
                    "n_seeds": len(vals),
                }
            )

    for metric in thresh_metrics:
        public_metric = "accuracy" if metric == "accuracy_micro" else metric
        per_seed_means = (
            pair_df[pair_df["metric"] == metric]
            .groupby("seed")["value"]
            .mean()
            .to_numpy(dtype=float)
        )
        mean_v, std_v = _mean_std(per_seed_means)
        rows.append(
            {
                "model": model_name,
                "view": "threshold_avg",
                "setting": "4-Pair Average",
                "metric": public_metric,
                "mean": mean_v,
                "std": std_v,
                "n_seeds": len(per_seed_means),
            }
        )
    return rows


def _compile_tr_model(
    model_name: str, budget: int, unit_df: pd.DataFrame
) -> list[dict[str, Any]]:
    derived_seed_rows: list[dict[str, Any]] = []
    for seed in OFFICIAL_SEEDS:
        s_df = unit_df[unit_df["seed"] == seed]
        counts = {
            grp: (
                int(s_df[s_df["group"] == grp]["n"].iloc[0]),
                int(s_df[s_df["group"] == grp]["n_aux"].iloc[0]),
            )
            for grp in TR_GROUPS
        }
        piv = s_df.pivot(index="group", columns="metric", values="value")
        for metric in TR_SPACE_METRICS:
            w_idx = 0 if metric in TR_GRADED_METRICS else 1
            micro_val = float(piv.loc["all", metric])

            detailed_vals: list[float] = []
            for raw_g, label_g in TR_SUBTAXONOMY_LABELS:
                val = float(piv.loc[raw_g, metric])
                detailed_vals.append(val)
                derived_seed_rows.append(
                    {
                        "taxonomy_view": "detailed",
                        "setting": label_g,
                        "metric": metric,
                        "seed": seed,
                        "value": val,
                    }
                )
            derived_seed_rows.append(
                {
                    "taxonomy_view": "detailed",
                    "setting": "Micro Avg.",
                    "metric": metric,
                    "seed": seed,
                    "value": micro_val,
                }
            )
            derived_seed_rows.append(
                {
                    "taxonomy_view": "detailed",
                    "setting": "Macro Avg.",
                    "metric": metric,
                    "seed": seed,
                    "value": float(np.mean(detailed_vals)),
                }
            )

            w_ss = counts["single-span"][w_idx]
            w_lg = counts["logical"][w_idx]
            ns_val = (
                float(piv.loc["single-span", metric]) * w_ss
                + float(piv.loc["logical", metric]) * w_lg
            ) / (w_ss + w_lg)

            w_st = counts["structural"][w_idx]
            w_hy = counts["hybrid"][w_idx]
            st_val = (
                float(piv.loc["structural", metric]) * w_st
                + float(piv.loc["hybrid", metric]) * w_hy
            ) / (w_st + w_hy)

            tl_val = float(piv.loc["trace-level", metric])
            for grp_label, grp_val in (
                ("Non-structural", ns_val),
                ("Structural", st_val),
                ("Trace-level", tl_val),
                ("Micro Avg.", micro_val),
                ("Macro Avg.", float(np.mean([ns_val, st_val, tl_val]))),
            ):
                derived_seed_rows.append(
                    {
                        "taxonomy_view": "grouped",
                        "setting": grp_label,
                        "metric": metric,
                        "seed": seed,
                        "value": grp_val,
                    }
                )

    seed_table = pd.DataFrame(derived_seed_rows)
    out_rows: list[dict[str, Any]] = []
    for (tax_view, setting, metric), grp in seed_table.groupby(
        ["taxonomy_view", "setting", "metric"], sort=True
    ):
        vals = grp["value"].to_numpy(dtype=float)
        mean_v, std_v = _mean_std(vals)
        out_rows.append(
            {
                "model": model_name,
                "budget": budget,
                "taxonomy_view": tax_view,
                "setting": setting,
                "metric": metric,
                "mean": mean_v,
                "std": std_v,
                "n_seeds": len(vals),
            }
        )
    return out_rows


def _compile_fd_model(
    model_name: str, track: str, unit_df: pd.DataFrame
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metric in ("auprc", "auroc"):
        m_sub = unit_df[unit_df["metric"] == metric]
        for window in FD_WINDOWS:
            vals = m_sub[m_sub["setting"] == window]["value"].to_numpy(dtype=float)
            mean_v, std_v = _mean_std(vals)
            rows.append(
                {
                    "model": model_name,
                    "track": track,
                    "view": "windows",
                    "setting": window,
                    "metric": metric,
                    "mean": mean_v,
                    "std": std_v,
                    "n_seeds": len(vals),
                }
            )

    for metric in ("precision", "recall", "f1", "accuracy"):
        per_seed_means = (
            unit_df[unit_df["metric"] == metric]
            .groupby("seed")["value"]
            .mean()
            .to_numpy(dtype=float)
        )
        mean_v, std_v = _mean_std(per_seed_means)
        rows.append(
            {
                "model": model_name,
                "track": track,
                "view": "threshold_avg",
                "setting": "4-Window Average",
                "metric": metric,
                "mean": mean_v,
                "std": std_v,
                "n_seeds": len(per_seed_means),
            }
        )
    return rows


def _compute_overall_ranks(
    models: pd.DataFrame,
    ep: pd.DataFrame,
    lb: pd.DataFrame,
    tr: pd.DataFrame,
    fd: pd.DataFrame,
) -> pd.DataFrame:
    encoder_names = models.loc[models["role"] == "encoder", "model"].tolist()
    if not encoder_names or ep.empty or lb.empty or tr.empty or fd.empty:
        return pd.DataFrame(
            columns=[
                "model",
                "lb",
                "ep",
                "tr",
                "fd",
                "intrinsic",
                "extrinsic",
                "overall",
            ]
        )

    def pivot_complete(df: pd.DataFrame, expected_cols: int) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()
        piv = df[df["model"].isin(encoder_names)].pivot(
            index="model", columns="setting", values="mean"
        )
        if piv.shape[1] != expected_cols:
            return pd.DataFrame()
        return piv.dropna(how="any")

    ep_piv = pivot_complete(
        ep[(ep["view"] == "source_pairs") & (ep["metric"] == "auprc_macro")], 4
    )
    lb_piv = pivot_complete(
        lb[(lb["view"] == "source_pairs") & (lb["metric"] == "auprc")], 4
    )
    tr_piv = pivot_complete(
        tr[
            (tr["budget"] == 1)
            & (tr["taxonomy_view"] == "grouped")
            & (tr["metric"] == "map_10")
            & (tr["setting"].isin(["Non-structural", "Structural", "Trace-level"]))
        ],
        3,
    )
    fd_piv = pivot_complete(
        fd[
            (fd["track"] == "trace_time_series")
            & (fd["view"] == "windows")
            & (fd["metric"] == "auprc")
        ],
        4,
    )

    complete = [
        m
        for m in encoder_names
        if m in ep_piv.index
        and m in lb_piv.index
        and m in tr_piv.index
        and m in fd_piv.index
    ]
    if not complete:
        return pd.DataFrame(
            columns=[
                "model",
                "lb",
                "ep",
                "tr",
                "fd",
                "intrinsic",
                "extrinsic",
                "overall",
            ]
        )

    ranks = pd.DataFrame(index=complete)
    ranks["lb"] = (
        lb_piv.loc[complete].rank(ascending=False, method="average").mean(axis=1)
    )
    ranks["ep"] = (
        ep_piv.loc[complete].rank(ascending=False, method="average").mean(axis=1)
    )
    ranks["tr"] = (
        tr_piv.loc[complete].rank(ascending=False, method="average").mean(axis=1)
    )
    ranks["fd"] = (
        fd_piv.loc[complete].rank(ascending=False, method="average").mean(axis=1)
    )
    ranks["intrinsic"] = ranks[["lb", "ep"]].mean(axis=1)
    ranks["extrinsic"] = ranks[["tr", "fd"]].mean(axis=1)
    ranks["overall"] = ranks[["intrinsic", "extrinsic"]].mean(axis=1)
    return ranks.reset_index(names="model")


# =============================================================================
# Internal: small utilities
# =============================================================================


def _finalize_seed_metrics_df(df: pd.DataFrame) -> pd.DataFrame:
    unit_rank = {u: idx for idx, u in enumerate(SUBMISSION_UNITS)}
    out = df.copy()
    out["unit"] = out["unit"].astype(str)
    out["seed"] = out["seed"].astype(int)
    out["setting"] = out["setting"].astype(str)
    out["group"] = out["group"].astype(str)
    out["n"] = out["n"].astype(int)
    out["n_aux"] = out["n_aux"].astype(str)
    out["threshold"] = out["threshold"].astype(str)
    out["metric"] = out["metric"].astype(str)
    out["value"] = out["value"].astype(float).round(8)
    out["_u_ord"] = out["unit"].map(unit_rank)
    out = out.sort_values(["_u_ord", "setting", "seed", "group", "metric"]).drop(
        columns=["_u_ord"]
    )
    return out.loc[:, list(SEED_METRICS_COLUMNS)].reset_index(drop=True)


def _mean_std(vals: np.ndarray) -> tuple[float, float]:
    mean_v = round(float(np.mean(vals)), 6)
    std_v = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 6)
    if std_v == 0.0:
        std_v = 0.0
    return mean_v, std_v


def _extract_pred_spec(unit_spec: Any) -> str:
    if isinstance(unit_spec, str):
        return unit_spec
    if isinstance(unit_spec, Mapping) and isinstance(unit_spec.get("predictions"), str):
        return str(unit_spec["predictions"])
    raise ValueError(
        f"Unit spec must be a prediction path string or a mapping with 'predictions', got {unit_spec!r}"
    )


def _resolve_path(base_dir: Path, raw_path: str) -> Path:
    candidate = Path(raw_path)
    resolved = candidate if candidate.is_absolute() else (base_dir / candidate)
    if not resolved.is_file():
        raise FileNotFoundError(f"Prediction file not found: {resolved}")
    return resolved


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _slugify(name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return cleaned


def _format_params_label(params_count: int, *, role: str) -> str:
    if role == "baseline":
        return "-"
    if params_count == 0:
        return "0"
    if params_count >= 1_000_000_000:
        val = params_count / 1_000_000_000
        return f"{int(val)}B" if val.is_integer() else f"{val:.2f}B"
    if params_count >= 1_000_000:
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


def _installed_sdk_version() -> str:
    try:
        return pkg_version("iditarod")
    except PackageNotFoundError:
        return "0.1.0"
