"""Command-line interface for official Iditarod prediction evaluation.

    iditarod eval --task ep --predictions predictions.csv
    iditarod eval --task tr --B 1 --predictions predictions.csv
    iditarod eval --task fd --subtask FD-30s --predictions predictions.csv
"""

import argparse
from pathlib import Path
from typing import Sequence

import pandas as pd

from iditarod.config import FD_SUBTASKS, INTRINSIC_SOURCES, TASK_VERSIONS
from iditarod.eval import evaluate_predictions, write_table
from iditarod.fd.eval import print_results as print_fd_results
from iditarod.intrinsic.error_pattern.eval import print_results as print_ep_results
from iditarod.intrinsic.latency_bottleneck.eval import print_results as print_lb_results
from iditarod.tr.eval import print_results as print_tr_results


def build_parser() -> argparse.ArgumentParser:
    """Build the public ``iditarod`` command-line parser."""
    parser = argparse.ArgumentParser(
        prog="iditarod",
        description="Official Iditarod dataset and evaluation CLI",
        allow_abbrev=False,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser(
        "eval",
        help="Evaluate a prediction file (.csv or .parquet) on a task test set",
        allow_abbrev=False,
    )
    p.add_argument(
        "--task",
        required=True,
        choices=tuple(sorted(TASK_VERSIONS)),
        help="Benchmark task identifier",
    )
    p.add_argument(
        "--predictions",
        required=True,
        help="Path to predictions (.csv or .parquet)",
    )
    p.add_argument(
        "--sources",
        nargs="+",
        choices=INTRINSIC_SOURCES,
        default=None,
        help="Test sources to evaluate for EP or LB (default: datadog uber)",
    )
    p.add_argument(
        "--B",
        type=int,
        choices=(1, 3),
        default=None,
        help="Query relaxation budget for TR",
    )
    p.add_argument(
        "--subtask",
        choices=tuple(FD_SUBTASKS),
        default=None,
        help="Observation window for FD",
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Operating-point score threshold for FD (default: 0.5)",
    )
    p.add_argument(
        "--output",
        default=None,
        help="Optional path to save the computed metrics (.csv or .parquet)",
    )
    p.add_argument(
        "--data-root",
        default=None,
        help="Optional local dataset directory override",
    )
    p.add_argument(
        "--offline",
        dest="download",
        action="store_false",
        default=True,
        help="Require local dataset files without contacting Hugging Face",
    )
    return parser


def _print_task_results(
    task: str,
    results_df: pd.DataFrame,
    *,
    B: int | None,
    subtask: str | None,
    label: str,
) -> None:
    if task == "ep":
        print_ep_results(results_df, baseline_name=f"ep/{label}")
    elif task == "lb":
        print_lb_results(results_df, baseline_name=f"lb/{label}")
    elif task == "tr":
        print_tr_results(results_df, baseline_name=f"tr/B{B}/{label}")
    else:
        print_fd_results(results_df, baseline_name=f"{subtask}/{label}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    results_df = evaluate_predictions(
        args.task,
        args.predictions,
        sources=args.sources,
        B=args.B,
        subtask=args.subtask,
        threshold=args.threshold,
        data_root=args.data_root,
        download=args.download,
    )
    _print_task_results(
        args.task,
        results_df,
        B=args.B,
        subtask=args.subtask,
        label=Path(args.predictions).stem,
    )
    if args.output is not None:
        write_table(results_df, Path(args.output))


if __name__ == "__main__":
    main()
