"""Command-line interface for official Iditarod prediction evaluation.

    iditarod eval --task ep --predictions predictions.csv
    iditarod eval --task lb --predictions predictions.csv
    iditarod eval --task tr --B 1 --predictions predictions.csv
    iditarod eval --task fd --subtask FD-30s --predictions predictions.csv
"""

import argparse
import json
from pathlib import Path
from typing import Sequence

import pandas as pd

from iditarod.config import FD_SUBTASKS, HF_DATASET_REPOS, INTRINSIC_SOURCES
from iditarod.eval import evaluate_predictions_report, write_report
from iditarod.fd.eval import print_results as print_fd_results
from iditarod.intrinsic.error_pattern.eval import print_results as print_ep_results
from iditarod.intrinsic.latency_bottleneck.eval import print_results as print_lb_results
from iditarod.leaderboard import (
    build_submission,
    compile_leaderboard_tables,
    discover_submissions,
    format_submission_preview,
)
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
        choices=tuple(sorted(HF_DATASET_REPOS)),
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
        "--strict",
        action="store_true",
        help="Fail with an error if test predictions are incomplete or contain extra IDs",
    )
    p.add_argument(
        "--json",
        action="store_true",
        dest="print_json",
        help="Print structured JSON output to stdout instead of a formatted table",
    )
    p.add_argument(
        "--output",
        default=None,
        help="Optional path to save results (.json, .csv, or .parquet)",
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

    s = sub.add_parser(
        "submit",
        help="Build or validate a Leaderboard submission folder",
        allow_abbrev=False,
    )
    s.add_argument(
        "target",
        help="Path to a submission YAML spec (build mode) or a submission directory (with --check)",
    )
    s.add_argument(
        "--output",
        default=None,
        help="Target submission directory in build mode (default: leaderboard/submissions/<slug>)",
    )
    s.add_argument(
        "--check",
        action="store_true",
        help="Validate existing submission folder(s) offline without reading prediction files",
    )
    s.add_argument(
        "--compile-out",
        default=None,
        help="Optional directory to write compiled Leaderboard CSV tables",
    )
    s.add_argument(
        "--data-root",
        default=None,
        help="Optional local dataset directory override in build mode",
    )
    s.add_argument(
        "--offline",
        dest="download",
        action="store_false",
        default=True,
        help="Require local dataset files without contacting Hugging Face in build mode",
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
    if args.command == "submit":
        if args.check:
            if args.output is not None:
                raise ValueError("--output cannot be combined with --check")
            validated_list = discover_submissions(args.target)
            for item in validated_list:
                print(format_submission_preview(item))
            if args.compile_out is not None:
                compile_leaderboard_tables(validated_list, output_dir=args.compile_out)
        else:
            built = build_submission(
                args.target,
                output_dir=args.output,
                data_root=args.data_root,
                download=args.download,
            )
            print(format_submission_preview(built))
            if args.compile_out is not None:
                compile_leaderboard_tables([built], output_dir=args.compile_out)
        return

    report = evaluate_predictions_report(
        args.task,
        args.predictions,
        sources=args.sources,
        B=args.B,
        subtask=args.subtask,
        threshold=args.threshold,
        strict=args.strict,
        data_root=args.data_root,
        download=args.download,
    )
    if args.print_json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        _print_task_results(
            args.task,
            report.metrics,
            B=args.B,
            subtask=args.subtask,
            label=Path(args.predictions).stem,
        )
    if args.output is not None:
        write_report(report, Path(args.output))


if __name__ == "__main__":
    main()
