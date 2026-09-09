"""Train one local baseline from a flat YAML recipe.

    python -m baselines train --config configs/tr/probing/minilm.yaml
"""
import argparse
from dataclasses import asdict
import logging
import os
import warnings

# Pin cuBLAS workspace BEFORE any torch import to enable deterministic GEMM
# selection (paired with Trainer(deterministic="warn")). Set early so it is
# present when CUDA/cuBLAS first initialize in worker libraries below.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import lightning as L
from rich.logging import RichHandler
import yaml

from baselines.config import Config, load_config
from baselines.fd.train import run as run_fd
from baselines.intrinsic.train import run as run_intrinsic
from baselines.tr.train import run as run_tr
from iditarod.config import FD_SUBTASKS

logger = logging.getLogger(__name__)


class _SingleConfig(argparse.Action):
    def __call__(self, parser, namespace, value, option_string=None):
        if getattr(namespace, self.dest) is not None:
            parser.error("--config accepts exactly one YAML path")
        setattr(namespace, self.dest, value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local IDITAROD baselines", allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("train", allow_abbrev=False)
    p.add_argument("--config", required=True, action=_SingleConfig, help="Path to one YAML recipe")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--B", type=int, choices=(1, 3), default=None, help="TR budget multiplier")
    p.add_argument("--subtask", choices=tuple(FD_SUBTASKS), default=None, help="FD observation window")
    p.add_argument("--output-dir", default=None, help="Exact local output directory")
    p.add_argument("--data-root", default=None, help="Local public dataset tree")
    p.add_argument("--offline", dest="download", action="store_false", default=None,
                   help="Use local dataset files only")
    p.add_argument("--print-config", action="store_true",
                   help="Print defaults + YAML + CLI selections without training or downloads")
    p.add_argument("--run-name-suffix", default=None,
                   help="Append to the YAML suffix in auto-generated run names (e.g. recipe and seed)")
    return parser


def override_config_from_cli(config: Config, args: argparse.Namespace) -> None:
    """Override config fields with explicitly provided CLI arguments."""
    if args.B is not None and config.task != "tr":
        raise ValueError("--B requires a TR recipe")
    if args.subtask is not None and config.task != "fd":
        raise ValueError("--subtask requires an FD recipe")
    if args.output_dir is not None:
        config.output_dir = args.output_dir
    has_overrides = False
    for name in ("B", "subtask", "seed"):
        value = getattr(args, name)
        if value is not None:
            setattr(config, name, value)
            has_overrides = True
    for name in ("data_root", "download"):
        value = getattr(args, name)
        if value is not None:
            setattr(config.data, name, value)
            has_overrides = True
    if args.run_name_suffix is not None:
        base = config.run_name_suffix
        config.run_name_suffix = f"{base}_{args.run_name_suffix}" if base else args.run_name_suffix
        has_overrides = True
    if has_overrides and not config.run_name_was_explicit:
        config.run_name = None
    config.__post_init__()


def run(config: Config) -> dict[str, float]:
    """Seed, train/predict locally and return headline task metrics."""
    L.seed_everything(config.seed, workers=True)
    if config.task == "tr":
        run_task = run_tr
    elif config.task == "fd":
        run_task = run_fd
    elif config.task in ("ep", "lb"):
        run_task = run_intrinsic
    else:
        raise NotImplementedError(f"Task {config.task!r} not supported")
    return run_task(config)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        datefmt="[%H:%M]",
        handlers=[RichHandler(rich_tracebacks=True, markup=False)],
    )
    logging.getLogger("urllib3.connectionpool").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", message=".*barrier.*device under current context.*")

    parser = build_parser()
    args = parser.parse_args()
    config = load_config(args.config)
    override_config_from_cli(config, args)
    if args.print_config:
        print(yaml.safe_dump(asdict(config), sort_keys=False))
        return

    # Native DDP children re-execute this CLI and inherit the parent's run name.
    # Config uses the originating PID to distinguish children from later local runs.
    parent_pid = os.environ.get("IDITAROD_RUN_PID")
    inherited = bool(parent_pid) and parent_pid != str(os.getpid())
    os.environ["IDITAROD_RUN_NAME"] = config.run_name
    logger.info(
        "Experiment: %s / %s | task=%s arch=%s",
        config.experiment_name, config.run_name, config.task, config.model.architecture,
    )
    try:
        run(config)
    finally:
        if not inherited:
            for key in ("IDITAROD_RUN_NAME", "IDITAROD_RUN_PID"):
                os.environ.pop(key, None)


if __name__ == "__main__":
    main()
