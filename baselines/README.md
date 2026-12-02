# Reproducing Paper Baselines

## Environment Setup

We recommend [uv](https://docs.astral.sh/uv/getting-started/installation/) to install the locked Python 3.12 baseline environment from the repository root:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```bash
uv sync --locked
```

`uv run` uses `.venv` without manual activation. Optional FlashAttention is available with `uv sync --locked --group gpu` in a compatible Linux/CUDA build environment.

## Repository Layout

```text
.
├── iditarod/   # Dataset loaders, evaluators and CLI
├── baselines/  # Reference models, training and prediction
├── configs/    # YAML recipes
└── scripts/    # Task batch launchers
```

- **Recipes:** one YAML per run in `configs/<task>/` (`zeroshot`, `probing`, and `finetune` under `configs/tr/`, and `time_series_only`, `trace_only`, `trace_time_series`, and `ablations` under `configs/fd/`). `--print-config` previews the resolved settings without training.
- **Batches:** each task script runs all its recipes sequentially over seeds **13, 75, 142, 271, 404**. `--dry-run` prints commands without running them.
- **Outputs:** `results/` holds `config.yaml`, `metrics.csv`, `predictions.csv` and any training history/checkpoints. `--output-dir DIR` selects another directory.

## Commands

Run from the repository root:

```bash
uv run python -m baselines train --config configs/ep/gin.yaml --seed 13
uv run python -m baselines train --config configs/lb/gin.yaml --seed 13
uv run python -m baselines train --config configs/tr/finetune/gin.yaml --seed 13 --B 1
uv run python -m baselines train --config configs/fd/trace_only/gin.yaml --seed 13 --subtask FD-30s

uv run bash scripts/run_ep.sh --dry-run
uv run bash scripts/run_lb.sh --dry-run
uv run bash scripts/run_tr.sh --B 1 --dry-run
uv run bash scripts/run_fd.sh --subtask FD-30s --dry-run
```

> [!WARNING]
> EmbeddingGemma is gated on Hugging Face: you must already have access under the Gemma terms and authenticate your environment.

> [!WARNING]
> On macOS, LightGBM requires OpenMP (`brew install libomp`).
> Conflicting OpenMP runtimes can cause crashes. See the [LightGBM FAQ](https://lightgbm.readthedocs.io/en/latest/FAQ.html).
