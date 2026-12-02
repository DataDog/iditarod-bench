<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/iditarod-logo-dark.png">
    <img alt="Iditarod: Multi-task benchmark for trace modeling" src="assets/iditarod-logo-light.png" width="680">
  </picture>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img alt="Python 3.12" src="assets/python-badge.svg"></a>&nbsp;<a href="LICENSE"><img alt="License: Apache-2.0" src="assets/license-badge.svg"></a>&nbsp;<a href="https://huggingface.co/collections/Datadog/iditarod-6b0e712b8d31eaa7c4ff7fc0"><img alt="Iditarod Collection" src="assets/collection-badge.svg"></a>&nbsp;<a href="https://huggingface.co/spaces/Datadog/Iditarod"><img alt="Iditarod Leaderboard" src="assets/leaderboard-badge.svg"></a>
</p>

# Iditarod

A multi-task benchmark for representation learning and machine learning on distributed execution traces across four operational tasks: Error Pattern (`EP`), Latency Bottleneck (`LB`), Trace Retrieval (`TR`), and Faulty Deployment (`FD`).

<p align="center">
  <img alt="Overview of the four Iditarod tasks" src="assets/iditarod-all-tasks.png" width="820">
</p>

## Benchmark Tasks and Datasets

All four released datasets are hosted on Hugging Face in the [Iditarod Collection](https://huggingface.co/collections/Datadog/iditarod-6b0e712b8d31eaa7c4ff7fc0). Each dataset card documents its Parquet layout, column schemas, and task-specific quickstart:

| Task | Hugging Face Dataset | Splits and Axes | Size |
| --- | --- | --- | --- |
| **EP:** Error Pattern | [Datadog/Iditarod-EP](https://huggingface.co/datasets/Datadog/Iditarod-EP) | `datadog` and `uber` (`isolated`, `propagated`, `no_error`) | 0.17 GB |
| **LB:** Latency Bottleneck | [Datadog/Iditarod-LB](https://huggingface.co/datasets/Datadog/Iditarod-LB) | `datadog` and `uber` (`no_bottleneck`, `has_bottleneck`) | 0.08 GB |
| **TR:** Trace Retrieval | [Datadog/Iditarod-TR](https://huggingface.co/datasets/Datadog/Iditarod-TR) | Query relaxation budgets `B=1` and `B=3` | 0.70 GB |
| **FD:** Faulty Deployment | [Datadog/Iditarod-FD](https://huggingface.co/datasets/Datadog/Iditarod-FD) | Observation windows `FD-30s`, `FD-1m`, `FD-5m`, `FD-10m` | 354.7 GB |

## Installation

### Lightweight evaluation SDK and CLI

To load datasets and evaluate model predictions in your own Python 3.12 environment without installing PyTorch or baseline training packages:

```bash
pip install "git+https://github.com/DataDog/iditarod-bench.git"
```

### Full baseline environment

To reproduce the paper baselines, install [uv](https://docs.astral.sh/uv/getting-started/installation/) and sync the locked workspace:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```bash
uv sync --locked
```

`uv run` uses `.venv` without manual activation. Optional FlashAttention is available with `uv sync --locked --group gpu` in a compatible Linux/CUDA build environment.

## Quickstart

### Load data

Every dataset can be loaded directly with Hugging Face `datasets` (see each dataset card above) or through the pinned `iditarod` loaders, which project Parquet columns directly from Hugging Face without persisting raw cache files. On `FD`, `load_instance_traces` fetches a single deployment's trace file on demand without downloading the 355 GB archive:

```python
from iditarod.fd.data import load_fd_data, load_instance_traces
from iditarod.intrinsic.error_pattern.data import load_error_task_data
from iditarod.intrinsic.latency_bottleneck.data import load_latency_bottleneck_data
from iditarod.tr.data import load_tr_data

ep = load_error_task_data(
    task="ep", train_source="datadog", test_sources=["datadog", "uber"], load_traces=True
)
lb = load_latency_bottleneck_data(
    task="lb", train_source="datadog", test_sources=["datadog", "uber"], load_traces=True
)
tr = load_tr_data(B=1)
fd = load_fd_data(subtask="FD-30s")
spans = load_instance_traces(
    subtask="FD-30s", instance_id=str(fd["train_labels"]["instance_id"].iloc[0])
)
```

### Evaluate predictions

Run the official evaluator from the command line on a `predictions.csv` (or `.parquet`) file. Only the test ground-truth labels are fetched from Hugging Face:

```bash
iditarod eval --task ep --predictions predictions.csv
iditarod eval --task lb --predictions predictions.csv --sources datadog uber
iditarod eval --task tr --B 1 --predictions predictions.csv
iditarod eval --task fd --subtask FD-30s --predictions predictions.csv --threshold 0.5
```

Pass `--output metrics.csv` to write the evaluation table to disk, or call `evaluate_predictions` from Python:

```python
from iditarod.eval import evaluate_predictions

metrics = evaluate_predictions(task="ep", predictions="predictions.csv")
```

Expected columns in `predictions.csv`:

| Task | Required Columns | Notes |
| --- | --- | --- |
| `ep` | `trace_id`, `prob_isolated`, `prob_propagated`, `prob_no_error` | Class probabilities summing to `1.0` per test trace |
| `lb` | `trace_id`, `prob_no_bottleneck`, `prob_has_bottleneck` | Class probabilities summing to `1.0` per test trace |
| `tr` | `query_id`, `trace_id`, `score` | Real-valued relevance score per candidate `(query_id, trace_id)` pair |
| `fd` | `instance_id`, `score` | Faulty-deployment score per test deployment (`--threshold` defaults to `0.5` and can be calibrated on a validation split via `iditarod.fd.eval.best_f1_threshold`) |

## Reproducing Paper Baselines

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
