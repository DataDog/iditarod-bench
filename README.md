# Iditarod

<p align="center">
  <a href="https://www.python.org/downloads/">
    <img src="https://img.shields.io/badge/python-3.12-blue.svg" alt="Python 3.12">
  </a>
</p>

A benchmark for learning from distributed traces, with four tasks.

## Installation

We strongly recommend [uv](https://docs.astral.sh/uv/getting-started/installation/) for this project. If needed, install it on macOS or Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

From the repository root, this creates `.venv` and installs the project and its locked dependencies:

```bash
uv sync --locked
```

`uv run` uses this environment without manual activation.

Optional FlashAttention is available with `uv sync --locked --group gpu` in a compatible Linux/CUDA build environment.

## Overview

### Datasets

Datasets are hosted for review purposes at https://iditarod-iclr-27.s3.us-east-1.amazonaws.com/.

```text
iditarod-iclr-27/
├── ErrorPattern/
│   └── v0.4.0/
│       ├── datadog/
│       │   ├── labels/
│       │   │   ├── train.parquet
│       │   │   └── test.parquet
│       │   └── traces/
│       │       └── traces.parquet
│       └── uber/
│           ├── labels/
│           │   ├── train.parquet
│           │   └── test.parquet
│           └── traces/
│               └── traces.parquet
├── LatencyBottleneck/
│   └── v0.2.2/
│       ├── datadog/
│       │   ├── labels/
│       │   │   ├── train.parquet
│       │   │   └── test.parquet
│       │   └── traces/
│       │       └── traces.parquet
│       └── uber/
│           ├── labels/
│           │   ├── train.parquet
│           │   └── test.parquet
│           └── traces/
│               └── traces.parquet
├── TraceRetrieval/
│   └── v0.2.3/
│       ├── corpus/
│       │   └── traces.parquet
│       ├── queries/
│       │   └── queries.parquet
│       └── qrels/
│           ├── B1/
│           │   ├── train.parquet
│           │   └── test.parquet
│           └── B3/
│               ├── train.parquet
│               └── test.parquet
└── FaultyDeployment/
    └── v0.7.0/
        ├── FD-30s/
        │   ├── labels/
        │   │   ├── train.parquet
        │   │   └── test.parquet
        │   ├── time_series/
        │   │   └── time_series.parquet
        │   └── traces/
        │       └── <instance_id>.parquet
        ├── FD-1m/
        │   ├── labels/
        │   │   ├── train.parquet
        │   │   └── test.parquet
        │   ├── time_series/
        │   │   └── time_series.parquet
        │   └── traces/
        │       └── <instance_id>.parquet
        ├── FD-5m/
        │   ├── labels/
        │   │   ├── train.parquet
        │   │   └── test.parquet
        │   ├── time_series/
        │   │   └── time_series.parquet
        │   └── traces/
        │       └── <instance_id>.parquet
        └── FD-10m/
            ├── labels/
            │   ├── train.parquet
            │   └── test.parquet
            ├── time_series/
            │   └── time_series.parquet
            └── traces/
                └── <instance_id>.parquet
```

#### Read one file

Files can be read individually over HTTPS. For example:

```python
import pandas as pd

traces = pd.read_parquet(
    path="https://iditarod-iclr-27.s3.us-east-1.amazonaws.com/ErrorPattern/v0.4.0/datadog/traces/traces.parquet"
)
print(traces.head())
```

#### Download everything

The full bucket is about **356 GB**. If you have enough disk space and bandwidth, download it without AWS credentials:

```bash
aws s3 sync s3://iditarod-iclr-27/ ./iditarod-iclr-27/ --no-sign-request
```

### Code and runs

```text
.
├── iditarod/   # Dataset loaders and evaluators
├── baselines/  # Reference models, training and prediction
├── configs/    # YAML recipes
└── scripts/    # Task batch launchers
```

- **Recipes:** one YAML per run in `configs/<task>/`. `--print-config` previews the resolved settings without training.
- **Batches:** each task script runs all its recipes sequentially over seeds **13, 75, 142, 271, 404**. `--dry-run` prints commands without running them.
- **Outputs:** `results/` holds `config.yaml`, `metrics.csv`, `predictions.csv` and any training history/checkpoints. `--output-dir DIR` selects another directory.

## EP: Error Pattern

Classifies traces as isolated errors, propagated errors or no error. Propagation follows consecutive error parent-child chains. Probability columns follow **isolated, propagated, no_error** order.

### Load dataset

`train_source` and each `test_sources` value can be `datadog` or `uber`. The loader reads labels by default. Set `load_traces=True` to include traces:

```python
from iditarod.intrinsic.error_pattern.data import load_error_task_data

data = load_error_task_data(
    task="ep", train_source="datadog", test_sources=["datadog", "uber"],
    load_traces=False,
)
```

### Run baselines

```bash
uv run python -m baselines train --config configs/ep/gin.yaml --seed 13
uv run bash scripts/run_ep.sh --dry-run
```

## LB: Latency Bottleneck

Predicts whether a non-root critical-path span has exclusive time strictly greater than half the root duration. Probability columns follow **no_bottleneck, has_bottleneck** order. Learned recipes use root-service-disjoint validation.

### Load dataset

`train_source` and each `test_sources` value can be `datadog` or `uber`. The loader reads labels by default. Set `load_traces=True` to include traces:

```python
from iditarod.intrinsic.latency_bottleneck.data import load_latency_bottleneck_data

data = load_latency_bottleneck_data(
    task="lb", train_source="datadog", test_sources=["datadog", "uber"],
    load_traces=False,
)
```

### Run baselines

```bash
uv run python -m baselines train --config configs/lb/gin.yaml --seed 13
uv run bash scripts/run_lb.sh --dry-run
```

## TR: Trace Retrieval

Ranks traces for a natural-language query using relevance from budgeted query relaxation, with **B=1** or **B=3**.

### Load dataset

`B` can be `1` or `3`. The loader reads the trace corpus, queries and the selected budget's qrels:

```python
from iditarod.tr.data import load_tr_data

data = load_tr_data(B=1)
print(data["test_qrels"].head())
```

### Run baselines

Recipes in `configs/tr/` are grouped into `zeroshot`, `probing` and `finetune`. `--B` selects the query budget.

```bash
uv run python -m baselines train --config configs/tr/finetune/gin.yaml --seed 13 --B 1
uv run bash scripts/run_tr.sh --B 1 --dry-run
```

## FD: Faulty Deployment

Predicts faulty deployments from time series and trace bags for baseline pre-deployment, baseline post-deployment and new-version post-deployment, using one selected observation window.

### Load dataset

`subtask` can be `FD-30s`, `FD-1m`, `FD-5m` or `FD-10m`. The loader reads labels and time series, with traces loaded per instance:

```python
from iditarod.fd.data import load_fd_data, load_instance_traces

data = load_fd_data(subtask="FD-30s")
instance_id = str(data["train_labels"]["instance_id"].iloc[0])
spans = load_instance_traces(
    subtask="FD-30s", instance_id=instance_id, columns=["trace_id", "span_id"]
)
```

### Run baselines

Recipes in `configs/fd/` are grouped into `time_series_only`, `trace_only`, `trace_time_series` and `ablations`. `--subtask` selects the FD window.

```bash
uv run python -m baselines train --config configs/fd/trace_only/gin.yaml --seed 13 --subtask FD-30s
uv run bash scripts/run_fd.sh --subtask FD-30s --dry-run
```

> [!WARNING]
> On macOS, LightGBM requires OpenMP (`brew install libomp`).
> Conflicting OpenMP runtimes can cause crashes. See the [LightGBM FAQ](https://lightgbm.readthedocs.io/en/latest/FAQ.html).