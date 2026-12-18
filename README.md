<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/iditarod-logo-dark.png">
    <img alt="Iditarod: Multi-task benchmark for trace modeling" src="assets/iditarod-logo-light.png" width="680">
  </picture>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img alt="Python 3.12" src="assets/python-badge.svg"></a>&nbsp;<a href="LICENSE"><img alt="License: Apache-2.0" src="assets/license-badge.svg"></a>&nbsp;<a href="https://huggingface.co/collections/Datadog/iditarod-6b0e712b8d31eaa7c4ff7fc0"><img alt="Iditarod Collection" src="assets/collection-badge.svg"></a>&nbsp;<a href="https://huggingface.co/spaces/Datadog/Iditarod"><img alt="Iditarod Leaderboard" src="assets/leaderboard-badge.svg"></a>&nbsp;<a href="https://arxiv.org/abs/2612.29133"><img alt="arXiv:2612.29133" src="assets/arxiv-badge.svg"></a>
</p>

# Iditarod

A multi-task benchmark for representation learning and machine learning on distributed execution traces across four operational tasks: Error Pattern (`EP`), Latency Bottleneck (`LB`), Trace Retrieval (`TR`), and Faulty Deployment (`FD`).

<p align="center">
  <img alt="Overview of the four Iditarod tasks" src="assets/iditarod-all-tasks.png" width="820">
</p>

## Tasks and Datasets

All four datasets are hosted on Hugging Face in the [Iditarod Collection](https://huggingface.co/collections/Datadog/iditarod-6b0e712b8d31eaa7c4ff7fc0). Each dataset card documents its Parquet layout, column schemas, and task-specific examples:

| Task | Hugging Face Dataset | Splits and Axes | Size |
| --- | --- | --- | --- |
| **EP:** Error Pattern | [Datadog/Iditarod-EP](https://huggingface.co/datasets/Datadog/Iditarod-EP) | `datadog` and `uber` (`isolated`, `propagated`, `no_error`) | 0.17 GB |
| **LB:** Latency Bottleneck | [Datadog/Iditarod-LB](https://huggingface.co/datasets/Datadog/Iditarod-LB) | `datadog` and `uber` (`no_bottleneck`, `has_bottleneck`) | 0.08 GB |
| **TR:** Trace Retrieval | [Datadog/Iditarod-TR](https://huggingface.co/datasets/Datadog/Iditarod-TR) | Query relaxation budgets `B=1` and `B=3` | 0.70 GB |
| **FD:** Faulty Deployment | [Datadog/Iditarod-FD](https://huggingface.co/datasets/Datadog/Iditarod-FD) | Observation windows `FD-30s`, `FD-1m`, `FD-5m`, `FD-10m` | 354.7 GB |

## Installation

Install the lightweight `iditarod` evaluation SDK and CLI in any Python 3.12 environment (no PyTorch or baseline training stack required):

```bash
pip install "git+https://github.com/DataDog/iditarod-bench.git"
```

## Evaluate Predictions

Run the official evaluator on a `predictions.csv` file. Only the test ground-truth labels are fetched from Hugging Face:

```bash
iditarod eval --task ep --predictions predictions.csv
iditarod eval --task lb --predictions predictions.csv --sources datadog uber
iditarod eval --task tr --B 1 --predictions predictions.csv
iditarod eval --task fd --subtask FD-30s --predictions predictions.csv --threshold 0.5
```

Inspect all CLI flags and output options (`--output metrics.json`, `--output metrics.csv`, `--strict`, `--offline`):

```bash
iditarod eval --help
```

Or call `evaluate_predictions` from Python:

```python
from iditarod.eval import evaluate_predictions

metrics = evaluate_predictions(task="ep", predictions="predictions.csv")
```

Expected columns in `predictions.csv`:

| Task | Required Columns | Notes |
| --- | --- | --- |
| `ep` | `trace_id`, `prob_isolated`, `prob_propagated`, `prob_no_error` | Class probabilities summing to `1.0` per test trace |
| `lb` | `trace_id`, `score` | Bottleneck probability in `[0, 1]` per test trace |
| `tr` | `query_id`, `trace_id`, `score` | Relevance score for every candidate `(query_id, trace_id)` pair in `test.parquet` |
| `fd` | `instance_id`, `score` | Faulty-deployment score per test deployment (`--threshold` defaults to `0.5` and can be calibrated on a validation split via `iditarod.fd.eval.best_f1_threshold`) |

## Leaderboard Submissions

Reference encoder entries, validation rules, and Pull Request instructions for the [Iditarod Leaderboard](https://huggingface.co/spaces/Datadog/Iditarod) live under `leaderboard/` and are documented in [leaderboard/README.md](leaderboard/README.md).

## Load Datasets

### Hugging Face `datasets`

Every task can be loaded directly with Hugging Face `datasets` without installing `iditarod` (see each dataset card above for task-specific configurations, including lazy `streaming=True` on `FD`):

```python
from datasets import load_dataset

labels = load_dataset("Datadog/Iditarod-EP", "datadog-labels", split="train")  # splits: train, test
traces = load_dataset("Datadog/Iditarod-EP", "datadog-traces", split="traces")
```

### `iditarod` Python loaders

`iditarod` also provides task loaders that project Parquet columns directly from Hugging Face without persisting raw cache files. On `FD`, `load_instance_traces` fetches a single deployment's trace file on demand without scanning the 355 GB archive:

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
instance_id = str(fd["train_labels"]["instance_id"].iloc[0])
traces = load_instance_traces(subtask="FD-30s", instance_id=instance_id)
```

## Paper Baselines

Reference encoders, training recipes (`configs/`), and multi-seed batch scripts (`scripts/`) used in the paper live under `baselines/`. Setup and commands are documented in [baselines/README.md](baselines/README.md).

## Citation

```bibtex
@misc{miccinilli2026iditarodmakesgooddistributed,
      title={Iditarod: What Makes a Good Distributed Trace Representation?},
      author={Hugo Miccinilli and Ben Cohen and Ameet Talwalkar and Othmane Abou-Amal and David Asker and Wassila Ouerdane and Mikhail Khodak},
      year={2026},
      eprint={2612.29133},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.29133},
}
```
