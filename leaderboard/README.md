# Submitting to the Iditarod Leaderboard

External encoder entries for the [Iditarod Leaderboard](https://huggingface.co/spaces/Datadog/Iditarod) live under `leaderboard/encoders/`. To submit an encoder, evaluate your predictions across the five official seeds (`13, 75, 142, 271, 404`) with `iditarod.eval.evaluate_predictions(..., strict=True)`, validate your folder locally with `leaderboard/validate.py`, and [open a Leaderboard Submission Pull Request](https://github.com/DataDog/iditarod-bench/compare?expand=1&template=leaderboard_submission.md).

## 1. Benchmark Rules

- **Five official seeds:** Report every stochastic result across seeds `13, 75, 142, 271, 404`. Parameter-free deterministic encoders may set `deterministic: true` (`std = 0.0`).
- **Partial vs. Overall coverage:**
  - **Partial submissions:** You may submit any non-empty subset of tasks, a single budget on `TR` (`B=1` or `B=3`), or a single modality track on `FD` (`trace_time_series` or `trace_only`). Covered units appear in their respective task tabs without shifting **Overall** ranks.
  - **Overall tab:** Entering the **Overall** ranking requires a single general-purpose trace encoder architecture covering all four canonical units: `ep`, `lb`, `tr` (`B=1`), and `fd` (`trace_time_series`).
- **Strict test coverage:** Every submitted CSV must come from `evaluate_predictions(..., strict=True)` (`0` missing or extra test IDs).
- **Reproducibility link:** Include a public `url` pointing to your code, model weights, or technical report.

> [!WARNING]
> On `EP`, `LB`, and `TR`, each shared `traces.parquet` table stores spans for both `train` and `test` traces (separated by `labels/{train,test}.parquet` or `qrels/B{1,3}/{train,test}.parquet`). Filter by `train` trace IDs before any self-supervised pretraining, vocabulary construction, or feature normalization so test traces are never leaked.

## 2. Folder Layout (`leaderboard/encoders/<your-encoder>/`)

Create a lowercase slug folder under `leaderboard/encoders/` containing `metadata.yaml` and one CSV per covered task (`ep.csv`, `lb.csv`, `tr.csv`, `fd.csv`), following reference entries such as [dagnn](encoders/dagnn) or [qwen3-4b](encoders/qwen3-4b):

```text
leaderboard/encoders/my-encoder/
├── metadata.yaml
├── ep.csv          # optional if not evaluated on EP
├── lb.csv          # optional if not evaluated on LB
├── tr.csv          # optional if not evaluated on TR
└── fd.csv          # optional if not evaluated on FD
```

### `metadata.yaml`

```yaml
name: MyEncoder
input_format: DAG              # Text | DAG | Graph | Set | Call-path
subfamily: DAG Transformer     # e.g. Language Model, MPNN, Graph Transformer, Set Network
pretrained: false              # true if initialized from external pretrained weights, else false
params_count: 1500000          # encoder backbone parameter count (excluding task heads)
output_dim: 128
url: https://github.com/example-org/my-encoder
config_summary: "layers: 4, heads: 8, pool: mean"  # optional
```

### Task CSVs

Each task CSV keeps the exact columns returned by `iditarod.eval.evaluate_predictions(..., strict=True)`, with run identifiers prepended:

| File | Prepended Columns | Required Runs per Seed (`13, 75, 142, 271, 404`) |
| --- | --- | --- |
| `ep.csv` | `train_source, seed` | Both `train_source` splits (`datadog`, `uber`), each evaluated on both `datadog` and `uber` test splits |
| `lb.csv` | `train_source, seed` | Both `train_source` splits (`datadog`, `uber`), each evaluated on both `datadog` and `uber` test splits |
| `tr.csv` | `B, seed` | `B=1`, `B=3`, or both, scoring all candidate `(query_id, trace_id)` pairs in `qrels/B{1,3}/test.parquet` |
| `fd.csv` | `track, subtask, seed` | `trace_time_series`, `trace_only`, or both, across all four windows (`FD-30s`, `FD-1m`, `FD-5m`, `FD-10m`) |

Example exporting `ep.csv` (same structure for `lb.csv`):

```python
import pandas as pd
from iditarod.eval import evaluate_predictions

rows = []
for train_source in ("datadog", "uber"):
    for seed in (13, 75, 142, 271, 404):
        df = evaluate_predictions(
            task="ep",
            predictions=f"runs/ep_{train_source}_s{seed}/predictions.csv",
            strict=True,
        )
        df.insert(0, "seed", seed)
        df.insert(0, "train_source", train_source)
        rows.append(df)
pd.concat(rows, ignore_index=True).to_csv("leaderboard/encoders/my-encoder/ep.csv", index=False)
```

Example exporting `tr.csv`:

```python
import pandas as pd
from iditarod.eval import evaluate_predictions

rows = []
for seed in (13, 75, 142, 271, 404):
    df = evaluate_predictions(
        task="tr",
        B=1,
        predictions=f"runs/tr_b1_s{seed}/predictions.csv",
        strict=True,
    )
    df.insert(0, "seed", seed)
    df.insert(0, "B", 1)
    rows.append(df)
pd.concat(rows, ignore_index=True).to_csv("leaderboard/encoders/my-encoder/tr.csv", index=False)
```

## 3. Validate Locally and Open a Pull Request

Run the offline validator from the repository root to verify all schemas, seed counts, and metric invariants, and preview your Leaderboard scores:

```bash
python leaderboard/validate.py leaderboard/encoders/my-encoder
```

Then [open a Pull Request using the Leaderboard Submission template](https://github.com/DataDog/iditarod-bench/compare?expand=1&template=leaderboard_submission.md) adding `leaderboard/encoders/my-encoder/` and paste the validator preview into the PR description.
