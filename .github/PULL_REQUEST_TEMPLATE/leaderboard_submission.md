## Encoder Summary

- **Folder:** `leaderboard/encoders/<your-encoder>/`
- **Public URL (code, weights, or technical report):** `https://...`

## Submission Checklist

- [ ] Evaluated across all five official seeds (`13, 75, 142, 271, 404`) with `iditarod.eval.evaluate_predictions(..., strict=True)` (`0` missing or extra test IDs).
- [ ] Filtered `traces.parquet` by `train` trace IDs before any self-supervised pretraining, vocabulary construction, or feature normalization (no test trace leakage).
- [ ] Passed offline validation locally with `python leaderboard/validate.py leaderboard/encoders/<your-encoder>`.

## Validator Preview

```text
Paste the terminal output of `python leaderboard/validate.py leaderboard/encoders/<your-encoder>` here.
```
