"""Unit tests for leaderboard/validate.py and committed witness entries."""

import importlib.util
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml

from iditarod import io
from iditarod.config import ERROR_TASK_LABELS, FD_SUBTASKS
from iditarod.eval import evaluate_predictions
from iditarod.intrinsic.data import probability_columns

REPO_ROOT = Path(__file__).resolve().parents[1]
LEADERBOARD_DIR = REPO_ROOT / "leaderboard"


def _load_validator():
    spec = importlib.util.spec_from_file_location(
        "leaderboard_validate", LEADERBOARD_DIR / "validate.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


VALIDATE = _load_validator()


def test_committed_witness_entries_validate_and_preview(capsys):
    entries = VALIDATE.validate_target(LEADERBOARD_DIR, enforce_official_counts=True)
    by_slug = {e.slug: e for e in entries}
    for witness in ("bm25", "dagnn", "qwen3-4b", "scpv", "time-series-only"):
        assert witness in by_slug
    assert len(by_slug) >= 29

    assert by_slug["dagnn"].role == "encoder"
    assert by_slug["dagnn"].overall_eligible is True
    assert by_slug["dagnn"].metadata["params_label"] == "0.97M"

    assert by_slug["qwen3-4b"].overall_eligible is True
    assert by_slug["qwen3-4b"].metadata["params_label"] == "4B"

    assert by_slug["scpv"].overall_eligible is True
    assert by_slug["scpv"].metadata["params_label"] == "0"

    assert by_slug["bm25"].role == "baseline"
    assert by_slug["bm25"].overall_eligible is False

    assert by_slug["time-series-only"].role == "baseline"
    assert by_slug["time-series-only"].overall_eligible is False

    VALIDATE.main([str(LEADERBOARD_DIR)])
    out = capsys.readouterr().out
    assert "Entry: DAGNN (dagnn)" in out
    assert f"Validated {len(by_slug)} entry folder(s)" in out


def test_evaluate_predictions_output_maps_directly_to_entry_csvs_and_optional_config_summary(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        io,
        "_read_remote_parquet",
        lambda *a, **k: pytest.fail("Unexpected remote read"),
    )
    data_root = tmp_path / "data"

    def write_gt(task, parts, frame):
        path = io.dataset_path(task, *parts, data_root=data_root)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)

    # Synthetic EP and FD ground truth
    classes = ERROR_TASK_LABELS["ep"]
    for src in ("datadog", "uber"):
        write_gt(
            "ep",
            (src, "labels", "test.parquet"),
            pd.DataFrame(
                {"trace_id": [f"{src}_{i}" for i in range(3)], "label": list(classes)}
            ),
        )
    for sub in FD_SUBTASKS:
        write_gt(
            "fd",
            (sub, "labels", "test.parquet"),
            pd.DataFrame({"instance_id": ["i0", "i1"], "label": [0, 1]}),
        )

    entry_dir = tmp_path / "encoders" / "my-partial-encoder"
    entry_dir.mkdir(parents=True)
    # Omit optional config_summary to verify it defaults to empty string ""
    (entry_dir / "metadata.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "MyPartialEncoder",
                "input_format": "Graph",
                "subfamily": "MPNN",
                "pretrained": False,
                "params_count": 61900,
                "output_dim": 64,
                "url": "https://github.com/DataDog/iditarod-bench",
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    ep_frames = []
    ep_ids = [f"{s}_{i}" for s in ("datadog", "uber") for i in range(3)]
    for train_src in ("datadog", "uber"):
        for seed in VALIDATE.OFFICIAL_SEEDS:
            preds = pd.DataFrame(
                [[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]] * 2,
                columns=probability_columns(classes),
            )
            preds.insert(0, "trace_id", ep_ids)
            df = evaluate_predictions(
                "ep", preds, strict=True, data_root=data_root, download=False
            )
            df.insert(0, "seed", seed)
            df.insert(0, "train_source", train_src)
            ep_frames.append(df)
    pd.concat(ep_frames, ignore_index=True).to_csv(entry_dir / "ep.csv", index=False)

    fd_frames = []
    for sub in FD_SUBTASKS:
        for seed in VALIDATE.OFFICIAL_SEEDS:
            preds = pd.DataFrame({"instance_id": ["i0", "i1"], "score": [0.1, 0.9]})
            df = evaluate_predictions(
                "fd",
                preds,
                subtask=sub,
                threshold=0.45,
                strict=True,
                data_root=data_root,
                download=False,
            )
            df.insert(0, "seed", seed)
            df.insert(0, "subtask", sub)
            df.insert(0, "track", "trace_only")
            fd_frames.append(df)
    pd.concat(fd_frames, ignore_index=True).to_csv(entry_dir / "fd.csv", index=False)

    validated = VALIDATE.validate_entry_dir(
        entry_dir, role="encoder", enforce_official_counts=False
    )
    assert validated.metadata["config_summary"] == ""
    assert validated.metadata["params_label"] == "61.9K"
    assert validated.covered_units == ("ep", "fd_trace_only")
    assert validated.overall_eligible is False


def test_validator_rejects_role_key_missing_seeds_tampered_checksums_and_extra_files(
    tmp_path,
):
    src_dir = LEADERBOARD_DIR / "encoders" / "dagnn"

    def clone_dagnn(name: str = "dagnn-copy") -> Path:
        dst = tmp_path / name
        shutil.copytree(src_dir, dst)
        return dst

    # 1) Encoder metadata must not include 'role' or unknown keys
    d1 = clone_dagnn("bad-role")
    meta = yaml.safe_load((d1 / "metadata.yaml").read_text(encoding="utf-8"))
    meta["role"] = "encoder"
    (d1 / "metadata.yaml").write_text(yaml.safe_dump(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown field"):
        VALIDATE.validate_entry_dir(d1)

    # 2) Missing one official seed in tr.csv fails closed
    d2 = clone_dagnn("missing-seed")
    tr_df = pd.read_csv(d2 / "tr.csv")
    tr_df[tr_df["seed"] != 404].to_csv(d2 / "tr.csv", index=False)
    with pytest.raises(ValueError, match="all 5 official seeds"):
        VALIDATE.validate_entry_dir(d2)

    # 3) Tampering TR 'All' row breaks weighted-mean checksum
    d3 = clone_dagnn("bad-tr-checksum")
    tr_df = pd.read_csv(d3 / "tr.csv")
    mask = (tr_df["B"] == 1) & (tr_df["seed"] == 13) & (tr_df["taxonomy"] == "All")
    tr_df.loc[mask, "map@10"] = 0.999
    tr_df.to_csv(d3 / "tr.csv", index=False)
    with pytest.raises(ValueError, match="weighted-mean checksum"):
        VALIDATE.validate_entry_dir(d3)

    # 4) Tampering EP 'all' row breaks pooled accuracy checksum
    d4 = clone_dagnn("bad-ep-checksum")
    ep_df = pd.read_csv(d4 / "ep.csv")
    mask_ep = (
        (ep_df["train_source"] == "datadog")
        & (ep_df["seed"] == 13)
        & (ep_df["source"] == "all")
    )
    ep_df.loc[mask_ep, "accuracy_micro"] = 0.123
    ep_df.to_csv(d4 / "ep.csv", index=False)
    with pytest.raises(ValueError, match="pooled accuracy_micro checksum"):
        VALIDATE.validate_entry_dir(d4)

    # 5) Tampering FD f1 breaks 2*P*R/(P+R) checksum
    d5 = clone_dagnn("bad-fd-checksum")
    fd_df = pd.read_csv(d5 / "fd.csv")
    fd_df.loc[0, "f1"] = 0.999
    fd_df.to_csv(d5 / "fd.csv", index=False)
    with pytest.raises(ValueError, match="F1 checksum"):
        VALIDATE.validate_entry_dir(d5)

    # 6) Extra file inside folder is rejected
    d6 = clone_dagnn("extra-file")
    (d6 / "predictions.parquet").write_bytes(b"not allowed")
    with pytest.raises(ValueError, match="Unexpected file"):
        VALIDATE.validate_entry_dir(d6)


def test_check_pr_changed_files_recognizes_four_part_encoder_paths_and_guards_forks():
    valid_paths = [
        "leaderboard/encoders/my-encoder/metadata.yaml",
        "leaderboard/encoders/my-encoder/ep.csv",
        "leaderboard/encoders/my-encoder/tr.csv",
    ]
    assert VALIDATE.check_pr_changed_files(valid_paths, is_fork=True) == ["my-encoder"]
    assert VALIDATE.check_pr_changed_files(valid_paths, is_fork=False) == ["my-encoder"]

    # Fork PR touching baselines or code fails closed
    with pytest.raises(
        ValueError, match="only modify files under leaderboard/encoders"
    ):
        VALIDATE.check_pr_changed_files(
            [*valid_paths, "leaderboard/baselines/bm25/tr.csv"], is_fork=True
        )
    with pytest.raises(
        ValueError, match="only modify files under leaderboard/encoders"
    ):
        VALIDATE.check_pr_changed_files(
            ["leaderboard/encoders/extra.txt"], is_fork=True
        )

    # Fork PR touching two encoder folders fails closed
    with pytest.raises(ValueError, match="exactly one encoder folder"):
        VALIDATE.check_pr_changed_files(
            [
                "leaderboard/encoders/enc-a/metadata.yaml",
                "leaderboard/encoders/enc-b/metadata.yaml",
            ],
            is_fork=True,
        )
