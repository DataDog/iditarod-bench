"""Tests for Leaderboard submission building, offline validation, and Space CSV compilation."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from iditarod import __main__ as cli
from iditarod import io
from iditarod.config import (
    ERROR_TASK_LABELS,
    FD_SUBTASKS,
    INTRINSIC_SOURCES,
    LATENCY_BOTTLENECK_LABELS,
    OFFICIAL_SEEDS,
)
from iditarod.intrinsic.data import probability_columns
from iditarod.leaderboard import (
    build_submission,
    compile_leaderboard_tables,
    discover_submissions,
    validate_submission_dir,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SUBMISSIONS_ROOT = REPO_ROOT / "leaderboard" / "submissions"


@pytest.fixture
def synthetic_benchmark_root(tmp_path, monkeypatch):
    """Create a tiny local offline dataset tree covering all 4 tasks."""
    monkeypatch.setattr(
        io,
        "_read_remote_parquet",
        lambda *a, **k: pytest.fail("Unexpected remote HF read"),
    )
    root = tmp_path / "data"

    def write_gt(task, parts, frame):
        path = io.dataset_path(task, *parts, data_root=root)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)

    for src_idx, source in enumerate(INTRINSIC_SOURCES):
        ep_ids = [f"{source}_ep_{i}" for i in range(6)]
        ep_labels = list(ERROR_TASK_LABELS["ep"]) * 2
        write_gt(
            "ep",
            (source, "labels", "test.parquet"),
            pd.DataFrame({"trace_id": ep_ids, "label": ep_labels}),
        )

        lb_ids = [f"{source}_lb_{i}" for i in range(4)]
        lb_labels = list(LATENCY_BOTTLENECK_LABELS) * 2
        write_gt(
            "lb",
            (source, "labels", "test.parquet"),
            pd.DataFrame({"trace_id": lb_ids, "label": lb_labels}),
        )

    queries = pd.DataFrame(
        {
            "query_id": ["q_ss", "q_lg", "q_st", "q_hy", "q_tl"],
            "nlq": ["a", "b", "c", "d", "e"],
            "taxonomy": [
                "single-span",
                "logical",
                "structural",
                "hybrid",
                "trace-level",
            ],
        }
    )
    write_gt("tr", ("queries", "queries.parquet"), queries)
    for budget in (1, 3):
        qrel_rows = []
        for qid in queries["query_id"]:
            qrel_rows.append(
                {"query_id": qid, "trace_id": f"{qid}_pos", "relevance": 3}
            )
            qrel_rows.append(
                {"query_id": qid, "trace_id": f"{qid}_neg", "relevance": 0}
            )
        write_gt("tr", ("qrels", f"B{budget}", "test.parquet"), pd.DataFrame(qrel_rows))

    for subtask in FD_SUBTASKS:
        write_gt(
            "fd",
            (subtask, "labels", "test.parquet"),
            pd.DataFrame(
                {"instance_id": ["i0", "i1", "i2", "i3"], "label": [0, 1, 0, 1]}
            ),
        )
    return root


def test_committed_witness_submissions_validate_and_compile(tmp_path, capsys):
    validated = discover_submissions(SUBMISSIONS_ROOT, enforce_official_counts=True)
    slugs = [item.slug for item in validated]
    assert slugs == ["bm25", "dagnn", "qwen3-4b", "scpv", "time-series-only"]

    by_slug = {item.slug: item for item in validated}
    assert by_slug["dagnn"].overall_eligible is True
    assert by_slug["qwen3-4b"].overall_eligible is True
    assert by_slug["scpv"].overall_eligible is True
    assert by_slug["bm25"].overall_eligible is False
    assert by_slug["time-series-only"].overall_eligible is False

    out_dir = tmp_path / "space_csvs"
    cli.main(
        ["submit", "--check", str(SUBMISSIONS_ROOT), "--compile-out", str(out_dir)]
    )
    preview_text = capsys.readouterr().out
    assert "Submission: DAGNN (dagnn)" in preview_text
    assert "Submission: Qwen3-4B (qwen3-4b)" in preview_text
    assert "Submission: BM25 (bm25)" in preview_text

    for csv_name in ("models.csv", "ep.csv", "lb.csv", "tr.csv", "fd.csv"):
        assert (out_dir / csv_name).is_file()

    compiled = compile_leaderboard_tables(validated)
    assert len(compiled.models) == 5
    assert set(compiled.overall_ranks["model"]) == {"DAGNN", "Qwen3-4B", "SCPV"}

    # Verify Micro Avg. is identical between grouped and detailed TR views for every model and budget.
    micro_rows = compiled.tr[compiled.tr["setting"] == "Micro Avg."]
    for (_, _, _), grp in micro_rows.groupby(["model", "budget", "metric"]):
        assert len(grp) == 2
        vals = grp["mean"].tolist()
        assert abs(vals[0] - vals[1]) < 1e-12


@pytest.mark.parametrize("ext", [".csv", ".parquet"])
def test_build_submission_from_per_run_templates_and_sibling_fd_metrics(
    tmp_path, synthetic_benchmark_root, ext
):
    runs_dir = tmp_path / "runs"
    rng = np.random.default_rng(42)

    ep_ids = [f"{s}_ep_{i}" for s in INTRINSIC_SOURCES for i in range(6)]
    lb_ids = [f"{s}_lb_{i}" for s in INTRINSIC_SOURCES for i in range(4)]
    tr_pairs = [
        (qid, f"{qid}_{kind}")
        for qid in ("q_ss", "q_lg", "q_st", "q_hy", "q_tl")
        for kind in ("pos", "neg")
    ]

    def save_df(df: pd.DataFrame, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if ext == ".csv":
            df.to_csv(path, index=False)
        else:
            df.to_parquet(path, index=False)

    for seed in OFFICIAL_SEEDS:
        for train_src in INTRINSIC_SOURCES:
            raw_p = rng.uniform(0.1, 0.9, size=(len(ep_ids), 3))
            probs = raw_p / raw_p.sum(axis=1, keepdims=True)
            ep_df = pd.DataFrame(
                probs, columns=probability_columns(ERROR_TASK_LABELS["ep"])
            )
            ep_df.insert(0, "trace_id", ep_ids)
            save_df(
                ep_df,
                runs_dir / "ep" / f"train_{train_src}_s{seed}" / f"predictions{ext}",
            )

            lb_df = pd.DataFrame(
                {"trace_id": lb_ids, "score": rng.uniform(0.05, 0.95, size=len(lb_ids))}
            )
            save_df(
                lb_df,
                runs_dir / "lb" / f"train_{train_src}_s{seed}" / f"predictions{ext}",
            )

        tr_df = pd.DataFrame(
            {
                "query_id": [q for q, _ in tr_pairs],
                "trace_id": [t for _, t in tr_pairs],
                "score": rng.uniform(0.0, 1.0, size=len(tr_pairs)),
            }
        )
        save_df(tr_df, runs_dir / "tr" / f"B1_s{seed}" / f"predictions{ext}")

        for subtask in FD_SUBTASKS:
            fd_dir = runs_dir / "fd" / f"{subtask}_s{seed}"
            fd_df = pd.DataFrame(
                {"instance_id": ["i0", "i1", "i2", "i3"], "score": [0.1, 0.8, 0.2, 0.7]}
            )
            save_df(fd_df, fd_dir / f"predictions{ext}")
            pd.DataFrame({"threshold": [0.42], "f1": [1.0]}).to_csv(
                fd_dir / "metrics.csv", index=False
            )

    spec = {
        "model": {
            "name": "TestEncoder",
            "organization": "Example Lab",
            "role": "encoder",
            "input_format": "DAG",
            "subfamily": "DAG GNN",
            "pretrained": False,
            "params_count": 1_200_000,
            "output_dim": 128,
            "config_summary": "layers: 3, hidden dim: 128, pool: mean",
            "code_url": "https://github.com/DataDog/iditarod-bench",
        },
        "runs": {
            "ep": f"runs/ep/train_{{train_source}}_s{{seed}}/predictions{ext}",
            "lb": f"runs/lb/train_{{train_source}}_s{{seed}}/predictions{ext}",
            "tr_b1": f"runs/tr/B1_s{{seed}}/predictions{ext}",
            "fd_trace_time_series": f"runs/fd/{{subtask}}_s{{seed}}/predictions{ext}",
        },
    }
    spec_path = tmp_path / "submission.yaml"
    spec_path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")

    out_sub = tmp_path / "test-encoder"
    built = build_submission(
        spec_path,
        output_dir=out_sub,
        data_root=synthetic_benchmark_root,
        download=False,
        enforce_official_counts=False,
    )
    assert built.overall_eligible is True
    assert sorted(p.name for p in out_sub.iterdir()) == [
        "metadata.yaml",
        "seed_metrics.csv",
    ]
    assert len(built.metadata["input_sha256"]) == 45


def test_build_submission_from_flat_tables_and_deterministic_baseline(
    tmp_path, synthetic_benchmark_root
):
    tr_rows = []
    for qid in ("q_ss", "q_lg", "q_st", "q_hy", "q_tl"):
        tr_rows.append(
            {"B": 1, "query_id": qid, "trace_id": f"{qid}_pos", "score": 0.9}
        )
        tr_rows.append(
            {"B": 1, "query_id": qid, "trace_id": f"{qid}_neg", "score": 0.1}
        )
    flat_tr = tmp_path / "tr_flat.parquet"
    pd.DataFrame(tr_rows).to_parquet(flat_tr, index=False)

    fd_rows = []
    for seed in OFFICIAL_SEEDS:
        for subtask in FD_SUBTASKS:
            for iid, sc in (("i0", 0.1), ("i1", 0.9), ("i2", 0.2), ("i3", 0.8)):
                fd_rows.append(
                    {
                        "subtask": subtask,
                        "seed": seed,
                        "instance_id": iid,
                        "score": sc,
                        "threshold": 0.5,
                    }
                )
    flat_fd = tmp_path / "fd_flat.csv"
    pd.DataFrame(fd_rows).to_csv(flat_fd, index=False)

    det_spec = tmp_path / "det.yaml"
    det_spec.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "name": "LexicalBaseline",
                    "role": "baseline",
                    "deterministic": True,
                    "config_summary": "Deterministic lexical baseline",
                    "code_url": "https://github.com/DataDog/iditarod-bench",
                },
                "runs": {"tr_b1": "tr_flat.parquet"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    det_built = build_submission(
        det_spec,
        output_dir=tmp_path / "lexical-baseline",
        data_root=synthetic_benchmark_root,
        download=False,
        enforce_official_counts=False,
    )
    assert det_built.overall_eligible is False
    compiled_det = compile_leaderboard_tables(
        [det_built], enforce_official_counts=False
    )
    assert (compiled_det.tr["std"] == 0.0).all()

    fd_spec = tmp_path / "fd_sub.yaml"
    fd_spec.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "name": "FlatFDModel",
                    "role": "baseline",
                    "config_summary": "Flat CSV FD submission",
                    "report_url": "https://huggingface.co/spaces/Datadog/Iditarod",
                },
                "runs": {"fd_trace_time_series": "fd_flat.csv"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    fd_built = build_submission(
        fd_spec,
        output_dir=tmp_path / "flat-fd-model",
        data_root=synthetic_benchmark_root,
        download=False,
        enforce_official_counts=False,
    )
    compiled_fd = compile_leaderboard_tables([fd_built], enforce_official_counts=False)
    assert (compiled_fd.fd["mean"] == 1.0).all()


def test_validator_rejects_tampered_invariants_missing_thresholds_and_bad_metadata(
    tmp_path, synthetic_benchmark_root
):
    # 1) Missing FD threshold fails closed instead of silently defaulting to 0.5.
    fd_no_thr = tmp_path / "fd_no_thr.csv"
    pd.DataFrame(
        [
            {"subtask": w, "seed": s, "instance_id": iid, "score": 0.5}
            for w in FD_SUBTASKS
            for s in OFFICIAL_SEEDS
            for iid in ("i0", "i1", "i2", "i3")
        ]
    ).to_csv(fd_no_thr, index=False)
    bad_fd_spec = tmp_path / "bad_fd.yaml"
    bad_fd_spec.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "name": "NoThr",
                    "role": "baseline",
                    "config_summary": "Missing threshold",
                    "code_url": "https://github.com/DataDog/iditarod-bench",
                },
                "runs": {"fd_trace_time_series": "fd_no_thr.csv"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Missing validation-calibrated FD threshold"):
        build_submission(
            bad_fd_spec,
            output_dir=tmp_path / "no-thr",
            data_root=synthetic_benchmark_root,
            download=False,
            enforce_official_counts=False,
        )

    # 2) Copy a valid witness folder and verify offline tamper checks catch corruptions.
    tampered = tmp_path / "bm25"
    tampered.mkdir()
    (tampered / "metadata.yaml").write_text(
        (SUBMISSIONS_ROOT / "bm25" / "metadata.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    df = pd.read_csv(
        SUBMISSIONS_ROOT / "bm25" / "seed_metrics.csv", keep_default_na=False
    )
    # Tamper 'all' row of map_10 on seed 13 so weighted-mean invariant fails.
    mask = (
        (df["unit"] == "tr_b1")
        & (df["seed"] == 13)
        & (df["group"] == "all")
        & (df["metric"] == "map_10")
    )
    df.loc[mask, "value"] = 0.999
    df.to_csv(tampered / "seed_metrics.csv", index=False)
    with pytest.raises(ValueError, match="weighted-mean invariant"):
        validate_submission_dir(tampered)

    # 3) Missing one official seed fails validation.
    df_4seeds = pd.read_csv(
        SUBMISSIONS_ROOT / "bm25" / "seed_metrics.csv", keep_default_na=False
    )
    df_4seeds[df_4seeds["seed"] != 404].to_csv(
        tampered / "seed_metrics.csv", index=False
    )
    with pytest.raises(ValueError, match="all 5 official seeds"):
        validate_submission_dir(tampered)

    # 4) Extra unexpected file in submission folder fails validation.
    (tampered / "seed_metrics.csv").write_text(
        (SUBMISSIONS_ROOT / "bm25" / "seed_metrics.csv").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (tampered / "extra.txt").write_text("not allowed", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected file"):
        validate_submission_dir(tampered)
