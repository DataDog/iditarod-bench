from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from baselines.fd.data.datamodule import FDDataModule
from baselines.fd.data.splits import (
    BASELINE_POST,
    BASELINE_PRE,
    NEW_POST,
    CELLS,
    active_cells,
)
from baselines.fd.data.trace_cells import build_trace_cells, iter_instance_spans
from baselines.fd.data import trace_datamodule as module
from iditarod import io
from iditarod.config import PUBLIC_DATA_BUCKET, PUBLIC_DATA_REGION


@pytest.fixture
def local_instances(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "manual"

    def no_network(*args, **kwargs):
        pytest.fail("FD fixture tests must not contact any service")

    monkeypatch.setattr(io.fs, "S3FileSystem", no_network)
    labels = pd.DataFrame(
        {
            "instance_id": ["i1", "i2"],
            "label": [0, 1],
            "service": ["svc", "svc"],
            "target_version": ["new", "new"],
            "t0": [100.0, 100.0],
        }
    )
    for iid in labels["instance_id"]:
        spans = pd.DataFrame(
            {
                "trace_id": ["pre", "post", "new", "impossible", "unrelated"],
                "span_id": ["a", "b", "c", "d", "e"],
                "parent_id": ["0"] * 5,
                "service": ["svc"] * 4 + ["other"],
                "version": ["old", "old", "new", "new", "old"],
                "start_time": [
                    99_000_000_000,
                    100_000_000_000,
                    101_000_000_000,
                    99_000_000_000,
                    101_000_000_000,
                ],
                "duration": [10] * 5,
            }
        )
        path = io.dataset_path(
            "fd", "FD-30s", "traces", f"{iid}.parquet", data_root=root
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        spans.to_parquet(path, index=False)
    return root, labels


def test_fd_cells_keep_seconds_nanoseconds_assignment_and_instance_namespaces(
    local_instances,
):
    root, labels = local_instances
    cells = build_trace_cells(
        labels, "FD-30s", None, CELLS, data_root=root, download=False
    )
    assert cells.present.tolist() == [[True, True, True]] * 2
    assert cells.cell_tids == [
        {
            BASELINE_PRE: [f"{iid}/pre"],
            BASELINE_POST: [f"{iid}/post"],
            NEW_POST: [f"{iid}/new"],
        }
        for iid in labels["instance_id"]
    ]
    frames = iter_instance_spans(
        "FD-30s",
        None,
        cells,
        columns=["trace_id", "service"],
        data_root=root,
        download=False,
    )
    first = next(frames)
    assert first.columns.tolist() == ["trace_id", "service"]
    assert first["trace_id"].tolist() == ["i1/pre", "i1/post", "i1/new"]
    second = next(frames)
    assert second["trace_id"].tolist() == ["i2/pre", "i2/post", "i2/new"]
    with pytest.raises(StopIteration):
        next(frames)
    with pytest.raises(ValueError, match="Unknown subtask"):
        active_cells("invalid-window")


class RecordingDataset:
    """Tiny worker fixture, not a model or a replacement preprocessing recipe."""

    state_filename = None

    def fit_columns(self):
        return ["trace_id", "service"]

    def fit_partial(self, frames):
        return [frame.copy() for frame in frames]

    def fit_merge(self, partials):
        self.fitted_frames = [frame for partial in partials for frame in partial]

    def build(self, spans, progress=False):
        yield from spans.to_dict("records")

    def persist(self, records, path):
        pd.DataFrame(list(records)).to_parquet(path / "samples.parquet", index=False)

    def merge_shards(self, paths, cache_dir):
        self.built_frames = [
            pd.read_parquet(Path(path) / "samples.parquet") for path in paths
        ]


@pytest.mark.parametrize("remote", [False, True])
def test_fd_fit_and_build_workers_receive_explicit_root_and_download_policy(
    local_instances, tmp_path, monkeypatch, remote
):
    root, labels = local_instances
    requests = []
    if remote:
        remote_root = tmp_path / "remote"
        remote_root.mkdir()
        (remote_root / PUBLIC_DATA_BUCKET).symlink_to(root, target_is_directory=True)
        filesystem = io.fs.SubTreeFileSystem(str(remote_root), io.fs.LocalFileSystem())
        root = tmp_path / "reader"
        original_read = pd.read_parquet

        def anonymous_s3(**kwargs):
            assert kwargs == {"anonymous": True, "region": PUBLIC_DATA_REGION}
            return filesystem

        def read(path, **kwargs):
            if "filesystem" in kwargs:
                assert kwargs["filesystem"] is filesystem
                requests.append((path, kwargs["columns"]))
            return original_read(path, **kwargs)

        monkeypatch.setattr(io.fs, "S3FileSystem", anonymous_s3)
        monkeypatch.setattr(pd, "read_parquet", read)
    cfg = SimpleNamespace(encoder_type="fixture")
    dm = module.FDTraceDataModule("FD-30s", cfg, data_root=root, download=remote)
    cells = dm._build_cells("train", labels, CELLS)
    dataset = RecordingDataset()
    monkeypatch.setattr(module, "build_trace_dataset", lambda cfg: RecordingDataset())
    calls = []
    original_load = module.load_instance_traces

    def load(subtask, iid, version, columns=None, *, data_root, download):
        assert data_root == root
        assert download is remote
        calls.append((iid, columns))
        return original_load(
            subtask,
            iid,
            version,
            columns=columns,
            data_root=data_root,
            download=download,
        )

    monkeypatch.setattr(module, "load_instance_traces", load)
    dispatched = []

    def pool(function, tasks, workers):
        dispatched.append(function.__name__)
        assert workers == 2
        assert all(task[-2:] == (root, remote) for task in tasks)
        # Execute the actual worker functions with fixture transport, without
        # spawning the model stack. No filesystem is passed across the boundary.
        return [function(task) for task in tasks]

    monkeypatch.setattr(module, "_run_in_build_pool", pool)
    dm._fit_parallel(dataset, cells, workers=2)
    assert calls == [("i1", ["trace_id", "service"]), ("i2", ["trace_id", "service"])]
    assert [frame["trace_id"].tolist() for frame in dataset.fitted_frames] == [
        ["i1/pre", "i1/post", "i1/new"],
        ["i2/pre", "i2/post", "i2/new"],
    ]
    cache_dir = tmp_path / "processed"
    dm._build_persist_parallel(dataset, cache_dir, [("train", cells)], workers=2)
    assert calls[-2:] == [("i1", None), ("i2", None)]
    assert [frame["trace_id"].tolist() for frame in dataset.built_frames] == [
        ["i1/pre", "i1/post", "i1/new"],
        ["i2/pre", "i2/post", "i2/new"],
    ]
    assert dispatched == ["_fit_partial_worker", "_build_shard_worker"]
    if remote:
        prefix = f"{PUBLIC_DATA_BUCKET}/FaultyDeployment/v0.7.0/FD-30s/traces"
        assert requests == [
            (f"{prefix}/{iid}.parquet", columns)
            for columns in (None, ["trace_id", "service"], None)
            for iid in ("i1", "i2")
        ]
        assert not root.exists()
        assert not (tmp_path / "data").exists()


@pytest.mark.parametrize("worker", ["fit", "build"])
def test_fd_workers_keep_missing_local_inputs_strictly_offline(
    tmp_path, monkeypatch, worker
):
    def no_remote(*args, **kwargs):
        pytest.fail("Offline workers must not initialize remote transport")

    monkeypatch.setattr(io.fs, "S3FileSystem", no_remote)
    monkeypatch.setattr(module, "build_trace_dataset", lambda cfg: RecordingDataset())
    root = tmp_path / "missing"
    items = [("i1", {BASELINE_PRE: ["i1/pre"]})]
    cfg = SimpleNamespace(encoder_type="fixture")
    with pytest.raises(FileNotFoundError, match="i1.parquet"):
        if worker == "fit":
            module._fit_partial_worker(
                (cfg, "FD-30s", None, items, ["trace_id"], root, False)
            )
        else:
            module._build_shard_worker(
                (
                    cfg,
                    "FD-30s",
                    None,
                    items,
                    str(tmp_path / "state"),
                    str(tmp_path / "shard"),
                    root,
                    False,
                )
            )
    assert not root.exists()


def test_fd_multimodal_datamodule_forwards_local_root_to_both_modalities(tmp_path):
    dm = FDDataModule(
        "FD-30s",
        trace_encoder_cfg=SimpleNamespace(encoder_type="fixture"),
        data_root=tmp_path / "manual",
        download=False,
    )
    for component in (dm.trace_dm, dm.time_series_dm):
        assert component.data_root == tmp_path / "manual"
        assert component.download is False
