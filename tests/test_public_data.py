import numpy as np
import pandas as pd
import pytest

from iditarod import io
from iditarod.config import (
    ERROR_TASK_LABELS,
    FD_VARIATE_NAMES,
    FD_SUBTASKS,
    PUBLIC_DATA_BUCKET,
    PUBLIC_DATA_REGION,
    LATENCY_BOTTLENECK_LABELS,
    ROOT_PARENT,
)
from iditarod.fd.data import load_fd_data, load_instance_traces
from iditarod.fd.eval import evaluate as evaluate_fd
from iditarod.intrinsic.error_pattern.data import (
    load_error_task_data,
    probability_columns as ep_probability_columns,
)
from iditarod.intrinsic.error_pattern.eval import evaluate_by_source as evaluate_ep
from iditarod.intrinsic.latency_bottleneck.data import (
    load_latency_bottleneck_data,
    probability_columns as lb_probability_columns,
)
from iditarod.intrinsic.latency_bottleneck.eval import evaluate_by_source as evaluate_lb
from iditarod.tr.data import load_tr_data


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("Public dataset tests must not contact any service")

    monkeypatch.setattr(io.fs, "S3FileSystem", fail)


def write_parquet(root, task, parts, frame, *, version=None):
    path = io.dataset_path(task, *parts, data_root=root, version=version)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return path


def tr_fixture(root, budget, *, version=None):
    traces = pd.DataFrame(
        {
            "trace_id": ["t1", "t2"],
            "span_id": ["s1", "s2"],
            "parent_id": [ROOT_PARENT] * 2,
        }
    )
    queries = pd.DataFrame(
        {
            "query_id": ["q1", "q2"],
            "nlq": ["a query", "another query"],
            "taxonomy": ["rum", "synth"],
        }
    )
    train = pd.DataFrame(
        {"query_id": ["q1", "q1"], "trace_id": ["t1", "t2"], "relevance": [3, 0]}
    )
    test = pd.DataFrame(
        {"query_id": ["q2", "q2"], "trace_id": ["t1", "t2"], "relevance": [1, 3]}
    )
    frames = dict(traces=traces, queries=queries, train_qrels=train, test_qrels=test)
    parts = [
        ("corpus", "traces.parquet"),
        ("queries", "queries.parquet"),
        ("qrels", f"B{budget}", "train.parquet"),
        ("qrels", f"B{budget}", "test.parquet"),
    ]
    for path, frame in zip(parts, frames.values()):
        write_parquet(root, "tr", path, frame, version=version)
    return frames


@pytest.mark.parametrize("download", [False, True])
@pytest.mark.parametrize("budget", [1, 3])
def test_load_tr_data_reads_only_requested_budget_and_projects_columns(
    tmp_path, budget, download
):
    expected = tr_fixture(tmp_path, budget)
    expected["traces"] = expected["traces"][["trace_id", "parent_id"]]
    before = {p: p.read_bytes() for p in tmp_path.rglob("*.parquet")}
    loaded = load_tr_data(
        B=budget,
        data_root=tmp_path,
        download=download,
        trace_columns=["trace_id", "parent_id"],
    )
    assert loaded.keys() == expected.keys()
    for key, frame in expected.items():
        pd.testing.assert_frame_equal(loaded[key], frame)
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
    assert set(loaded["test_qrels"]["trace_id"]) <= set(loaded["traces"]["trace_id"])


def test_fd_registry_has_exactly_four_ordered_windows_and_rejects_unknown_before_transport(tmp_path):
    from baselines.config import Config
    from baselines.fd.data.splits import active_cells, CELLS

    assert list(FD_SUBTASKS.items()) == [
        ("FD-30s", 30), ("FD-1m", 60), ("FD-5m", 300), ("FD-10m", 600),
    ]
    assert CELLS == ("baseline_pre", "baseline_post", "new_post")
    for subtask in FD_SUBTASKS:
        assert active_cells(subtask) == CELLS
    for subtask in ("invalid-window", "", "FD-2m"):
        with pytest.raises(ValueError, match="Unknown subtask"):
            load_fd_data(subtask, data_root=tmp_path)
        with pytest.raises(ValueError, match="Unknown subtask"):
            load_instance_traces(subtask, "i1", data_root=tmp_path)
        with pytest.raises(ValueError, match="Unknown subtask"):
            active_cells(subtask)
        with pytest.raises(ValueError, match="Unknown FD subtask"):
            Config(task="fd", subtask=subtask)
    assert not list(tmp_path.iterdir())


def fd_labels():
    return pd.DataFrame(
        {
            "instance_id": ["i1", "i2"],
            "label": [0, 1],
            "service": ["svc", "svc"],
            "target_version": ["new", "new"],
            "t0": [100.0, 200.0],
        }
    )


def instance_spans():
    return pd.DataFrame(
        {
            "trace_id": ["pre", "post", "new"],
            "span_id": ["s1", "s2", "s3"],
            "parent_id": [ROOT_PARENT] * 3,
            "service": ["svc"] * 3,
            "version": ["old", "old", "new"],
            "start_time": np.array([99, 100, 101], dtype=np.int64) * 1_000_000_000,
            "duration": [10, 20, 30],
        }
    )


@pytest.mark.parametrize("download", [False, True])
@pytest.mark.parametrize("subtask", ["FD-30s", "FD-1m", "FD-5m", "FD-10m"])
def test_load_fd_labels_time_series_never_prefetches_traces(tmp_path, subtask, download):
    labels = fd_labels()
    target = [list(range(channel, channel + 3)) for channel in range(5)]
    time_series = pd.DataFrame(
        {"instance_id": ["i1"], "version": ["old"], "t0_index": [1], "target": [target]}
    )
    write_parquet(tmp_path, "fd", (subtask, "labels", "train.parquet"), labels)
    write_parquet(
        tmp_path, "fd", (subtask, "labels", "test.parquet"), labels.iloc[::-1]
    )
    write_parquet(
        tmp_path, "fd", (subtask, "time_series", "time_series.parquet"), time_series
    )

    loaded = load_fd_data(subtask, data_root=tmp_path, download=download)
    assert set(loaded) == {"train_labels", "test_labels", "time_series"}
    pd.testing.assert_frame_equal(loaded["train_labels"], labels)
    assert loaded["test_labels"]["instance_id"].tolist() == ["i2", "i1"]
    np.testing.assert_array_equal(
        np.stack(loaded["time_series"].iloc[0]["target"]), target
    )
    assert FD_VARIATE_NAMES == [
        "hits",
        "errors",
        "duration_p50",
        "duration_p95",
        "duration_p99",
    ]
    assert not io.dataset_path("fd", subtask, "traces", data_root=tmp_path).exists()


@pytest.fixture
def remote_parquet(tmp_path, monkeypatch):
    """Real pandas/Arrow decoding with only the S3 transport replaced by fixtures."""
    remote_root = tmp_path / "remote"
    remote_root.mkdir()
    filesystem = io.fs.SubTreeFileSystem(str(remote_root), io.fs.LocalFileSystem())
    requests, filesystem_options = [], []
    original_read = pd.read_parquet

    def anonymous_s3(**kwargs):
        assert kwargs == {"anonymous": True, "region": PUBLIC_DATA_REGION}
        filesystem_options.append(kwargs)
        return filesystem

    def read(path, *, engine, filesystem, columns):
        requests.append((path, columns))
        assert engine == "pyarrow"
        return original_read(
            path, engine=engine, filesystem=filesystem, columns=columns
        )

    monkeypatch.setattr(io.fs, "S3FileSystem", anonymous_s3)
    monkeypatch.setattr(pd, "read_parquet", read)
    return remote_root / PUBLIC_DATA_BUCKET, requests, filesystem_options


@pytest.mark.parametrize("subtask", ["FD-30s", "FD-1m", "FD-5m", "FD-10m"])
@pytest.mark.parametrize("version", [None, "fixture"])
def test_fd_lazy_remote_instance_projects_columns_without_raw_cache(
    tmp_path, remote_parquet, version, subtask
):
    remote_root, requests, filesystem_options = remote_parquet
    root = tmp_path / "local"
    spans = instance_spans()
    # A second available instance must not be read, even on repeated fit passes.
    for iid in ("i1", "i2"):
        write_parquet(
            remote_root,
            "fd",
            (subtask, "traces", f"{iid}.parquet"),
            spans,
            version=version,
        )
    columns = ["version", "trace_id"]
    for _ in range(2):
        loaded = load_instance_traces(
            subtask, "i1", version, data_root=root, columns=columns
        )
        pd.testing.assert_frame_equal(loaded, spans[columns])
    prefix = f"{PUBLIC_DATA_BUCKET}/FaultyDeployment/v{version or '0.7.0'}"
    assert requests == [(prefix + f"/{subtask}/traces/i1.parquet", columns)] * 2
    assert len(filesystem_options) == 2
    assert not root.exists()  # No raw Parquet, lock, temporary file or directory.
    with pytest.raises(FileNotFoundError, match="i1.parquet"):
        load_instance_traces(subtask, "i1", version, data_root=root, download=False)
    assert len(filesystem_options) == 2


@pytest.mark.parametrize("subtask", ["FD-30s", "FD-1m", "FD-5m", "FD-10m"])
def test_fd_remote_labels_time_series_read_only_selected_subtask_without_raw_cache(
    tmp_path, remote_parquet, subtask
):
    remote_root, requests, filesystem_options = remote_parquet
    root = tmp_path / "local"
    labels = fd_labels()
    time_series = pd.DataFrame({"instance_id": ["i1"], "version": ["old"]})
    files = [
        ("labels", "train.parquet", labels),
        ("labels", "test.parquet", labels.iloc[::-1].reset_index(drop=True)),
        ("time_series", "time_series.parquet", time_series),
    ]
    for directory, name, frame in files:
        write_parquet(remote_root, "fd", (subtask, directory, name), frame)
    loaded = load_fd_data(subtask, data_root=root)
    for key, (_, _, expected) in zip(("train_labels", "test_labels", "time_series"), files):
        pd.testing.assert_frame_equal(loaded[key], expected)
    assert requests == [
        (
            f"{PUBLIC_DATA_BUCKET}/FaultyDeployment/v0.7.0/{subtask}/{directory}/{name}",
            None,
        )
        for directory, name, _ in files
    ]
    assert len(filesystem_options) == 3
    assert not root.exists()


@pytest.mark.parametrize("subtask", ["FD-30s", "FD-1m", "FD-5m", "FD-10m"])
@pytest.mark.parametrize("download", [False, True])
def test_fd_local_instance_preferred_with_projection(tmp_path, download, subtask):
    spans = instance_spans()
    path = write_parquet(tmp_path, "fd", (subtask, "traces", "i1.parquet"), spans)
    before = path.read_bytes()
    columns = ["version", "trace_id"]
    loaded = load_instance_traces(
        subtask, "i1", data_root=tmp_path, download=download, columns=columns
    )
    pd.testing.assert_frame_equal(loaded, spans[columns])
    assert path.read_bytes() == before
    assert list(tmp_path.rglob("*.parquet")) == [path]
    assert not list(tmp_path.rglob("*.lock"))


@pytest.mark.parametrize(
    "missing", ["train.parquet", "test.parquet", "time_series.parquet"]
)
@pytest.mark.parametrize("subtask", ["FD-30s", "FD-1m", "FD-5m", "FD-10m"])
def test_fd_offline_labels_time_series_fail_without_remote_setup(tmp_path, missing, subtask):
    for directory, name in (
        ("labels", "train.parquet"),
        ("labels", "test.parquet"),
        ("time_series", "time_series.parquet"),
    ):
        if name != missing:
            write_parquet(tmp_path, "fd", (subtask, directory, name), fd_labels())
    with pytest.raises(FileNotFoundError, match=missing):
        load_fd_data(subtask, data_root=tmp_path, download=False)
    assert not list(tmp_path.rglob("*.lock"))


def test_fd_offline_instance_and_invalid_paths_fail_without_remote_setup(tmp_path):
    with pytest.raises(FileNotFoundError, match="i1.parquet"):
        load_instance_traces("FD-30s", "i1", data_root=tmp_path, download=False)
    with pytest.raises(ValueError, match="Unknown subtask"):
        load_instance_traces("unknown", "i1", data_root=tmp_path)
    with pytest.raises(ValueError, match="components"):
        load_instance_traces("FD-30s", "../i1", data_root=tmp_path)
    assert not list(tmp_path.iterdir())


def test_fd_remote_failure_does_not_create_raw_files(tmp_path, remote_parquet):
    _, requests, _ = remote_parquet
    root = tmp_path / "local"
    with pytest.raises(FileNotFoundError):
        load_instance_traces("FD-30s", "missing", data_root=root)
    assert requests == [
        (
            f"{PUBLIC_DATA_BUCKET}/FaultyDeployment/v0.7.0/FD-30s/traces/missing.parquet",
            None,
        )
    ]
    assert not root.exists()


def intrinsic_fixture(root, task, classes, *, version=None):
    expected = {}
    for source in ("datadog", "uber"):
        frames = []
        for split in ("train", "test"):
            labels = pd.DataFrame(
                {
                    "trace_id": [f"{source}-{split}-{label}" for label in classes],
                    "label": classes,
                }
            )
            parts = (source, "labels", f"{split}.parquet")
            write_parquet(root, task, parts, labels, version=version)
            expected[parts] = labels
            frames.append(labels[["trace_id"]])
        traces = pd.concat(frames, ignore_index=True).assign(
            parent_id=ROOT_PARENT, duration=100
        )
        parts = (source, "traces", "traces.parquet")
        write_parquet(root, task, parts, traces, version=version)
        expected[parts] = traces
    return expected


@pytest.mark.parametrize("download", [False, True])
@pytest.mark.parametrize(
    "task,loader,classes,probability_columns,evaluate",
    [
        (
            "ep",
            load_error_task_data,
            ERROR_TASK_LABELS["ep"],
            ep_probability_columns,
            evaluate_ep,
        ),
        (
            "lb",
            load_latency_bottleneck_data,
            LATENCY_BOTTLENECK_LABELS,
            lb_probability_columns,
            evaluate_lb,
        ),
    ],
)
def test_intrinsic_public_tree_source_coverage_class_order_and_projection(
    tmp_path,
    task,
    loader,
    classes,
    probability_columns,
    evaluate,
    download,
):
    intrinsic_fixture(tmp_path, task, classes)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*.parquet")}
    loaded = loader(
        task,
        data_root=tmp_path,
        download=download,
        train_source="datadog",
        test_sources=["datadog", "uber"],
        trace_columns=["trace_id", "parent_id"],
    )
    assert loaded["train_labels"]["label"].tolist() == list(classes)
    assert loaded["train_labels"]["source"].unique().tolist() == ["datadog"]
    labels = loaded["test_labels"]
    assert labels["source"].tolist() == ["datadog"] * len(classes) + ["uber"] * len(
        classes
    )
    assert set(labels["trace_id"]) <= set(loaded["traces"]["trace_id"])
    assert loaded["traces"].columns.tolist() == ["trace_id", "parent_id"]
    expected_columns = (
        ["prob_isolated", "prob_propagated", "prob_no_error"]
        if task == "ep"
        else ["prob_no_bottleneck", "prob_has_bottleneck"]
    )
    assert probability_columns(task) == expected_columns
    predictions = pd.DataFrame(
        np.tile(np.eye(len(classes)), (2, 1)), columns=expected_columns
    )
    predictions.insert(0, "trace_id", labels["trace_id"])
    result = evaluate(predictions, labels, task)
    assert result["source"].tolist() == ["datadog", "uber", "all"]
    assert result["n"].tolist() == [len(classes), len(classes), 2 * len(classes)]
    assert result["auprc_macro" if task == "ep" else "auprc"].tolist() == [1.0] * 3
    with pytest.raises(ValueError, match="missing|coverage|cover"):
        evaluate(predictions.iloc[:-1], labels, task)

    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before

    # Labels-only loading succeeds with no trace files at all.
    for source in ("datadog", "uber"):
        io.dataset_path(
            task, source, "traces", "traces.parquet", data_root=tmp_path
        ).unlink()
    labels_only = loader(
        task,
        data_root=tmp_path,
        download=False,
        train_source="uber",
        test_sources=["datadog", "uber"],
        load_traces=False,
    )
    assert set(labels_only) == {"train_labels", "test_labels"}
    assert labels_only["train_labels"]["source"].unique().tolist() == ["uber"]


@pytest.mark.parametrize(
    "task,loader,classes",
    [
        ("ep", load_error_task_data, ERROR_TASK_LABELS["ep"]),
        ("lb", load_latency_bottleneck_data, LATENCY_BOTTLENECK_LABELS),
    ],
)
def test_intrinsic_rejects_duplicate_unknown_and_colliding_ids(
    tmp_path, task, loader, classes
):
    intrinsic_fixture(tmp_path, task, classes)
    options = dict(
        data_root=tmp_path,
        download=False,
        train_source="datadog",
        test_sources=["datadog", "uber"],
    )
    path = io.dataset_path(
        task, "datadog", "labels", "train.parquet", data_root=tmp_path
    )
    original = pd.read_parquet(path)
    pd.concat([original, original.iloc[:1]]).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="duplicate trace_id"):
        loader(task, **options, load_traces=False)
    original.assign(label="unknown").to_parquet(path, index=False)
    with pytest.raises(ValueError, match="unknown classes"):
        loader(task, **options, load_traces=False)
    original.to_parquet(path, index=False)
    dd_path = io.dataset_path(
        task, "datadog", "traces", "traces.parquet", data_root=tmp_path
    )
    write_parquet(
        tmp_path, task, ("uber", "traces", "traces.parquet"), pd.read_parquet(dd_path)
    )
    with pytest.raises(ValueError, match="collide across sources"):
        loader(task, **options)
    with pytest.raises(ValueError, match="must include 'trace_id'"):
        loader(task, **options, trace_columns=["duration"])


def test_fd_evaluation_keeps_validation_selected_threshold():
    labels = fd_labels()
    validation = pd.DataFrame({"instance_id": ["i1", "i2"], "score": [0.1, 0.2]})
    threshold = evaluate_fd(validation, labels).iloc[0]["threshold"]
    test = pd.DataFrame({"instance_id": ["i1", "i2"], "score": [0.25, 0.3]})
    result = evaluate_fd(test, labels, threshold=threshold).iloc[0]
    assert threshold == 0.2
    assert result["threshold"] == threshold
    assert result["f1"] == pytest.approx(2 / 3)


def test_tr_evaluation_keeps_exponential_gain_and_exact_match_population():
    from iditarod.tr.eval import evaluate

    qrels = pd.DataFrame(
        {
            "query_id": ["q1", "q1", "q2", "q2"],
            "trace_id": ["t1", "t2", "t1", "t2"],
            "relevance": [3, 1, 2, 0],
        }
    )
    predictions = qrels[["query_id", "trace_id"]].assign(score=[0.1, 0.9, 0.9, 0.1])
    queries = pd.DataFrame({"query_id": ["q1", "q2"], "taxonomy": ["rum", "synth"]})
    result = evaluate(predictions, qrels, queries)
    all_queries = result.iloc[0]
    inverted_ndcg = (1 + 7 / np.log2(3)) / (7 + 1 / np.log2(3))
    assert all_queries["n_queries"] == 2
    assert all_queries["n_binary_queries"] == 1
    assert all_queries["ndcg@5"] == pytest.approx((inverted_ndcg + 1) / 2)
    assert all_queries["mrr"] == 0.5
    assert all_queries["map"] == 0.5
    assert result["taxonomy"].tolist() == ["All", "rum", "synth"]
    assert result["n_binary_queries"].tolist() == [1, 1, 0]


@pytest.mark.parametrize("budget", [1, 3])
@pytest.mark.parametrize("version", [None, "fixture"])
def test_tr_remote_objects_budget_version_projection_and_no_raw_cache(
    tmp_path, remote_parquet, budget, version
):
    remote_root, requests, filesystem_options = remote_parquet
    root = tmp_path / "local"
    expected = tr_fixture(remote_root, budget, version=version)
    columns = ["parent_id", "trace_id"]
    expected["traces"] = expected["traces"][columns]
    for _ in range(2):
        loaded = load_tr_data(
            B=budget, version=version, data_root=root, trace_columns=columns
        )
        assert loaded.keys() == expected.keys()
        for key, frame in expected.items():
            pd.testing.assert_frame_equal(loaded[key], frame)
    prefix = f"{PUBLIC_DATA_BUCKET}/TraceRetrieval/v{version or '0.2.3'}"
    assert (
        requests
        == [
            (prefix + "/corpus/traces.parquet", columns),
            (prefix + "/queries/queries.parquet", None),
            (prefix + f"/qrels/B{budget}/train.parquet", None),
            (prefix + f"/qrels/B{budget}/test.parquet", None),
        ]
        * 2
    )
    assert len(filesystem_options) == 8
    assert not root.exists()
    with pytest.raises(FileNotFoundError, match="traces.parquet"):
        load_tr_data(B=budget, version=version, data_root=root, download=False)
    assert len(filesystem_options) == 8


@pytest.mark.parametrize(
    "task,loader,classes,prefix",
    [
        ("ep", load_error_task_data, ERROR_TASK_LABELS["ep"], "ErrorPattern/v0.4.0"),
        (
            "lb",
            load_latency_bottleneck_data,
            LATENCY_BOTTLENECK_LABELS,
            "LatencyBottleneck/v0.2.2",
        ),
    ],
)
@pytest.mark.parametrize("version", [None, "fixture"])
@pytest.mark.parametrize(
    "train_source,test_sources",
    [
        ("datadog", None),
        ("uber", ["uber", "datadog"]),
        ("datadog", ["uber"]),
    ],
)
@pytest.mark.parametrize("load_traces", [False, True])
def test_intrinsic_remote_objects_sources_classes_projection_and_no_raw_cache(
    tmp_path,
    remote_parquet,
    task,
    loader,
    classes,
    prefix,
    version,
    train_source,
    test_sources,
    load_traces,
):
    remote_root, requests, filesystem_options = remote_parquet
    root = tmp_path / "local"
    frames = intrinsic_fixture(remote_root, task, classes, version=version)
    resolved_test_sources = test_sources or [train_source]
    sources = list(dict.fromkeys([train_source, *resolved_test_sources]))
    columns = ["duration", "trace_id"] if load_traces else None
    expected = {
        "train_labels": frames[(train_source, "labels", "train.parquet")].assign(
            source=train_source
        ),
        "test_labels": pd.concat(
            [
                frames[(source, "labels", "test.parquet")].assign(source=source)
                for source in resolved_test_sources
            ],
            ignore_index=True,
        ),
    }
    paths = [(train_source, "labels", "train.parquet")] + [
        (source, "labels", "test.parquet") for source in resolved_test_sources
    ]
    if load_traces:
        expected["traces"] = pd.concat(
            [
                frames[(source, "traces", "traces.parquet")][columns]
                for source in sources
            ],
            ignore_index=True,
        )
        paths += [(source, "traces", "traces.parquet") for source in sources]
    for _ in range(2):
        loaded = loader(
            task=task,
            version=version,
            data_root=root,
            train_source=train_source,
            test_sources=test_sources,
            load_traces=load_traces,
            trace_columns=columns,
        )
        assert loaded.keys() == expected.keys()
        for key, frame in expected.items():
            pd.testing.assert_frame_equal(loaded[key], frame)
        assert loaded["train_labels"]["label"].tolist() == list(classes)
        assert loaded["test_labels"]["label"].tolist() == list(classes) * len(
            resolved_test_sources
        )
    if version is not None:
        prefix = prefix.split("/")[0] + f"/v{version}"
    assert (
        requests
        == [
            (
                f"{PUBLIC_DATA_BUCKET}/{prefix}/" + "/".join(parts),
                columns if parts[1] == "traces" else None,
            )
            for parts in paths
        ]
        * 2
    )
    assert len(filesystem_options) == len(paths) * 2
    assert not root.exists()
    with pytest.raises(FileNotFoundError, match="train.parquet"):
        loader(
            task=task,
            version=version,
            data_root=root,
            download=False,
            train_source=train_source,
            test_sources=test_sources,
        )
    assert len(filesystem_options) == len(paths) * 2


@pytest.mark.parametrize(
    "missing",
    [
        ("corpus", "traces.parquet"),
        ("queries", "queries.parquet"),
        ("qrels", "B3", "train.parquet"),
        ("qrels", "B3", "test.parquet"),
    ],
)
def test_tr_offline_missing_object_never_sets_up_remote(tmp_path, missing):
    tr_fixture(tmp_path, budget=3)
    io.dataset_path("tr", *missing, data_root=tmp_path).unlink()
    before = {p: p.read_bytes() for p in tmp_path.rglob("*.parquet")}
    with pytest.raises(FileNotFoundError, match=missing[-1]):
        load_tr_data(B=3, data_root=tmp_path, download=False)
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize(
    "task,loader,classes",
    [
        ("ep", load_error_task_data, ERROR_TASK_LABELS["ep"]),
        ("lb", load_latency_bottleneck_data, LATENCY_BOTTLENECK_LABELS),
    ],
)
@pytest.mark.parametrize(
    "missing",
    [
        ("datadog", "labels", "train.parquet"),
        ("datadog", "labels", "test.parquet"),
        ("uber", "labels", "test.parquet"),
        ("datadog", "traces", "traces.parquet"),
        ("uber", "traces", "traces.parquet"),
    ],
)
def test_intrinsic_offline_missing_object_never_sets_up_remote(
    tmp_path, task, loader, classes, missing
):
    intrinsic_fixture(tmp_path, task, classes)
    io.dataset_path(task, *missing, data_root=tmp_path).unlink()
    before = {p: p.read_bytes() for p in tmp_path.rglob("*.parquet")}
    with pytest.raises(FileNotFoundError, match=missing[-1]):
        loader(
            task=task,
            data_root=tmp_path,
            download=False,
            train_source="datadog",
            test_sources=["datadog", "uber"],
        )
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
