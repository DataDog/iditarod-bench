from pathlib import Path

HF_COLLECTION_URL = (
    "https://huggingface.co/collections/Datadog/iditarod-6b0e712b8d31eaa7c4ff7fc0"
)
HF_LEADERBOARD_URL = "https://huggingface.co/spaces/Datadog/Iditarod"
DEFAULT_DATA_ROOT = Path("data")

TR_VERSION = "0.2.3"
FD_VERSION = "0.7.0"
EP_VERSION = "0.4.0"
LB_VERSION = "0.2.2"
TASK_VERSIONS = {
    "tr": TR_VERSION,
    "fd": FD_VERSION,
    "ep": EP_VERSION,
    "lb": LB_VERSION,
}
TASK_PREFIXES = {
    "tr": f"TraceRetrieval/v{TR_VERSION}",
    "fd": f"FaultyDeployment/v{FD_VERSION}",
    "ep": f"ErrorPattern/v{EP_VERSION}",
    "lb": f"LatencyBottleneck/v{LB_VERSION}",
}
HF_DATASET_REPOS = {
    "tr": "Datadog/Iditarod-TR",
    "fd": "Datadog/Iditarod-FD",
    "ep": "Datadog/Iditarod-EP",
    "lb": "Datadog/Iditarod-LB",
}
HF_DATASET_REVISIONS = {
    ("ep", "0.4.0"): "82228609d1aa522760ea3a3b6f1b431adc38f596",
    ("fd", "0.7.0"): "4d5a98acde8cfbe9ddae68beacd91f88fe4502e2",
    ("lb", "0.2.2"): "235e43dfe8f05960b9747823f0e54918d2c22693",
    ("tr", "0.2.3"): "796837227d2c109e2bd6caf40329c7b6c7ec8a1c",
}

TRACES_DIR = "traces"
LABELS_DIR = "labels"
TRACES_FILE = "traces.parquet"
TRAIN_FILE = "train.parquet"
TEST_FILE = "test.parquet"

# Released probability order and trace-root sentinel.
ROOT_PARENT = "0"
INTRINSIC_SOURCES = ("datadog", "uber")
ERROR_TASK_LABELS = {"ep": ("isolated", "propagated", "no_error")}
NO_BOTTLENECK_LABEL = "no_bottleneck"
HAS_BOTTLENECK_LABEL = "has_bottleneck"
LATENCY_BOTTLENECK_LABELS = (NO_BOTTLENECK_LABEL, HAS_BOTTLENECK_LABEL)

CORPUS = "corpus"
QUERIES = "queries"
QRELS = "qrels/B{B}"
QUERIES_FILE = "queries.parquet"
NUM_LABELS = 4  # Labels {0, 1, 2, 3} at B=1, one atomic relaxation per label.

FD_SUBTASKS = {"FD-30s": 30, "FD-1m": 60, "FD-5m": 300, "FD-10m": 600}
FD_W_PRE_SECONDS = 1 * 3600
FD_LABELS_DIR = LABELS_DIR
FD_TIME_SERIES_DIR = "time_series"
FD_TRACES_DIR = TRACES_DIR
FD_TIME_SERIES_INTERVAL_SECONDS = 10  # APM stats bucket size in seconds.
FD_VARIATE_NAMES = ["hits", "errors", "duration_p50", "duration_p95", "duration_p99"]


def pinned_hf_dataset_revision(task: str, version: str | None = None) -> str:
    """Return the pinned Hugging Face commit SHA for ``(task, version)``."""
    if task not in TASK_VERSIONS:
        raise ValueError(
            f"Unknown public task {task!r}, expected one of {sorted(TASK_VERSIONS)}"
        )
    resolved_version = TASK_VERSIONS[task] if version is None else version
    try:
        return HF_DATASET_REVISIONS[(task, resolved_version)]
    except KeyError as exc:
        published = sorted(HF_DATASET_REVISIONS)
        raise ValueError(
            f"Task {task!r} version {resolved_version!r} has no pinned Hugging Face revision, "
            f"published (task, version) pairs: {published}"
        ) from exc
