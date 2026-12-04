from pathlib import Path

HF_COLLECTION_URL = (
    "https://huggingface.co/collections/Datadog/iditarod-6b0e712b8d31eaa7c4ff7fc0"
)
HF_LEADERBOARD_URL = "https://huggingface.co/spaces/Datadog/Iditarod"
DEFAULT_DATA_ROOT = Path("data")

HF_DATASET_REPOS = {
    "tr": "Datadog/Iditarod-TR",
    "fd": "Datadog/Iditarod-FD",
    "ep": "Datadog/Iditarod-EP",
    "lb": "Datadog/Iditarod-LB",
}
HF_DATASET_REVISIONS = {
    "ep": "82228609d1aa522760ea3a3b6f1b431adc38f596",
    "lb": "235e43dfe8f05960b9747823f0e54918d2c22693",
    "tr": "796837227d2c109e2bd6caf40329c7b6c7ec8a1c",
    "fd": "4d5a98acde8cfbe9ddae68beacd91f88fe4502e2",
}
OFFICIAL_SEEDS = (13, 75, 142, 271, 404)

# Local directory layout versions used by manual data_root trees and baseline caches.
TR_VERSION = "0.2.3"
FD_VERSION = "0.7.0"
EP_VERSION = "0.4.0"
LB_VERSION = "0.2.2"
TASK_PREFIXES = {
    "tr": f"TraceRetrieval/v{TR_VERSION}",
    "fd": f"FaultyDeployment/v{FD_VERSION}",
    "ep": f"ErrorPattern/v{EP_VERSION}",
    "lb": f"LatencyBottleneck/v{LB_VERSION}",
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
