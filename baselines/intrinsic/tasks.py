from dataclasses import dataclass
from typing import Callable

import pandas as pd

from iditarod.intrinsic.error_pattern.data import ERROR_TASK_LABELS, load_error_task_data
from iditarod.intrinsic.eval import ALL_METRICS as MULTICLASS_METRICS
from iditarod.intrinsic.latency_bottleneck.data import load_latency_bottleneck_data
from iditarod.intrinsic.latency_bottleneck.eval import (
    ALL_METRICS as LATENCY_BOTTLENECK_METRICS,
)
from iditarod.intrinsic.latency_bottleneck.eval import (
    POSITIVE_LABEL as LATENCY_BOTTLENECK_POSITIVE_LABEL,
)
from iditarod.config import LATENCY_BOTTLENECK_LABELS


@dataclass(frozen=True)
class IntrinsicTaskSpec:
    classes: tuple[str, ...]
    data_loader: Callable[..., dict[str, pd.DataFrame]]
    metrics: tuple[str, ...] = tuple(MULTICLASS_METRICS)
    positive_label: str | None = None


INTRINSIC_TASKS = {
    task: IntrinsicTaskSpec(classes=classes, data_loader=load_error_task_data)
    for task, classes in ERROR_TASK_LABELS.items()
}
INTRINSIC_TASKS["lb"] = IntrinsicTaskSpec(
    classes=LATENCY_BOTTLENECK_LABELS,
    data_loader=load_latency_bottleneck_data,
    metrics=LATENCY_BOTTLENECK_METRICS,
    positive_label=LATENCY_BOTTLENECK_POSITIVE_LABEL,
)


def resolve_intrinsic_task(task: str) -> IntrinsicTaskSpec:
    """Resolve the labels and loader for one supported intrinsic task."""
    try:
        return INTRINSIC_TASKS[task]
    except KeyError as error:
        raise ValueError(
            f"Unknown intrinsic task {task!r}; expected one of {sorted(INTRINSIC_TASKS)}."
        ) from error
