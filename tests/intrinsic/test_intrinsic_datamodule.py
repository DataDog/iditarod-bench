import pandas as pd
import pytest

from baselines.intrinsic.datamodule import intrinsic_root_service_train_val_split


def test_root_service_validation_is_disjoint_stratified_and_deterministic() -> None:
    labels, traces = _grouped_labels_and_roots()

    train_a, val_a = intrinsic_root_service_train_val_split(labels, traces, 0.25)
    train_b, val_b = intrinsic_root_service_train_val_split(labels, traces, 0.25)

    assert set(train_a["trace_id"]) == set(train_b["trace_id"])
    assert set(val_a["trace_id"]) == set(val_b["trace_id"])
    assert set(train_a["label"]) == {"no_bottleneck", "has_bottleneck"}
    assert set(val_a["label"]) == {"no_bottleneck", "has_bottleneck"}
    services = traces.set_index("trace_id")["service"]
    train_services = set(services.reindex(train_a["trace_id"]))
    val_services = set(services.reindex(val_a["trace_id"]))
    assert train_services.isdisjoint(val_services)
    assert len(val_a) == 8


def test_root_service_validation_requires_multiple_services() -> None:
    labels, traces = _grouped_labels_and_roots(services=("only",))

    with pytest.raises(ValueError, match="at least two services"):
        intrinsic_root_service_train_val_split(labels, traces, 0.25)


def test_root_service_validation_honors_minimum_service_count() -> None:
    labels, traces = _grouped_labels_and_roots(
        services=tuple(f"service-{index}" for index in range(11))
    )

    train, val = intrinsic_root_service_train_val_split(
        labels,
        traces,
        val_ratio=0.15,
        min_val_services=4,
    )

    services = traces.set_index("trace_id")["service"]
    train_services = set(services.reindex(train["trace_id"]))
    val_services = set(services.reindex(val["trace_id"]))
    assert len(val_services) == 4
    assert len(train_services) == 7
    assert train_services.isdisjoint(val_services)


def _grouped_labels_and_roots(
    services: tuple[str, ...] = ("a", "b", "c", "d", "e", "f", "g", "h"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    records = [
        (
            f"{service}-{index}",
            "no_bottleneck" if index % 2 == 0 else "has_bottleneck",
            service,
        )
        for service in services
        for index in range(4)
    ]
    labels = pd.DataFrame(
        [(trace_id, label) for trace_id, label, _ in records],
        columns=["trace_id", "label"],
    )
    traces = pd.DataFrame(
        [(trace_id, "0", service) for trace_id, _, service in records],
        columns=["trace_id", "parent_id", "service"],
    )
    return labels, traces
