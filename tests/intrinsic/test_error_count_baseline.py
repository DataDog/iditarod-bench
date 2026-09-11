import pandas as pd

from baselines.intrinsic.naive import num_errors_predict
from iditarod.intrinsic.data import probability_columns

CLASSES = ("isolated", "propagated", "no_error")


def test_num_errors_predict_supports_multiclass_error_pattern() -> None:
    train_labels, train_traces = _separated_error_count_data("train", repeats=20)
    eval_labels, eval_traces = _separated_error_count_data("eval", repeats=3)

    predictions = num_errors_predict(
        train_labels,
        eval_labels,
        pd.concat([train_traces, eval_traces], ignore_index=True),
        classes=CLASSES,
    )

    predicted_indices = predictions[probability_columns(CLASSES)].to_numpy().argmax(1)
    predicted_labels = [CLASSES[index] for index in predicted_indices]
    assert predicted_labels == eval_labels["label"].tolist()


def test_num_errors_predict_rejects_missing_status() -> None:
    labels = pd.DataFrame({"trace_id": ["trace"], "label": ["no_error"]})

    try:
        num_errors_predict(
            labels,
            labels,
            pd.DataFrame({"trace_id": ["trace"]}),
            classes=CLASSES,
        )
    except ValueError as error:
        assert str(error) == "traces missing columns: ['status']"
    else:
        raise AssertionError("missing status should be rejected")


def _separated_error_count_data(
    prefix: str,
    *,
    repeats: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = []
    traces = []
    for label, error_count in (("no_error", 0), ("isolated", 1), ("propagated", 5)):
        for repeat in range(repeats):
            trace_id = f"{prefix}-{label}-{repeat}"
            labels.append({"trace_id": trace_id, "label": label})
            statuses = ["error"] * error_count + ["ok"]
            traces.extend(
                {"trace_id": trace_id, "status": status} for status in statuses
            )
    return pd.DataFrame(labels), pd.DataFrame(traces)
