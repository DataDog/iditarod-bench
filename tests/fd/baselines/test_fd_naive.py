import pandas as pd

from baselines.fd.naive import majority_predict, prior_random_predict


def test_fd_naive_preserves_priors_seed_and_eval_row_order():
    train = pd.DataFrame({"instance_id": ["a", "b", "c"], "label": [0, 1, 1]})
    evaluation = pd.DataFrame(
        {"instance_id": ["z", "x", "z"], "label": [1, 0, 1]}, index=[8, 3, 1]
    )
    before = evaluation.copy(deep=True)
    expected = pd.DataFrame({"instance_id": ["z", "x", "z"], "score": [2 / 3] * 3})
    pd.testing.assert_frame_equal(majority_predict(train, evaluation), expected)
    expected["score"] = [0.6394267984578837, 0.025010755222666936, 0.27502931836911926]
    pd.testing.assert_frame_equal(prior_random_predict(train, evaluation), expected)
    pd.testing.assert_frame_equal(prior_random_predict(train, evaluation, seed=42), expected)
    # The random baseline ignores both train prevalence and eval labels.
    pd.testing.assert_frame_equal(
        prior_random_predict(train.assign(label=0), evaluation.assign(label=0)), expected
    )
    assert prior_random_predict(train, evaluation, seed=7)["score"].tolist() != expected["score"].tolist()
    pd.testing.assert_frame_equal(evaluation, before)
    assert majority_predict(train, evaluation.iloc[:0]).columns.tolist() == ["instance_id", "score"]
    assert prior_random_predict(train, evaluation.iloc[:0]).empty
