import random as _random

import pandas as pd


def majority_predict(train_labels: pd.DataFrame, eval_labels: pd.DataFrame) -> pd.DataFrame:
    """Constant score = train faulty rate for every eval instance."""
    prior = float(train_labels["label"].astype(int).mean())
    return pd.DataFrame({
        "instance_id": eval_labels["instance_id"].values,
        "score": prior,
    })


def prior_random_predict(
    train_labels: pd.DataFrame,
    eval_labels: pd.DataFrame,
    seed: int = 42,
) -> pd.DataFrame:
    """Uniform-random scores (seeded). Random ranking; AUROC ~ 0.5, AUPRC ~ prevalence."""
    rng = _random.Random(seed)
    return pd.DataFrame({
        "instance_id": eval_labels["instance_id"].values,
        "score": [rng.random() for _ in range(len(eval_labels))],
    })
