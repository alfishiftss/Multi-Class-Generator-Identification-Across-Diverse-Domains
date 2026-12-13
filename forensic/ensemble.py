"""Select the ensemble using development probabilities before opening the test labels."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from .registry import register, reset, winner

RECURRENT = ["SimpleRNN", "GRU", "LSTM", "BiSimpleRNN", "BiGRU", "BiLSTM"]
REQUIRED = ["RandomForest", "Logistic", "NaiveBayes", *RECURRENT, "BERT"]
BASE = REQUIRED + ["LightGBM", "Surprisal", "TunedBERT"]


def pool(predictions, members, method):
    values = np.stack([predictions[m] for m in members])
    if method == "arithmetic":
        return values.mean(0)
    return softmax(np.log(values.clip(1e-9)).mean(0), axis=1)


def equal_prior(p):
    """Separate transductive experiment. Assumes equal expected batch proportions."""
    q = p.astype(float).clip(1e-9)
    for _ in range(100):
        q /= q.sum(0)
        q /= q.sum(1, keepdims=True)
    return q


def select():
    predictions = {m: np.load(f"models/{m}_dev.npy") for m in BASE}
    ranked = sorted(BASE, key=lambda m: -winner(m)["f1"])
    rnn = [m for m in ranked if m in RECURRENT]
    diverse = ["NaiveBayes", "Logistic", "BERT", rnn[0], "Surprisal"]
    choices = [("A", ranked[:3], "arithmetic"), ("B", diverse, "arithmetic"),
               ("C", diverse, "geometric"), ("D", ranked[:5], "geometric")]
    for name in ["Ensemble", "BatchPrior"]:
        reset(name)
        for tag, members, method in choices:
            p = pool(predictions, members, method)
            if name == "BatchPrior":
                p = equal_prior(p)
            settings = dict(members=members, method=method)
            register(name, tag, settings, p)

    names = BASE + ["Ensemble", "BatchPrior"]
    history = []
    for m in names:
        runs = json.loads(Path(f"results/{m}.json").read_text())
        assert len({r["config"] for r in runs}) >= 3
        history.extend(runs)
    frame = pd.DataFrame(history)
    frame.to_csv("results/history.csv", index=False)
    best = frame.sort_values(["f1", "accuracy"], ascending=False, kind="stable")
    table = best.drop_duplicates(["model", "config"]).sort_values(["model", "config"])
    table.to_csv("results/tuning.csv", index=False)
    lock = {m: winner(m) for m in names}
    Path("results/selection.json").write_text(json.dumps(lock, indent=2))
    print(table[["model","config","epoch","accuracy","f1"]].round(4).to_string(index=False))


if __name__ == "__main__":
    select()
