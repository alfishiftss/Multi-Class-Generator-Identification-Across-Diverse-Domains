"""Validation-only scoring and checkpoint selection."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

from .data import labels


def metrics(y, probabilities):
    pred = probabilities.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return dict(accuracy=accuracy_score(y, pred), precision=p, recall=r, f1=f)


def style_frame(split):
    return pd.read_parquet(f"cache/{split}_style.parquet")


def standardize(train, other):
    scaler = StandardScaler().fit(train)
    return [np.clip(scaler.transform(x), -5, 5).astype("float32") for x in (train, other)]


def register(name, config, settings, probabilities, epoch=0):
    scores = metrics(labels("dev"), probabilities)
    row = dict(model=name, config=config, epoch=epoch, **scores, settings=settings)
    file = Path(f"results/{name}.json")
    history = json.loads(file.read_text()) if file.exists() else []
    history.append(row)
    file.write_text(json.dumps(history, indent=2))
    best = max(history, key=lambda x: (x["f1"], x["accuracy"]))
    print(name, config, epoch, {k: round(v,4) for k,v in scores.items()}, flush=True)
    if best is row:
        np.save(f"models/{name}_dev.npy", probabilities)
        return True
    return False


def reset(name):
    Path(f"results/{name}.json").unlink(missing_ok=True)


def winner(name):
    history = json.loads(Path(f"results/{name}.json").read_text())
    return max(history, key=lambda x: (x["f1"], x["accuracy"]))
