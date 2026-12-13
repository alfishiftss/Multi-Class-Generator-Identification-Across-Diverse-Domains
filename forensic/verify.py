"""Recompute the reported statistics independently of the training checkpoints."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report

from .data import labels, LABELS
from .ensemble import REQUIRED, pool, equal_prior
from .registry import metrics, winner


def verify():
    y = labels("test") if Path("data/test.parquet").exists() else np.load("results/targets.npy")
    p = np.load("results/probabilities.npz")
    scores = pd.read_csv("results/scores.csv").set_index("model")
    reports = pd.read_csv("results/classification.csv")
    trials = pd.read_csv("results/tuning.csv")
    matrices = json.loads(Path("results/confusion.json").read_text())
    lock = json.loads(Path("results/selection.json").read_text())
    assert len(REQUIRED) == 10 and all(m in lock for m in REQUIRED)
    assert set(lock) == set(scores.index) == set(p.files)
    assert len(y) == 18000 and (np.bincount(y) == 3000).all()
    for name, info in lock.items():
        assert winner(name) == info
        runs = trials[trials.model == name]
        assert runs.config.nunique() >= 3 and np.isclose(info["f1"], runs.f1.max())
        assert p[name].shape == (18000, 6) and np.isfinite(p[name]).all()
        assert np.allclose(p[name].sum(1), 1, atol=1e-5)
        for k, v in metrics(y, p[name]).items():
            assert np.isclose(v, scores.loc[name,k])
        pred = p[name].argmax(1)
        assert np.array_equal(confusion_matrix(y, pred), matrices[name])
        r = classification_report(y, pred, target_names=LABELS, output_dict=True, zero_division=0)
        rows = reports[reports.model == name].set_index("label")
        assert len(rows) == 8
        for label, row in rows.iterrows():
            for key in ["precision", "recall", "f1-score", "support"]:
                assert np.isclose(row[key], r[label][key])
    for name in ["BatchPrior", "Ensemble"]:
        val = pool(p, **lock[name]["settings"])
        if name == "BatchPrior":
            val = equal_prior(val)
        assert np.allclose(val, p[name])
    print(f"Verified {len(trials)} configurations, {len(scores)} test reports and matrices, {len(y):,} essays.")
    print("All winners match the validation histories. All metrics match the saved predictions.")


if __name__ == "__main__":
    verify()
