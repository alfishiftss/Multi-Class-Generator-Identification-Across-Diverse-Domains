"""Use the frozen manifest for test predictions, then score the complete set."""
import gc
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from .data import labels, LABELS, SEED, texts
from .ensemble import BASE, pool, equal_prior
from .linear import transform
from .registry import metrics, style_frame


def infer(lock):
    from .neural import SequenceModel, tensors, predict, DEVICE
    import torch

    style = style_frame("test")
    preds = {}
    for name in ["RandomForest", "LightGBM", "Surprisal"]:
        features = style
        if name == "Surprisal":
            features = pd.concat([style, pd.read_parquet("cache/test_gpt.parquet")], axis=1)
        model = joblib.load(f"models/{name}.joblib")
        preds[name] = model.predict_proba(features)
        del model
    tfidf, scaler = joblib.load("models/tfidf.joblib")
    words = tfidf.transform(texts("test"))
    for name in ["Logistic", "NaiveBayes"]:
        x = transform(words, style, scaler, lock[name]["settings"]["style"])
        preds[name] = joblib.load(f"models/{name}.joblib").predict_proba(x)
    del words, x
    gc.collect()
    from .finetune import infer as predict_tuned
    preds["TunedBERT"] = predict_tuned(lock["TunedBERT"]["settings"])
    torch.cuda.empty_cache()
    torch.set_float32_matmul_precision("high")
    for name in BASE:
        if name in preds:
            continue
        inputs = tensors(name, "test")[1]
        model = SequenceModel(name, lock[name]["settings"], style.shape[1]).to(DEVICE)
        model.load_state_dict(torch.load(f"models/{name}.pt", map_location=DEVICE, weights_only=True))
        preds[name] = predict(model, inputs)
        print("Inferred", name, preds[name].shape)
        del model, inputs
    for name in ["Ensemble", "BatchPrior"]:
        pooled = pool(preds, **lock[name]["settings"])
        preds[name] = equal_prior(pooled) if name == "BatchPrior" else pooled
    return preds


def bootstrap(y, predictions, control):
    rng = np.random.default_rng(SEED)
    correct = np.array([p.argmax(1) == y for p in predictions.values()])
    baseline = list(predictions).index(control)
    draws = np.array([correct[:, rng.integers(len(y), size=len(y))].mean(1) for _ in range(1000)])
    delta = draws - draws[:, [baseline]]
    bounds = np.quantile(np.c_[draws, delta], [.025, .975], axis=0)
    lo, hi = bounds.reshape(2, 2, -1)
    return pd.DataFrame(dict(model=list(predictions), low=lo[0], high=hi[0],
                             vs_control_low=lo[1], vs_control_high=hi[1], control=control))


def score(lock, predictions):
    y = labels("test")
    np.save("results/targets.npy", y)
    reports, rows, matrices = [], [], {}
    for name, p in predictions.items():
        assert p.shape == (len(y), 6) and np.isfinite(p).all()
        assert np.allclose(p.sum(1), 1, atol=1e-5)
        report = classification_report(y, p.argmax(1), target_names=LABELS, output_dict=True,
                                       zero_division=0)
        for label, values in report.items():
            if label != "accuracy":
                reports.append(dict(model=name, label=label, **values))
        matrices[name] = confusion_matrix(y, p.argmax(1)).tolist()
        rows.append(dict(model=name, config=lock[name]["config"], dev_f1=lock[name]["f1"],
                         **metrics(y, p), weighted_f1=report["weighted avg"]["f1-score"]))
    control = max(BASE, key=lambda m: lock[m]["f1"])
    ci = bootstrap(y, predictions, control)
    table = pd.DataFrame(rows).merge(ci).sort_values("f1", ascending=False)
    table.to_csv("results/scores.csv", index=False)
    pd.DataFrame(reports).to_csv("results/classification.csv", index=False)
    Path("results/confusion.json").write_text(json.dumps(matrices, indent=2))
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    manifest = json.loads(Path("results/selection.json").read_text())
    predictions = infer(manifest)
    np.savez_compressed("results/probabilities.npz", **predictions)
    score(manifest, predictions)
