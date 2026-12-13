"""Fixed-configuration retraining on development data comparisons only."""
import pandas as pd
from lightgbm import LGBMClassifier

from .data import labels
from .registry import metrics, style_frame, winner


def study():
    train, dev = map(style_frame, ("train", "dev"))
    params = winner("LightGBM")["settings"]
    rows = []
    for title, remove in [
        ("All style features", ()),
        ("Trim outer whitespace", ("edge_",)),
        ("Remove explicit lengths", ("length_",)),
        ("Remove function words", ("word_",)),
        ("Trim and remove lengths", ("edge_", "length_")),
    ]:
        cols = [c for c in train if not c.startswith(remove)]
        model = LGBMClassifier(**params).fit(train[cols], labels("train"))
        result = metrics(labels("dev"), model.predict_proba(dev[cols]))
        print(title, result)
        rows.append(dict(variant=title, columns=len(cols), **result))
    pd.DataFrame(rows).to_csv("results/ablation.csv", index=False)


if __name__ == "__main__":
    study()
