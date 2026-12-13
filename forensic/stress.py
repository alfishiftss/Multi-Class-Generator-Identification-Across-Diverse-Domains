"""Diagnostic after selection. Simulate a paste operation that trims outer spaces."""
import joblib
import numpy as np
import pandas as pd

from .data import labels
from .registry import metrics, style_frame


def run():
    out = []
    for name in ["RandomForest", "LightGBM"]:
        model = joblib.load(f"models/{name}.joblib")
        for split in ["dev", "test"]:
            x = style_frame(split)
            y = labels(split)
            p = model.predict_proba(x)
            x.loc[:, x.columns.str.startswith("edge_")] = 0
            q = model.predict_proba(x)
            out.append(dict(model=name, split=split, original=metrics(y,p)["f1"],
                            trimmed=metrics(y,q)["f1"], changed=np.mean(p.argmax(1) != q.argmax(1)),
                            human_recall=np.mean(q[y==0].argmax(1)==0)))
    df = pd.DataFrame(out)
    df.to_csv("results/stress.csv", index=False)
    print(df)


if __name__ == "__main__":
    run()
