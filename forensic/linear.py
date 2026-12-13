"""Sparse lexical models. All fitted transformations use training data only."""
import joblib
import numpy as np
from scipy.sparse import hstack, vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import normalize, StandardScaler

from .data import labels, texts, SEED
from .registry import register, reset, style_frame

GRID = [
    dict(alpha=1., C=1., style=False),
    dict(alpha=.10, C=3., style=True),
    dict(alpha=.01, C=10., style=True),
]


def transform(matrix, style, scaler, with_style):
    if not with_style:
        return matrix
    z = scaler.transform(style).clip(-5, 5)
    signed = np.hstack([z.clip(min=0), (-z).clip(min=0)])
    return hstack([matrix, normalize(signed)], format="csr")


def fit():
    tr, va = map(style_frame, ("train", "dev"))
    scaler = StandardScaler().fit(tr)
    tfidf = TfidfVectorizer(max_features=16000, sublinear_tf=True,
                            token_pattern=r"(?u)\b\w+\b|[^\w\s]|\n", dtype=np.float32)
    docs = texts("train")
    tfidf.fit(docs)
    train = vstack([tfidf.transform(docs[i:i+2000]) for i in range(0, len(docs), 2000)])
    del docs
    dev = tfidf.transform(texts("dev"))
    joblib.dump((tfidf, scaler), "models/tfidf.joblib")
    y = labels("train")
    for name in ["NaiveBayes", "Logistic"]:
        reset(name)
    for tag, params in zip("ABC", GRID):
        x = transform(train, tr, scaler, params["style"])
        v = transform(dev, va, scaler, params["style"])
        for name, model in [
            ("NaiveBayes", MultinomialNB(alpha=params["alpha"])),
            ("Logistic", LogisticRegression(C=params["C"], max_iter=350, tol=.0002,
                                             random_state=SEED)),
        ]:
            model.fit(x, y)
            if register(name, tag, params, model.predict_proba(v)):
                joblib.dump(model, f"models/{name}.joblib")
        del x, v


if __name__ == "__main__":
    fit()
