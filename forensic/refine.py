"""Follow up lexical and style results with matched validation controls."""
import joblib
from scipy.sparse import vstack
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from .data import labels, texts, SEED
from .registry import register, winner


def refine():
    tfidf, _ = joblib.load("models/tfidf.joblib")
    docs = texts("train")
    x = vstack([tfidf.transform(docs[i:i+2000]) for i in range(0, len(docs), 2000)])
    del docs
    v = tfidf.transform(texts("dev"))
    for name in ["NaiveBayes", "Logistic"]:
        assert winner(name)
    params = dict(alpha=.01, C=3., style=False)
    for name, model in [
        ("NaiveBayes", MultinomialNB(alpha=.01)),
        ("Logistic", LogisticRegression(C=3., max_iter=350, tol=.0002, random_state=SEED))
    ]:
        model.fit(x, labels("train"))
        if register(name, "D", params, model.predict_proba(v)):
            joblib.dump(model, f"models/{name}.joblib")


if __name__ == "__main__":
    refine()
