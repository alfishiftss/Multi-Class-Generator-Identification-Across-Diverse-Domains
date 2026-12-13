"""Tree baselines and matched feature-removal controls."""
import joblib
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier

from .data import labels, SEED
from .registry import register, reset, style_frame

FOREST = [(90, 12, 8), (150, 24, 2), (200, None, 1)]
BOOST = [(80, 15, .10), (160, 31, .08), (220, 15, .06)]


def fit():
    train, dev = map(style_frame, ("train", "dev"))
    y = labels("train")
    for name, grid in [("LightGBM", BOOST), ("RandomForest", FOREST)]:
        reset(name)
        for tag, (trees, size, value) in zip("ABC", grid):
            base = dict(n_estimators=trees, n_jobs=4, random_state=SEED)
            if name == "RandomForest":
                params = dict(**base, max_depth=size, min_samples_leaf=value)
                model = RandomForestClassifier(**params)
            else:
                params = dict(**base, num_leaves=size, learning_rate=value, verbosity=-1)
                model = LGBMClassifier(**params)
            model.fit(train, y)
            if register(name, tag, params, model.predict_proba(dev)):
                joblib.dump(model, f"models/{name}.joblib")


if __name__ == "__main__":
    fit()
