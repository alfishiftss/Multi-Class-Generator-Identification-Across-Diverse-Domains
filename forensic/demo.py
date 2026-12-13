"""Local single-document inference. No uploads, telemetry or text logs."""
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import unicodedata

import joblib
import numpy as np
import pandas as pd

from .data import encode, LABELS
from .ensemble import pool
from .linear import transform
from .style import measure

LOCK = json.loads(Path("results/selection.json").read_text())
OPTIONS = [x for x in LOCK if x != "BatchPrior"]
DEFAULT = max(OPTIONS, key=lambda m: LOCK[m]["f1"])


@lru_cache(maxsize=4)
def artifact(name):
    return joblib.load(f"models/{name}.joblib")


def predict(text, name=DEFAULT):
    if name not in OPTIONS or not text.strip():
        raise ValueError("Select a supported model and enter a nonempty document.")
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n"))
    features = pd.DataFrame([measure(text)]).astype("float32")
    settings = LOCK[name]["settings"]
    if name == "Ensemble":
        members = {key: predict(text, key) for key in settings["members"]}
        return pool(members, **settings)
    if name in ("LightGBM", "RandomForest"):
        return artifact(name).predict_proba(features)[0]
    if name in ("Logistic", "NaiveBayes"):
        tfidf, scaler = artifact("tfidf")
        x = transform(tfidf.transform([text]), features, scaler, settings["style"])
        return artifact(name).predict_proba(x)[0]
    if name == "Surprisal":
        from .surprisal import signals, load_reference
        values = pd.concat([features, signals([text], *load_reference())], axis=1)
        return artifact(name).predict_proba(values)[0]

    import torch
    from .neural import SequenceModel, predict as classify, DEVICE
    _, scaler = artifact("tfidf")
    z = scaler.transform(features).clip(-5, 5).astype(np.float32)
    style = torch.tensor(z, device=DEVICE)
    state = torch.load(f"models/{name}.pt", map_location=DEVICE, weights_only=True)
    if name == "TunedBERT":
        from .finetune import prefix_and_layer, inputs, Tuned, predict as classify_tuned
        tok, base, layer = prefix_and_layer()
        model = Tuned(layer, settings, z.shape[1]).to(DEVICE)
        model.load_state_dict(state)
        ids = torch.tensor(inputs([text], tok), device=DEVICE)
        return classify_tuned(base, [model], (ids, style))[0][0]
    if name == "BERT":
        from .bert import load_encoder, embed
        x = embed([text], *load_encoder()).astype(np.float16).astype(np.float32)
        norm = np.load("models/bert_norm.npz")
        x = ((x - norm["mean"]) / norm["std"]).clip(-5,5)
    else:
        vocab = json.loads(Path("models/vocab.json").read_text())
        x = encode([text], vocab)
    model = SequenceModel(name, settings, z.shape[1]).to(DEVICE)
    model.load_state_dict(state)
    return classify(model, (torch.tensor(x, device=DEVICE), style))[0]


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, kind, status=200):
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body.encode())

    def do_GET(self):
        page = Path("demo.html").read_text(encoding="utf8")
        options = "".join(f"<option>{m}</option>" for m in [DEFAULT]+[o for o in OPTIONS if o != DEFAULT])
        self.reply(page.replace("<!--models-->", options), "text/html")

    def do_POST(self):
        size = int(self.headers.get("Content-Length", 0))
        if size > 160000 or self.headers.get_content_type() != "application/json":
            self.reply("Unsupported request", "text/plain", 400)
            return
        try:
            item = json.loads(self.rfile.read(size))
            p = predict(item["text"], item["model"])
            self.reply(json.dumps(dict(zip(LABELS, map(float, p)))), "application/json")
        except (ValueError, TypeError, KeyError, AttributeError):
            self.reply("Check text and model selection.", "text/plain", 400)


if __name__ == "__main__":
    print("Open http://127.0.0.1:8440")
    HTTPServer(("127.0.0.1", 8440), Handler).serve_forever()
