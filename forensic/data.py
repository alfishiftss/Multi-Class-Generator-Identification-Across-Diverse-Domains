import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ["Human", "ChatGPT", "Cohere", "Davinci", "BLOOMz", "Dolly"]
SEED = 440
SPLITS = ("train", "dev", "test")
TOKEN = re.compile(r"\w+|[^\w\s]|\n")
WIDTH = 160


def texts(split):
    series = pd.read_parquet(f"data/{split}.parquet", columns=["text"]).text
    assert not series.isna().any() and series.str.strip().ne("").all()
    return [unicodedata.normalize("NFC", t.replace("\r\n", "\n")) for t in series]


def labels(split):
    return pd.read_parquet(f"data/{split}.parquet", columns=["label"]).label.to_numpy()


def tokens(text):
    return TOKEN.findall(text.lower())


def edges(seq, width):
    half = width // 2
    return seq if len(seq) <= width else seq[:half] + seq[-(width-half):]


def encode(documents, vocab):
    ids = np.zeros((len(documents), WIDTH), np.int32)
    for i, text in enumerate(documents):
        terms = edges(tokens(text), WIDTH)
        ids[i, :len(terms)] = [vocab.get(t, 1) for t in terms]
    return ids


def prepare():
    counts = Counter()
    train = texts("train")
    for text in train:
        counts.update(tokens(text))
    vocab = {t: i for i, (t, _) in enumerate(counts.most_common(29998), 2)}
    Path("models/vocab.json").write_text(json.dumps(vocab))
    for split in SPLITS:
        ids = encode(train if split == "train" else texts(split), vocab)
        np.save(f"cache/{split}_ids.npy", ids)
        print(split, ids.shape, "OOV fraction", (ids == 1).sum() / (ids > 0).sum())


if __name__ == "__main__":
    prepare()
