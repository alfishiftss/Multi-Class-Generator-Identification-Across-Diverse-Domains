"""Describe fixed splits and quantify collisions without changing benchmark rows."""
from collections import Counter
from hashlib import blake2b
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .data import LABELS, SPLITS, tokens


def fingerprint(text):
    return blake2b(" ".join(text.lower().split()).encode(), digest_size=16).digest()


def audit():
    seen = set()
    raw_seen = set()
    records, summaries, domains = [], [], []
    for split in SPLITS:
        frame = pd.read_parquet(f"data/{split}.parquet")
        words = frame.text.map(lambda text: len(text.split()))
        raw = set(frame.text.map(lambda t: blake2b(t.encode(), digest_size=16).digest()))
        keys = frame.text.map(fingerprint)
        records.append(dict(split=split, rows=len(frame), missing=int(frame.isna().sum().sum()),
                            empty=int(words.eq(0).sum()), duplicate=len(frame)-len(raw),
                            normalized_duplicate=int(keys.duplicated().sum()),
                            raw_overlap=len(raw & raw_seen), normalized_overlap=len(set(keys) & seen),
                            conflicts=int(frame.groupby(keys).label.nunique().gt(1).sum())))
        seen.update(keys)
        raw_seen.update(raw)
        for label, part in frame.groupby("label"):
            size = words.loc[part.index]
            summaries.append(dict(split=split, author=LABELS[label], count=len(part),
                                  mean=size.mean(), p25=size.quantile(.25), median=size.median(),
                                  p75=size.quantile(.75), maximum=size.max(),
                                  leading=part.text.str.match(r"^\s").mean(),
                                  trailing=part.text.str.contains(r"\s$").mean()))
        for source, group in frame.groupby("source", dropna=False):
            domains.append(dict(split=split, source=source, **{
                label: int(group.label.eq(i).sum()) for i, label in enumerate(LABELS)}))
        if split == "train":
            clouds = {}
            for i, name in enumerate(LABELS):
                counts = Counter(t for doc in frame.loc[frame.label == i, "text"] for t in tokens(doc)
                                 if len(t) > 2 and t.isalpha() and t not in ENGLISH_STOP_WORDS)
                clouds[name] = dict(counts.most_common(60))
            Path("results/words.json").write_text(json.dumps(clouds))
        print(records[-1])
        del frame
    for name, rows in [("audit", records), ("summary", summaries), ("domains", domains)]:
        pd.DataFrame(rows).to_csv(f"results/{name}.csv", index=False)


if __name__ == "__main__":
    audit()
