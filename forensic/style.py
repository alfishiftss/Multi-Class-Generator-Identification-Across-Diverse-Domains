"""Measure document-level signals without using provenance columns."""
import re
import zlib
from collections import Counter
from math import sqrt

import pandas as pd

from .data import texts, SPLITS

FUNCTION = """a an the my i we it its they our he she their them you this these that those
to at by as of in for from on with into is are was were be have has been can will may
would could should do does if or and so but also than up only all some there very no not
more how what which when where who here such about other one first overall however
including important additionally finally further both many different through most""".split()
WORD = re.compile(r"\w+")
SENT = re.compile(r"[.?!]+\s+|\n+")


def dispersion(values):
    mean = sum(values) / max(1, len(values))
    return sqrt(sum((v - mean)**2 for v in values) / max(1, len(values)))


def measure(raw):
    body = raw.strip()
    lower = body.lower()
    words = WORD.findall(lower)
    counts = Counter(words)
    n = max(len(words), 1)
    size = max(len(body), 1)
    sentences = [s.split() for s in SENT.split(body) if s]
    lengths = [len(s) for s in sentences]
    lines = body.splitlines()
    data = body.encode()
    features = {
        "edge_leading": len(raw) - len(raw.lstrip()),
        "edge_trailing": len(raw) - len(raw.rstrip()),
        "edge_newline": raw.startswith("\n"),
        "edge_space": raw.startswith(" "),
        "edge_endspace": raw.endswith(" "),
        "edge_endline": raw.endswith("\n"),
        "edge_double": raw.startswith("\n\n"),
        "length_chars": size, "length_words": n, "length_bytes": len(data),
        "length_lines": len(lines), "length_sent": len(sentences),
        "length_last": lengths[-1] if lengths else 0,
        "length_first": lengths[0] if lengths else 0,
        "ends_period": body.endswith("."),
        "ends_punct": body[-1:] in ".!?\"')]}",
        "ends_alpha": body[-1:].isalpha(),
        "starts_upper": body[:1].isupper(),
        "compression": len(zlib.compress(data, 1)) / size,
        "caps": sum(map(str.isupper, body)) / size,
        "digits": sum(map(str.isdigit, body)) / size,
        "nonascii": (len(data) - size) / size,
        "distinct": len(counts) / n,
        "singletons": sum(v == 1 for v in counts.values()) / n,
        "top": max(counts.values(), default=0) / n,
        "sentence_avg": n / max(1, len(sentences)),
        "sentence_std": dispersion(lengths),
        "word_avg": sum(map(len, words)) / n,
        "word_std": dispersion(list(map(len, words))),
        "repeated_lines": 1 - len(set(lines)) / max(1, len(lines)),
        "initial_variety": len({s[0] for s in sentences if s}) / max(1, len(sentences)),
        "list": len(re.findall(r"(?m)^\s*(?:\d+[.)]|[-*]) ", body)) / n,
    }
    for k in (2, 3, 5):
        grams = zip(*(words[j:] for j in range(k)))
        features[f"repeat_{k}"] = 1 - len(set(grams)) / max(1, n-k+1)
    marks = list(" .,;:!?-_/()[]'\"%$\\<>#*&=\n\t") + ["  ", "\n\n", "...", ". ", ", ", "’", "“", "—"]
    features.update({f"mark_{i}": body.count(c)/size for i, c in enumerate(marks)})
    features.update({f"word_{w}": counts[w]/n for w in FUNCTION})
    return features


if __name__ == "__main__":
    for split in SPLITS:
        blocks = []
        docs = texts(split)
        for start in range(0, len(docs), 4000):
            blocks.append(pd.DataFrame(map(measure, docs[start:start+4000])).astype("float32"))
        frame = pd.concat(blocks, ignore_index=True)
        frame.to_parquet(f"cache/{split}_style.parquet")
        print(split, frame.shape)
