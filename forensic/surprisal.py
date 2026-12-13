"""Bonus experiment. Measure how surprising the document is to a fixed GPT-2."""
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier
from tokenizers import Tokenizer
from transformers import GPT2Model

from .data import SEED, SPLITS, labels, texts
from .registry import register, reset, style_frame
from .word2vec import DEVICE


def load_reference():
    model = GPT2Model.from_pretrained("assets/gpt2", local_files_only=True).to(DEVICE).eval()
    if DEVICE == "cuda":
        model.half()
    return Tokenizer.from_file("assets/gpt2/tokenizer.json"), model


@torch.inference_mode()
def signals(documents, tokenizer, model):
    seq = [t.ids for t in tokenizer.encode_batch(documents)]
    # Use a contiguous prefix. Causal attention cannot see the right padding.
    x = torch.tensor([(s[:97] + [50256] * 97)[:97] for s in seq], device=DEVICE)
    h = model(x[:, :-1], use_cache=False).last_hidden_state
    logits = h[:, 1::2] @ model.wte.weight.T
    target = logits.gather(2, x[:, 2::2, None])
    nll = logits.logsumexp(2) - target.squeeze(2)
    gap = logits.amax(2) - target.squeeze(2)
    ranks = (logits > target).sum(2)
    rows = []
    for ids, measures in zip(seq, torch.stack([nll, gap, ranks], 1).float().cpu().numpy()):
        loss, delta, rank = measures[:, :max(1, min(48, (len(ids)-1)//2))]
        row = {"bpe_length": len(ids), "bpe_unique": len(set(ids))/max(1,len(ids)),
               "top1": (rank == 0).mean(), "top10": (rank < 10).mean(),
               "top100": (rank < 100).mean(), "tail": (rank >= 1000).mean()}
        for tag, v in zip(["nll", "gap", "logrank"], [loss, delta, np.log1p(rank)]):
            row.update({tag: v.mean(), tag+"_sd": v.std(), tag+"_max": v.max(),
                        tag+"_early": v[:8].mean(), tag+"_late": v[-16:].mean()})
        rows.append(row)
    return pd.DataFrame(rows).astype("float32")


def extract():
    reference = load_reference()
    for split in SPLITS:
        dest = Path(f"cache/{split}_gpt.parquet")
        if dest.exists():
            continue
        docs = texts(split)
        start = perf_counter()
        blocks = []
        for i in range(0, len(docs), 32):
            blocks.append(signals(docs[i:i+32], *reference))
            if i % 4096 == 0:
                print(split, i, round(perf_counter()-start, 1))
        pd.concat(blocks, ignore_index=True).to_parquet(dest)


def combined(split):
    return pd.concat([style_frame(split), pd.read_parquet(f"cache/{split}_gpt.parquet")], axis=1)


def fit():
    train, dev = map(combined, ("train", "dev"))
    reset("Surprisal")
    for tag, trees, leaves, lr in [("A", 80, 15, .1), ("B", 160, 31, .08), ("C", 220, 15, .06)]:
        params = dict(n_estimators=trees, num_leaves=leaves, learning_rate=lr,
                      n_jobs=4, random_state=SEED, verbosity=-1)
        model = LGBMClassifier(**params).fit(train, labels("train"))
        if register("Surprisal", tag, params, model.predict_proba(dev)):
            joblib.dump(model, "models/Surprisal.joblib")


if __name__ == "__main__":
    extract()
    fit()
