"""Cache masked means from the frozen 12-layer cased BERT Base encoder."""
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import BertModel, BertTokenizerFast

from .data import edges, texts, SPLITS
from .word2vec import DEVICE


def load_encoder():
    path = "assets/bert"
    tok = BertTokenizerFast.from_pretrained(path, do_lower_case=False, local_files_only=True)
    model = BertModel.from_pretrained(path, local_files_only=True, add_pooling_layer=False)
    assert len(model.encoder.layer) == 12 and len(tok) == 28996
    model = model.eval().to(DEVICE)
    if DEVICE == "cuda":
        model.half()
    return tok, model


@torch.inference_mode()
def embed(batch, tokenizer, model):
    ids = tokenizer(batch, add_special_tokens=False, verbose=False)["input_ids"]
    rows = [[101] + edges(t, 94) + [102] for t in ids]
    ids = torch.tensor([t + [0]*(96-len(t)) for t in rows], device=DEVICE)
    mask = ids.ne(0)
    result = model(ids, attention_mask=mask, output_hidden_states=True)
    means = [(result.hidden_states[i] * mask.unsqueeze(2)).sum(1) / mask.sum(1, keepdim=True)
             for i in (4, 8, 12)]
    return torch.cat(means, 1).float().cpu().numpy()


def extract():
    tokenizer, encoder = load_encoder()
    print("Frozen BERT Base", DEVICE)
    for split in SPLITS:
        dest = Path(f"cache/{split}_bert.npy")
        if dest.exists():
            continue
        docs = texts(split)
        out = np.lib.format.open_memmap(dest.with_suffix(".part"), mode="w+",
                                        dtype=np.float16, shape=(len(docs), 2304))
        start = perf_counter()
        for i in range(0, len(docs), 64):
            out[i:i+64] = embed(docs[i:i+64], tokenizer, encoder)
            if i % 4096 == 0:
                print(split, i, round(perf_counter()-start, 1), "s")
        del out
        dest.with_suffix(".part").replace(dest)


if __name__ == "__main__":
    extract()
