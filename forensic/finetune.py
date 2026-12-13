"""Partial BERT fine-tuning. Reuse the frozen prefix within each minibatch."""
import copy
import numpy as np
import torch
from torch import nn

from .bert import load_encoder
from .data import labels, texts, SEED, edges
from .registry import register, reset, standardize, style_frame
from .word2vec import DEVICE

GRID = [
    dict(lr=3e-5, dropout=.15, style=False),
    dict(lr=3e-5, dropout=.15, style=True),
    dict(lr=1e-4, dropout=.30, style=True),
]
BATCH = 48


def inputs(documents, tok):
    ids = tok(documents, add_special_tokens=False, verbose=False)["input_ids"]
    rows = [[101] + edges(seq, 94) + [102] for seq in ids]
    return [r + [0]*(96-len(r)) for r in rows]


def features(split, tok, z):
    docs = texts(split)
    ids = np.zeros((len(docs), 96), dtype=np.int32)
    for start in range(0, len(docs), 512):
        rows = inputs(docs[start:start+512], tok)
        ids[start:start+len(rows)] = rows
    return torch.tensor(ids, device=DEVICE), torch.tensor(z, device=DEVICE)


def prefix_and_layer():
    tok, base = load_encoder()
    last = base.encoder.layer[-1].float()
    base.encoder.layer = base.encoder.layer[:-1]
    base.config.num_hidden_layers = 11
    return tok, base.requires_grad_(False), last


class Tuned(nn.Module):
    def __init__(self, layer, settings, n_style):
        super().__init__()
        self.layer = copy.deepcopy(layer)
        self.style = settings["style"]
        self.norm = nn.LayerNorm(768)
        self.head = nn.Sequential(nn.Dropout(settings["dropout"]),
                                  nn.Linear(768 + (n_style if self.style else 0), 6))

    def forward(self, h, mask, style):
        bias = (~mask[:, None, None, :]).to(h.dtype) * -10000.
        output = self.layer(h, attention_mask=bias)[0]
        pooled = (output * mask.unsqueeze(2)).sum(1) / mask.sum(1, keepdim=True)
        x = self.norm(pooled.float())
        if self.style:
            x = torch.cat([x, style], 1)
        return self.head(x)


def batches(base, data, order):
    ids, style = data
    for idx in order.split(BATCH):
        mask = ids[idx].ne(0)
        with torch.no_grad():
            h = base(ids[idx], attention_mask=mask).last_hidden_state
        yield idx, (h, mask, style[idx])


def autocast():
    return torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda")


@torch.no_grad()
def predict(base, models, data):
    predictions = [[] for m in models]
    for m in models:
        m.eval()
    for _, args in batches(base, data, torch.arange(len(data[0]), device=DEVICE)):
        for m, p in zip(models, predictions):
            with autocast():
                p.append(m(*args).float().softmax(1).cpu())
    return [torch.cat(p).numpy() for p in predictions]


def fit():
    reset("TunedBERT")
    torch.manual_seed(SEED)
    tok, base, layer = prefix_and_layer()
    z = standardize(style_frame("train"), style_frame("dev"))
    train, dev = [features(s, tok, a) for s, a in zip(["train", "dev"], z)]
    y = torch.tensor(labels("train").copy(), device=DEVICE)
    models, optimizers, scalers = [], [], []
    for params in GRID:
        torch.manual_seed(SEED)
        model = Tuned(layer, params, z[0].shape[1]).to(DEVICE).train()
        opt = torch.optim.AdamW([{"params": model.layer.parameters(), "lr": params["lr"]},
                                 {"params": model.norm.parameters()},
                                 {"params": model.head.parameters()}], lr=.001)
        models.append(model)
        optimizers.append(opt)
        scalers.append(torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda"))
    order = torch.randperm(len(y), device=DEVICE)
    for step, (idx, args) in enumerate(batches(base, train, order)):
        for model, opt, scaler in zip(models, optimizers, scalers):
            opt.zero_grad(set_to_none=True)
            with autocast():
                loss = nn.functional.cross_entropy(model(*args), y[idx])
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(opt)
            scaler.update()
        if step % 100 == 0:
            print("BERT block 12", step, float(loss.detach()))
    for tag, params, model, p in zip("ABC", GRID, models, predict(base, models, dev)):
        if register("TunedBERT", tag, params, p, epoch=1):
            torch.save(model.state_dict(), "models/TunedBERT.pt")


def infer(settings):
    tok, base, layer = prefix_and_layer()
    z = standardize(style_frame("train"), style_frame("test"))[1]
    data = features("test", tok, z)
    model = Tuned(layer, settings, z.shape[1]).to(DEVICE)
    model.load_state_dict(torch.load("models/TunedBERT.pt", map_location=DEVICE, weights_only=True))
    return predict(base, [model], data)[0]


if __name__ == "__main__":
    fit()
