"""Train recurrent encoders and BERT classification heads on the same split."""
import argparse

import numpy as np
import torch
from torch import nn

from .data import labels, SEED
from .registry import register, reset, standardize, style_frame
from .word2vec import DEVICE

CELLS = {"SimpleRNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}
RECURRENT = [prefix + cell for prefix in ("", "Bi") for cell in CELLS]
RNN_GRID = [
    dict(width=32, dropout=.20, lr=.004, style=False),
    dict(width=32, dropout=.20, lr=.004, style=True),
    dict(width=64, dropout=.35, lr=.003, style=True),
]
BERT_GRID = [
    dict(width=128, dropout=.25, lr=.002, style=False, layers=1),
    dict(width=128, dropout=.25, lr=.002, style=True, layers=1),
    dict(width=256, dropout=.4, lr=.001, style=True, layers=3),
]
BATCH = 512
EPOCHS = 5


class SequenceModel(nn.Module):
    def __init__(self, name, params, style_size):
        super().__init__()
        hidden = params["width"]
        extra = style_size if params["style"] else 0
        self.use_style = params["style"]
        self.bert = name == "BERT"
        if self.bert:
            features = 768 * params["layers"]
            self.project = nn.Sequential(nn.Dropout(params["dropout"]),
                                         nn.Linear(features, hidden), nn.GELU())
            pooled = hidden
        else:
            vectors = torch.from_numpy(np.load("models/word2vec.npy"))
            self.embedding = nn.Embedding.from_pretrained(vectors, freeze=False, padding_idx=0)
            both = name.startswith("Bi")
            cell = CELLS[name.removeprefix("Bi")]
            self.encoder = cell(64, hidden, batch_first=True, bidirectional=both)
            pooled = hidden * (4 if both else 2)
        self.classifier = nn.Sequential(nn.Linear(pooled + extra, 128), nn.GELU(),
                                        nn.Dropout(params["dropout"]), nn.Linear(128, 6))

    def forward(self, x, style):
        if self.bert:
            summary = self.project(x[:, -self.project[1].in_features:])
        else:
            out, _ = self.encoder(self.embedding(x))
            valid = x.ne(0).unsqueeze(-1)
            mean = (out * valid).sum(1) / valid.sum(1).clamp_min(1)
            peak = out.masked_fill(~valid, -1e4).amax(1)
            summary = torch.cat([mean, peak], 1)
        if self.use_style:
            summary = torch.cat([summary, style], 1)
        return self.classifier(summary)


def tensors(name, split):
    styles = standardize(style_frame("train"), style_frame(split))
    if name == "BERT":
        arrays = [np.load(f"cache/{s}_bert.npy", mmap_mode="r") for s in ("train", split)]
        means = arrays[0].mean(0, dtype=np.float64).astype(np.float32)
        std = arrays[0].std(0, dtype=np.float32).clip(min=1e-5)
        np.savez("models/bert_norm.npz", mean=means, std=std)
        values = [((torch.as_tensor(np.array(a), device=DEVICE).float()
                    - torch.tensor(means, device=DEVICE)) / torch.tensor(std, device=DEVICE)).clamp(-5, 5)
                  for a in arrays]
    else:
        values = [torch.tensor(np.load(f"cache/{s}_ids.npy"), device=DEVICE)
                  for s in ("train", split)]
    return [(x, torch.as_tensor(style, device=DEVICE)) for x, style in zip(values, styles)]


@torch.no_grad()
def predict(model, inputs):
    model.eval()
    x, styles = inputs
    return torch.cat([model(a, b).softmax(1) for a, b in
                      zip(x.split(BATCH), styles.split(BATCH))]).cpu().numpy()


def train(names):
    torch.set_float32_matmul_precision("high")
    y = torch.tensor(labels("train").copy(), device=DEVICE)
    print("Training on", DEVICE)
    for name in names:
        reset(name)
        (x, styles), dev = tensors(name, "dev")
        grid = BERT_GRID if name == "BERT" else RNN_GRID
        for tag, params in zip("ABC", grid):
            torch.manual_seed(SEED)
            model = SequenceModel(name, params, styles.shape[1]).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=params["lr"])
            for epoch in range(1, EPOCHS+1):
                model.train()
                for idx in torch.randperm(len(y), device=DEVICE).split(BATCH):
                    logits = model(x[idx], styles[idx])
                    loss = nn.functional.cross_entropy(logits, y[idx])
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    opt.step()
                if register(name, tag, params, predict(model, dev), epoch):
                    torch.save(model.state_dict(), f"models/{name}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*", default=RECURRENT + ["BERT"])
    train(parser.parse_args().models)
