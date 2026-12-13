"""Train Word2Vec CBOW with negative sampling on training windows."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import SEED

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def train():
    torch.manual_seed(SEED)
    seq = torch.tensor(np.load("cache/train_ids.npy"), device=DEVICE).long()
    freq = seq.flatten().bincount(minlength=30000).float()
    freq[0] = 0
    distribution = (freq ** 0.75).cumsum(0)
    distribution = distribution / distribution[-1]
    valid = torch.where(seq.flatten() > 0)[0]
    context = nn.Embedding(30000, 64, padding_idx=0, device=DEVICE)
    target = nn.Embedding(30000, 64, device=DEVICE)
    nn.init.zeros_(target.weight)
    opt = torch.optim.Adam([context.weight, target.weight], lr=0.015)
    offsets = torch.tensor([-2, -1, 1, 2], device=DEVICE)
    print("CBOW on", DEVICE, len(valid), "targets")
    for epoch in range(2):
        losses = []
        for indices in valid[torch.randperm(len(valid), device=DEVICE)].split(8192):
            row = indices[:, None] // seq.size(1)
            col = indices[:, None] % seq.size(1) + offsets
            words = seq[row, col.clamp(0, seq.size(1)-1)]
            words[(col < 0) | (col >= seq.size(1))] = 0
            hidden = context(words).sum(1) / words.ne(0).sum(1, keepdim=True).clamp_min(1)
            noise = torch.searchsorted(distribution, torch.rand(len(indices), 5, device=DEVICE))
            candidates = torch.cat([seq.flatten()[indices, None], noise], 1)
            scores = (hidden[:, None] * target(candidates)).sum(2)
            loss = -(F.logsigmoid(scores[:, 0]) + F.logsigmoid(-scores[:, 1:]).sum(1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        print("Epoch", epoch+1, "loss", torch.stack(losses).mean().item())
    np.save("models/word2vec.npy", context.weight.detach().cpu().numpy())


if __name__ == "__main__":
    train()
