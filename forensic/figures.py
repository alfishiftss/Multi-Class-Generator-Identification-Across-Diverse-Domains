"""Publication and notebook graphics from the saved experiment tables."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from wordcloud import WordCloud

from .data import LABELS, SEED

INK, SEA, GOLD, GREY = "#17344c", "#007975", "#b54a25", "#587185"
SHORT = ["Hu", "Ch", "Co", "Da", "Bl", "Do"]
HEAT = LinearSegmentedColormap.from_list("sea", ["#f4f7fa", "#8acfca", "#007776", "#0c324c"])
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False, "text.color": INK,
                     "xtick.color": GREY, "ytick.color": INK, "axes.titlecolor": INK,
                     "axes.titleweight": "bold", "axes.labelcolor": INK, "xtick.major.size": 0,
                     "ytick.major.size": 0, "axes.titlepad": 11, "figure.facecolor": "white"})


def save(fig, name):
    fig.savefig(f"figures/{name}.png", dpi=200, bbox_inches="tight", pad_inches=.13)
    plt.close(fig)


def eda():
    stats = pd.read_csv("results/summary.csv")
    tr = stats.query("split == 'train'")
    va = stats.query("split == 'dev'")
    y = np.arange(6)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), gridspec_kw={"width_ratios":[1,1.3,1]})
    for ax, title in zip(axes, ["Training rows", "Median words", "Leading whitespace"]):
        ax.set_title(title, loc="left")
        ax.set_yticks(y, LABELS if ax is axes[0] else [])
        ax.set_ylim(5.6,-.6)
        ax.grid(axis="x", color="#e1e8ed", lw=.7)
        ax.set_axisbelow(True)
    axes[0].barh(y, tr["count"], height=.52, color=INK)
    axes[0].set(xticks=[0,6000,12000], xlim=(0,12700))
    for i, count in enumerate(tr["count"]):
        axes[0].text(count-340, i, f"{count:,}", color="white", ha="right", va="center")
    for ax, field, mult in [(axes[1], "median", 1), (axes[2], "leading", 100)]:
        a, b = tr[field].values*mult, va[field].values*mult
        ax.hlines(y, a, b, color="#b7c9d4", lw=3)
        ax.scatter(a,y, s=70, color=SEA, label="Train", zorder=2)
        ax.scatter(b,y, s=46, color=GOLD, marker="D", label="Development", zorder=3)
    axes[1].set(xticks=[100,200,300,400], xlim=(75,480))
    axes[2].set(xticks=[0,25,50,75,100], xticklabels=["0%","25%","50%","75%","100%"],xlim=(-6,106))
    axes[1].legend(ncol=2, loc="upper center", bbox_to_anchor=(.5,-.1), frameon=False)
    save(fig, "corpus")
    fig, axes = plt.subplots(2, 3, figsize=(12, 4.7))
    cloud = json.loads(Path("results/words.json").read_text())
    for ax, name in zip(axes.flat, LABELS):
        wc = WordCloud(background_color="white", width=720, height=305, random_state=SEED,
                       prefer_horizontal=1., max_words=23, colormap="viridis",
                       relative_scaling=.55).generate_from_frequencies(cloud[name])
        wc.recolor(color_func=lambda *args, **k: [INK, SEA, GOLD, GREY][len(k["word"]) % 4])
        ax.imshow(wc)
        ax.set_title(name, loc="left", pad=2)
        ax.axis("off")
    fig.tight_layout()
    save(fig, "clouds")


def matrix_grid(names, filename, columns=2):
    data = json.loads(Path("results/confusion.json").read_text())
    rows = (len(names)+columns-1)//columns
    fig, axes = plt.subplots(rows, columns, figsize=(columns*4.2, rows*3.95), squeeze=False)
    for ax, name in zip(axes.flat, names):
        counts = np.array(data[name])
        ratio = counts/counts.sum(1, keepdims=True)
        ax.imshow(ratio, vmin=0, vmax=1, cmap=HEAT)
        for (i,j), v in np.ndenumerate(counts):
            ax.text(j,i,str(v),ha="center",va="center",fontsize=10,
                    color="white" if ratio[i,j]>.52 else INK)
        ax.set_xticks(range(6),SHORT)
        ax.set_yticks(range(6),SHORT)
        ax.set_title(name, loc="left", pad=6)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    fig.tight_layout(pad=.8, w_pad=.6, h_pad=1.3)
    save(fig, filename)


def performance():
    scores = pd.read_csv("results/scores.csv")
    regular = scores.query("model != 'BatchPrior'")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    y = np.arange(len(regular))
    ax.barh(y, 100*regular.f1, color=[SEA]+[INK]*(len(y)-1), height=.62)
    for i, f in enumerate(regular.f1):
        ax.text(100*f-1, i, f"{100*f:.1f}", ha="right",va="center",color="white",weight="bold")
    ax.set_yticks(y, regular.model)
    ax.set_xlim(0,100)
    ax.invert_yaxis()
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e1e8ed")
    ax.set_title("Test macro F1 (%)  /  Single-document predictions", loc="left")
    save(fig,"comparison")
    table = pd.read_csv("results/tuning.csv")
    nn = table[table.epoch>0].pivot(index="model",columns="config",values="f1")*100
    fig, (a,b) = plt.subplots(1,2,figsize=(11,3.4),gridspec_kw={"width_ratios":[1,1.4]})
    a.imshow(nn,cmap=HEAT,aspect="auto",vmin=45,vmax=90)
    for (i,j), v in np.ndenumerate(nn.values):
        a.text(j,i,f"{v:.1f}",ha="center",va="center",color="white" if v>68 else INK)
    a.set(yticks=range(len(nn)),yticklabels=nn.index,xticks=[0,1,2],xticklabels=list("ABC"))
    a.set_title("Neural validation F1 (%)",loc="left")
    abl = pd.read_csv("results/ablation.csv")
    delta = (abl.f1 - abl.f1.iloc[0]).iloc[1:]*100
    b.barh(range(4),delta,color=[SEA if x>0 else GOLD for x in delta],height=.5)
    b.axvline(0,color=INK,lw=1)
    b.set(yticks=range(4),yticklabels=["Trim edges","Drop lengths","Drop word rates","Trim + drop lengths"],
          xlim=(-3.8,2.9))
    b.invert_yaxis()
    for i,x in enumerate(delta):
        b.text(x+(.1 if x>0 else -.1),i,f"{x:+.2f}",ha="left" if x>0 else "right",va="center")
    b.set_title("Style ablation / F1 change (points)",loc="left")
    fig.tight_layout()
    save(fig,"tuning")
    matrix_grid([regular.model.iloc[0], regular.model.iloc[-1]],"extremes")
    for i, group in enumerate(np.array_split(scores.model.to_numpy(), 3)):
        matrix_grid(list(group),f"matrices{i+1}")


if __name__ == "__main__":
    eda()
    if Path("results/scores.csv").exists():
        performance()
