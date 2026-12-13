"""Translate the immutable result tables into compact ACL appendices."""
import json
from pathlib import Path
import pandas as pd

folder = Path("paper")
results = Path("results")
lock = json.loads((results/"selection.json").read_text())
scores = pd.read_csv(results/"scores.csv")
tuning = pd.read_csv(results/"tuning.csv")
reports = pd.read_csv(results/"classification.csv")


def number(x):
    return f"{x*100:.2f}"


def row(items):
    return " & ".join(items) + r" \\"


def table(name, spec, columns, lines):
    out = [r"\begin{tabular}{" + spec + r"}\toprule", row(columns), r"\midrule",
           *lines, r"\bottomrule\end{tabular}"]
    (folder/f"{name}.tex").write_text("\n".join(out))


data = []
for s in scores.itertuples():
    if s.model == "BatchPrior":
        continue
    values = [s.model, s.config, *map(number,[s.dev_f1,s.accuracy,s.precision,s.recall,s.f1]),
              f"{number(s.low)}--{number(s.high)}"]
    if not data:
        values = [r"\textbf{"+v+"}" for v in values]
    data.append(row(values))
batch = scores.query("model=='BatchPrior'").iloc[0]
data.extend([r"\midrule", row(["BatchPrior",batch.config,
            *map(number,[batch.dev_f1,batch.accuracy,batch.precision,batch.recall,batch.f1]),
            f"{number(batch.low)}--{number(batch.high)}"])])
table("test_table", "llrrrrrr", ["Model","Run","Dev F1","Acc.","Prec.","Recall","F1","95\\% Acc. CI"],data)

lines = []
for name, model in tuning.groupby("model"):
    vals = [name]
    for t in model.itertuples():
        ep = str(t.epoch) if t.epoch else "--"
        val = f"{number(t.accuracy)} / {number(t.f1)} / {ep}"
        vals.append(r"\textbf{"+val+"}" if t.config==lock[name]["config"] else val)
    lines.append(row(vals + ["--"]*(5-len(vals))))
table("trial_table","lcccc",["Model","A","B","C","D"],lines)

for i, group in enumerate([list(scores.model[:8]),list(scores.model[8:])]):
    lines = []
    for m in group:
        r=reports[reports.model==m].set_index("label")
        lines.append(r"\multicolumn{5}{l}{\textbf{"+m+r"}} \\")
        for label,item in r.iterrows():
            lines.append(row([label,*map(number,item[["precision","recall","f1-score"]]),str(int(item.support))]))
        lines.append(r"\midrule")
    for j, sub in enumerate([lines[:40],lines[40:]]):
        table(f"classes{i}{j}","lrrrr",["Label","P","R","F1","N"],sub[:-1])
