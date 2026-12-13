"""Build the submission from executed analysis cells and archived training records."""
import json
import os
from pathlib import Path
import sys

import nbformat as nb
from nbclient import NotebookClient

os.environ["JUPYTER_RUNTIME_DIR"] = str(Path("tmp").resolve())
os.environ["IPYTHONDIR"] = str(Path("tmp/ipython").resolve())
os.environ["MPLCONFIGDIR"] = str(Path("tmp").resolve())

book = nb.v4.new_notebook(metadata={"kernelspec":dict(name="python3",language="python",display_name="Python 3")})
def md(s):
    book.cells.append(nb.v4.new_markdown_cell(s.strip()))


def code(s):
    book.cells.append(nb.v4.new_code_cell(s.strip()))


md("""
# Forensic Authorship Attribution in the LLM Era
## Multi-Class Generator Identification Across Diverse Domains

**CSE440 · Natural Language Processing II**  
Group &nbsp; __________ &emsp; Members and IDs &nbsp; ______________________________________________

Can a classifier trained on four genres identify writers of unseen essays? We classify English documents as human, ChatGPT, Cohere, Davinci, BLOOMz or Dolly. A correct human versus machine decision is insufficient here. The generator label must also match.

The [data mirror](https://huggingface.co/datasets/d0rj/SemEval2024-task8/viewer/subtaskB) preserves the [SemEval-2024 Task 8B](https://aclanthology.org/2024.semeval-1.279/) partitions. Our main comparison makes a prediction independently for each essay. A separate experiment assumes equal class proportions across a batch.

### Reading and reproducing the experiment

Every table and plot is embedded. Training ran in the accompanying Python modules. The default path replays their recorded histories and independently scores saved predictions. Run from the project folder with the pinned packages. Open each source disclosure below to inspect implementations. To train again, change the switch in Section 3 and use a fresh destination. The original runs remain intact.
""")
code("""
import html, json, sys, subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import display, HTML, Image

base = Path("results")
def table(name):
    return pd.read_csv(base / f"{name}.csv")

def plot(name, width=960):
    display(Image(filename=f"figures/{name}.png", width=width))

def source(*names):
    for name in names:
        text = Path(f"forensic/{name}.py").read_text(encoding="utf8")
        display(HTML(f"<details><summary>Inspect {name}.py · {len(text.splitlines())} lines</summary><pre>{html.escape(text)}</pre></details>"))

print(sys.version.split()[0], "· Seed 440 · Six labels")
print("Recorded fit and epoch entries", len(table("history")))
""")
md("""
## 1 · Dataset integrity and domain shift

Only text reaches the models. IDs, source and model fields are excluded. Missing values in the test split belong to the source column. OUTFOX is identified by the organizers in Table 3. All text and target fields are present. Duplicate counts measure copies beyond the first. Normalization lowercases text and collapses whitespace for the audit only.
""")
code("""
display(table("audit"))
display(table("domains").fillna({"source":"OUTFOX (paper)"}))
display(table("summary").round(3))
plot("corpus")
source("download", "audit")
""")
md("""
The largest training class has about 6% more examples than the smallest. We retain the natural training mix. Human training texts have a median of 313 words but a mean of 607, so the long tail matters. Dolly rises from 256 to 353 median words on reviews. Explicit length rules may transfer poorly.

Word sizes below scale independently within each class. Stop words are removed only for this display. Overlapping terms such as *make* and *use* motivate a closer look at writing style.
""")
code('plot("clouds")')
md("""
## 2 · Representations

NFC and line ending normalization preserve punctuation, spacing and function words. The lexical and recurrent models lowercase text. The lexical vocabulary contains 16,000 TF-IDF columns. The train-only Word2Vec vocabulary has 30,000 entries including padding and unknown. Its 64-dimensional CBOW vectors use a two-token radius and five negatives per center. Long recurrent inputs keep 80 tokens from each end. The BERT window retains 47 WordPieces per end plus two special tokens.

The style branch extracts 156 document measurements. We preserve the original spacing in that branch and compare it to a trimmed variant. Padding is masked for mean and max pooling.
""")
code("""
source("data", "style", "word2vec", "bert")
print("Recorded training and representation logs")
print(Path("results/preparation.txt").read_text())
""")
md("""
## 3 · Training and validation

The optional run creates a separate experiment. Test scoring is disabled there unless explicitly requested. The cells below always analyze the archived run in this project. Choose new settings in the module grids before starting a new experiment. Each candidate sees training labels only. Validation macro F1 selects epochs and configurations, then accuracy breaks ties.
""")
code("""
RETRAIN = False
if RETRAIN:
    subprocess.run([sys.executable, "run.py", "--new", "rerun"], check=True)
else:
    print("Reading completed runs. No checkpoints will be overwritten.")
source("registry", "linear", "trees", "refine", "neural", "finetune", "surprisal")
""")
md("""
### Manual configuration ledger

Each row keeps the peak validation epoch of one configuration. Zero means a classical fit or probability combination. The lexical settings record both members of a paired experiment. Alpha applies to Naive Bayes and C applies to Logistic Regression. The full history below records metrics at every neural epoch.
""")
code("""
tuning = table("tuning")
history = table("history")
with pd.option_context("display.max_rows", 200, "display.max_colwidth", 180):
    display(tuning.round(4))
    display(history.drop(columns="settings").round(4))
plot("tuning")
""")
md("""
### Matched comparisons

At smoothing 0.01, adding style raises Bayes F1 by about 26 points. At C = 3, adding style costs logistic regression about 2.4 points. The same preprocessing choice can favor a model that adds class-conditional evidence and hinder one that learns correlated feature weights jointly.

The token-only LSTM outperforms the token-only SimpleRNN. A gated memory can retain signals across many positions. With full-document features, the smaller performance gap suggests that the sequence no longer has to carry all that information. The frozen BERT head also benefits from a direct view of whitespace.

### Style ablation

Each row below retrains the same boosted tree configuration. Removing length helps on reviews. Dropping boundary whitespace hurts. This agrees with the unstable length medians and near-universal leading whitespace for Cohere in the training and review domains. Other variables can indirectly encode size.
""")
code("""
a = table("ablation")
a["F1 change (points)"] = 100*(a.f1-a.f1.iloc[0])
display(a.round(4))
source("ablate")
print("Inference stress test with fixed checkpoints")
display(table("stress").round(4))
source("stress")
""")
md("""
## 4 · Freeze the comparison

We compare arithmetic and geometric averages, including a diverse pool. BatchPrior additionally rescales prediction columns to equal mass, alternating with row normalization 100 times. It uses the entire unlabeled batch. It is inappropriate for one-at-a-time scoring or collections of unknown composition.
""")
code("""
source("ensemble", "evaluate", "verify")
locked = json.loads((base/"selection.json").read_text())
display(pd.DataFrame(locked).T[["config", "epoch", "accuracy", "f1"]])
for name in ["Ensemble", "BatchPrior"]:
    print(name, locked[name]["settings"])
""")
md("""
## 5 · Held-out evaluation

Accuracy and macro precision, recall and F1 are proportions. Weighted F1 uses true class support. Equal test supports make macro recall equal accuracy. The interval columns give 95% percentile bounds for accuracy, and paired accuracy differences relative to the validation-leading base model. Each of 1,000 draws resamples essays with replacement.
""")
code("""
from forensic.verify import verify
verify()
scores = table("scores")
regular = scores[scores.model != "BatchPrior"]
display(regular.round(4))
display(scores[scores.model == "BatchPrior"].round(4))
plot("comparison", 800)
print("Highest and lowest single-document macro F1")
print(regular.iloc[[0,-1]][["model","accuracy","precision","f1"]].round(4).to_string(index=False))
""")
md(Path("results/discussion.md").read_text(encoding="utf8"))
md("""
## 6 · Confusion matrices and full classification reports

Rows are true classes and columns are predictions. Cells contain counts. Each row totals 3,000. **Hu** Human · **Ch** ChatGPT · **Co** Cohere · **Da** Davinci · **Bl** BLOOMz · **Do** Dolly. The same color scale applies to all matrices. The first pair isolates the highest and lowest single-document macro F1.
""")
code('plot("extremes", 800)')
for i in range(3):
    code(f"""
plot("matrices{i+1}", 820)
reports = table("classification")
for model in np.array_split(scores.model.to_numpy(), 3)[{i}]:
    row = scores.set_index("model").loc[model]
    print(f"{{model}}   |   Accuracy {{row.accuracy:.4f}}   |   Macro F1 {{row.f1:.4f}}")
    display(reports[reports.model == model].drop(columns="model").set_index("label").round(4))
""")
md("""
## 7 · Limits, reproducibility and sources

The classifier has no unknown category. It cannot establish the identity or conduct of a writer. Model versions, edits and whitespace normalization can alter decisions. The bootstrap intervals omit variation across training seeds. Checking overlaps cannot rule out shared prompts.

The report includes the full bibliography. Key methods include [Word2Vec](https://arxiv.org/abs/1301.3781), [BERT](https://aclanthology.org/N19-1423/), [GLTR](https://aclanthology.org/P19-3019/) and [SemEval Task 8](https://aclanthology.org/2024.semeval-1.279/). Code and prose were developed with AI assistance. Review the implementations and conclusions before submission.
""")
code("""
source("figures", "demo")
print("Audit complete. Training, prediction and reporting sources are included in this notebook.")
""")

NotebookClient(book, timeout=900, kernel_name="python3").execute()
nb.validate(book)
cells = [c for c in book.cells if c.cell_type=="code"]
assert all(c.outputs and c.execution_count for c in cells)
nb.write(book, "GroupNo_ID1_ID2_ID3_ID4.ipynb")
print(len(cells), "executed cells, all with output")
