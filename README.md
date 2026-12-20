# Forensic Authorship Attribution in the LLM Era
## Multi-Class Generator Identification Across Diverse Domains

CSE440 · Natural Language Processing II · Fall 2026

The question is whether a classifier trained on articles, posts, how-to instructions and abstracts can identify six sources of unseen essays. The official English [Subtask B mirror](https://huggingface.co/datasets/d0rj/SemEval2024-task8/viewer/subtaskB) supplies 71,027 training, 3,000 development and 18,000 test documents. The [organizers' paper](https://aclanthology.org/2024.semeval-1.279.pdf) describes the split in Table 3 and reports prior results in Table 11.

### Team walkthrough

[Recording guide](presentation/CSE440-Recording-Guide.md) | [Printable guide](presentation/CSE440-Recording-Guide.pdf) | [Offline walkthrough](presentation/CSE440-Code-Walkthrough.html) | [Team ZIP](presentation/CSE440-Team-Pack.zip)

Download the HTML file and open it in a browser. Choose your speaker, use the arrow keys to navigate and press **N** for notes. The Python files are in [forensic/](forensic/) and the dataset chart is [figures/corpus.png](figures/corpus.png).

### Start here

- [View the results and charts](PREVIEW.md) · [Open the executed notebook](GroupNo_ID1_ID2_ID3_ID4.ipynb) · [Read the report](output/pdf/GroupNo_ID1_ID2_ID3_ID4.pdf)
- Open **GroupNo_ID1_ID2_ID3_ID4.ipynb** to read the executed notebook. All 14 code cells have outputs. Expand the source panels for the implementation. For reruns, keep the notebook with the project files.
- Read **output/pdf/GroupNo_ID1_ID2_ID3_ID4.pdf** for the seven-page main paper, references, 49 configurations, 15 confusion matrices and 15 full reports. The public copies list the authors. Fill in the group number and student IDs in the filenames for course submission.
- Inspect **results/tuning.csv**, **results/selection.json** and **results/scores.csv** for the development trials, selected configurations and test comparison. **results/history.csv** contains all epoch scores. **results/classification.csv** and **results/confusion.json** contain class-level evidence.

### What transferred to essays?

| Selection or use | Model | Accuracy | Macro precision | Macro F1 |
|---|---|---:|---:|---:|
| Highest independent F1 | Random Forest | 72.55% | 75.57% | 70.32% |
| Highest independent accuracy | GPT-2 signals + LightGBM | 73.42% | 77.96% | 68.48% |
| Best independent pool on development | Ensemble A | 66.81% | 65.25% | 60.63% |
| Balanced batch only | BatchPrior A | 74.07% | 74.30% | 73.97% |

All configuration choices use development macro F1 and then accuracy. The test ranking is descriptive. BatchPrior uses the entire unlabeled batch and assumes equal class proportions. It is excluded from the interactive demo. The official winner reported 90.85% accuracy and 90.84% F1. The batch experiment exceeds the official baseline's F1 by 1.38 points and trails its accuracy by 0.54 points. No record is claimed.

The forest changed 3,125 decisions when outer whitespace was removed. Open **results/stress.csv** for this diagnostic and **results/ablation.csv** for controlled retraining. Never treat these scores as proof that a person used a language model. The demo must choose among six labels even when the real author is unknown.

### Run locally on this computer

The original training workspace has an isolated environment, verified data, local pretrained assets and trained checkpoints. For a GitHub clone, follow **From a clean checkout** below. Run from the project root in PowerShell.

~~~powershell
.\.venv\Scripts\python.exe run.py
.\.venv\Scripts\python.exe -m forensic.demo
~~~

Open [the local demo](http://127.0.0.1:8440) after starting the second command. Stop it with Ctrl+C. It listens only on this machine. Text stays in memory. The default model is the highest validation F1 single-document system. Select RandomForest for the best observed single-document test F1. The first transformer request takes longer.

### From a clean checkout

Tested on Python 3.14.0 with an RTX 3050 Laptop GPU, 4 GB VRAM, and 16 GB system memory. Use the CUDA line below on a compatible NVIDIA system. For CPU only, omit that line. Training on CPU may be slow.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.1+cu130 --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
~~~

Verification uses the archived targets and per-document probabilities when the source data is absent. It checks every class metric, confusion matrix, validation winner and both combinations. The small source archive omits weights and raw text. The checkpoint archive includes fitted models. To use a transformer or GPT-2 from that archive, run the following command once to obtain missing public files and verify all nine SHA-256 checksums.

~~~powershell
.\.venv\Scripts\python.exe -m forensic.download
~~~

The downloader uses a pinned dataset revision and validates the BERT and GPT-2 files against the original run. Only load model files from a trusted source. The demo loads local joblib checkpoints.

### New experiments

Edit a grid in the source modules, then start a **fresh** run. The launcher refuses existing destination folders. A new experiment copies the code and locally available inputs, trains every model and records validation results. Keep the test flag off during tuning.

~~~powershell
.\.venv\Scripts\python.exe run.py --new tmp/trial_02
~~~

For a complete reproduction including the locked test evaluation in a different folder, use the following command. Repeated observations of the same test split are exploratory. Confirm future improvements on an independent dataset. GPU results may vary slightly despite seed 440.

~~~powershell
.\.venv\Scripts\python.exe run.py --new tmp/reproduction --test
~~~

| Purpose | Modules under forensic/ |
|---|---|
| Download, split audit and tokenization | download.py, audit.py, data.py |
| Stylometry, Word2Vec and frozen BERT | style.py, word2vec.py, bert.py |
| Logistic Regression and multinomial Naive Bayes | linear.py, refine.py |
| Random Forest, boosted trees and reference GPT-2 | trees.py, surprisal.py |
| Six recurrent architectures and BERT classifiers | neural.py, finetune.py |
| Controlled removals and trimming intervention | ablate.py, stress.py |
| Validation selection and ensembles | registry.py, ensemble.py |
| Test scoring, bootstrap and checks | evaluate.py, verify.py |
| Figures and local inference | figures.py, demo.py |

The recorded run used the same configurations with independent stages overlapping in time. The launcher runs them serially to reduce peak memory. Models use text alone. All supervised fitting is confined to training, and the ensemble combines validation-ranked members. The formatting stress test is post-selection analysis.

### Rebuild the report and notebook

The [official ACL style](https://github.com/acl-org/acl-style-files) is included in paper/. Run **python paper/tables.py** and **tectonic paper/main.tex** using the environment above and an installed Tectonic compiler. The original workspace also has **tmp/tools/tectonic.exe**. The compiler writes **paper/main.pdf**. Run **python notebook.py** to execute the notebook using the saved evidence. The analysis prose and recorded preparation logs refer to this specific run. Update them when interpreting new results.

### Submission and scope

The report and notebook disclose AI assistance. Read and independently verify the analysis before submission. Similarity and AI-detection scores have not been measured. The demo runs locally. The repository excludes local weights, environments, cache and raw data.
