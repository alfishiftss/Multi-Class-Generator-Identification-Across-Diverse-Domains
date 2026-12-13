# Forensic Authorship Attribution in the LLM Era

Press **Ctrl+Shift+V** in VS Code to view this page with charts. All results are stored locally.

[Notebook](GroupNo_ID1_ID2_ID3_ID4.ipynb) | [Python entry point](run.py) | [Neural models](forensic/neural.py) | [BERT training](forensic/finetune.py) | [Evaluation](forensic/evaluate.py) | [Setup guide](README.md)

For the typeset report, open the PDF in **output/pdf** in a browser or PDF reader. The ZIP files in **output** are copies for sharing. All source files are already available here.

## Test results

The independent models score one document at a time. BatchPrior uses the entire batch and assumes all six classes are equally common.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| BatchPrior | 74.07% | 74.30% | 74.07% | 73.97% |
| RandomForest | 72.55% | 75.57% | 72.55% | 70.32% |
| Surprisal | 73.42% | 77.96% | 73.42% | 68.48% |
| LightGBM | 72.32% | 76.96% | 72.32% | 67.22% |
| BERT | 71.09% | 73.78% | 71.09% | 65.74% |
| BiGRU | 69.85% | 69.67% | 69.85% | 64.65% |
| BiLSTM | 70.09% | 70.21% | 70.09% | 64.42% |
| BiSimpleRNN | 68.33% | 62.15% | 68.33% | 62.32% |
| GRU | 67.72% | 69.54% | 67.72% | 61.53% |
| Ensemble | 66.81% | 65.25% | 66.81% | 60.63% |
| SimpleRNN | 67.13% | 61.49% | 67.13% | 60.55% |
| LSTM | 66.53% | 63.31% | 66.53% | 60.14% |
| TunedBERT | 62.98% | 67.09% | 62.98% | 57.37% |
| Logistic | 64.34% | 63.50% | 64.34% | 57.15% |
| NaiveBayes | 61.05% | 62.55% | 61.05% | 55.55% |

![Model comparison](figures/comparison.png)

### Findings on the 18,000 essays

- **Random Forest** has the best single-document macro F1 (70.32%) and Naive Bayes the lowest (55.55%). Surprisal has the highest single-document accuracy (73.42%) and macro precision (77.96%). It identifies only 44 of 3,000 Cohere essays. This explains why its macro F1 trails the forest.
- **Validation rank does not survive the domain change.** Naive Bayes labels 2,998 Cohere essays as Davinci. Both classes often start with whitespace in reviews. Their essay medians coincide at 386 words, and Davinci's leading whitespace rate falls from 99% to zero. These shifts make a training shortcut plausible. They cannot establish a causal explanation.
- **The ensemble gain depends on the comparator.** The independent ensemble improves over its best member on test F1 but trails the forest. The equal-prior variant reaches 74.07% accuracy, 74.30% macro precision and 73.97% macro F1. Relative to the official baseline it gains 1.38 F1 points and loses 0.54 accuracy points. Its batch assumption limits comparability.
- **The published winner remains ahead.** AISPACE reported 90.85% accuracy and 90.84% macro F1. See [Wang et al., Table 11](https://aclanthology.org/2024.semeval-1.279.pdf). No test result was used to revise the selected configurations.

## Data and tuning

![Training counts, lengths and formatting](figures/corpus.png)

![Frequent words](figures/clouds.png)

![Development results](figures/tuning.png)

[All tuning runs](results/tuning.csv) | [Per-class metrics](results/classification.csv) | [Test scores](results/scores.csv)

## Confusion matrices

Rows are true labels. Columns are predictions. The order is Human, ChatGPT, Cohere, Davinci, BLOOMz and Dolly.

![Confusion matrices 1](figures/matrices1.png)

![Confusion matrices 2](figures/matrices2.png)

![Confusion matrices 3](figures/matrices3.png)
