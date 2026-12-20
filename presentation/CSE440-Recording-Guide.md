# CSE440 • Forensic Authorship Attribution in the LLM Era

## Four speakers, one ten-minute video
Forensic Authorship Attribution in the LLM Era • Multi-Class Generator Identification Across Diverse Domains

- **00:00 - 02:30 | Sadman Rahman**  Problem, EDA, preprocessing, Word2Vec inputs and SimpleRNN
- **02:30 - 05:00 | Md Saif Altaf**  TF-IDF, Naive Bayes, logistic regression, Random Forest and ablation
- **05:00 - 07:30 | Md. Monzur Alam**  GRU, LSTM, bidirectional models, frozen BERT and partial fine-tuning
- **07:30 - 10:00 | Muhammad Shadman Sakeeb**  Validation, ensembles, test results, confusion matrices and limitations

**Start with the screen, then rehearse the words**
Open CSE440-Code-Walkthrough.html in a browser. Choose your name and use the arrow keys to step through actual code or saved figures. Press N to show or hide rehearsal notes. For the recording, show the code in your editor or the matching code view. Keep the script on another screen.

### What the faculty asks for
Guide section 5.3 requires English, 8 to 12 minutes in total, 2 to 3 minutes per person and a spoken name from each speaker. Share the code on screen. Camera is optional and slides are unnecessary. Keep normal audio speed. Merge the four recordings into a single MP4.

### How to use each pair of pages
The first page gives a timed script. The next page explains the implementation and one likely follow-up question. Each cue is about 30 seconds. Rehearse aloud, including the time it takes to point and switch tabs. Rephrase the script in your own words.

### Find a line in VS Code
Open the full project folder. Use Ctrl+P, enter a filename such as data.py, then Ctrl+G and the line number. Python files in the speaking notes live under forensic/. Use the existing notebook outputs and PNG figures. Training during the recording is unnecessary.

**One interpretation to remember**
The strongest model depends on the question. Random Forest has the highest single-document macro F1. Surprisal has the highest single-document accuracy. BatchPrior relies on a balanced collection of documents.


## Sadman Rahman
Speaker 1    /    From raw text to SimpleRNN    /    English script

### 00:00 - 00:30 | The question and six labels
**Show**  data.py 10-20   /   Point to LABELS and the text-only read.

Hello, I'm Sadman Rahman. Imagine reviewing a collection of essays and wondering whether many came from the same generator. Our project asks which of six sources produced an English document. We have human writing, ChatGPT, Cohere, Davinci, BLOOMz and Dolly. The model sees the text alone. The source name and identifier would give it unfair clues.

### 00:30 - 01:00 | Where the writing changes
**Show**  figures/corpus.png   /   Trace the Human and Dolly median markers.

We used SemEval 2024 Task 8, Subtask B. We trained on 71,027 texts from four domains, selected models on 3,000 paper reviews and tested on 18,000 essays. Look at the middle chart. The median human document gets shorter on reviews, while Dolly gets longer. That change makes a simple length rule unreliable.

### 01:00 - 01:30 | Cleaning without losing clues
**Show**  data.py 17-33   /   Highlight the blank check, NFC and tokens().

Our checks found no missing text or labels. We standardized line endings and normalized Unicode so equivalent characters have a consistent representation. The strip call here checks for empty text. We still return the original spacing. That matters because a leading newline can reveal how a document was collected. For the recurrent models we lowercase words and keep punctuation.

### 01:30 - 02:00 | How a document becomes numbers
**Show**  data.py 36-53   /   Point to zero padding, unknown ID 1 and train-only counts.

We build our vocabulary from training text only. Zero marks padding and one represents an unfamiliar token. Short examples are padded. For longer documents, we keep the first and last eighty tokens to capture openings and endings. We lose the middle. Each token ID then looks up a 64-dimensional Word2Vec vector learned on our training data.

### 02:00 - 02:30 | What SimpleRNN remembers
**Show**  neural.py 41-61   /   Follow embedding, encoder, mean, peak and classifier.

SimpleRNN reads those vectors in order. At each step, it combines the current vector with its previous hidden state. We take the average and the strongest response in each dimension, ignoring padded positions during pooling. Six output scores represent the possible sources. Adding writing style raised validation macro F1 from about 61 to 72 percent. Saif will explain those features.

**Rehearsal   /   283 written words   /   target 2 min 30 sec**
Open the notebook at the title, then keep data.py and neural.py ready. Allow extra time for spoken numbers and handoffs.


## From raw text to SimpleRNN
Sadman Rahman    /    Speaker 1    /    Use these explanations for rehearsal and questions.

### Check the data first
`download.py 15-39   /   audit.py 13-53`

fetch() checks SHA-256 digests before using downloaded files. audit() counts missing cells, blanks, label conflicts and copies. A fingerprint here means a digest of lowercased, whitespace-collapsed text. No normalized key crosses splits. The 18,000 missing test cells are all source metadata. The labels and texts are complete.

### Keep text and answers separate
`data.py 10-33   /   results/domains.csv`

IDs 0 to 5 mean Human, ChatGPT, Cohere, Davinci, BLOOMz and Dolly. texts() reads only text. labels() reads the answer separately for training and scoring. The four training domains are arXiv, Reddit, wikiHow and Wikipedia. PeerRead reviews guide selection. OUTFOX essays measure transfer. Preserve the split even though a random shuffle might look easier.

### Follow one short example
`data.py 36-54   /   results/preparation.txt`

For the invented input ‘Hello, WORLD!’ the tokens are hello, comma, world and exclamation mark. If their example IDs are 6, 9, 15 and 4, the row starts [6, 9, 15, 4, 0, ...]. These IDs are illustrative. The real 29,998 entries start at 2. Positions 0 and 1 are reserved for padding and unknown tokens. About 2.12% of training positions are unknown, excluding padding.

### Explain how vectors are learned
`word2vec.py 12-43   /   models/word2vec.npy`

CBOW predicts a center token from the average of up to two neighbors on each side. Five sampled negatives teach the model to score the actual token higher. It trains on training windows for two epochs. Mean loss falls from 1.658 to 1.388. This is an embedding objective, separate from six-class accuracy.

### Trace configuration C for one example
`neural.py 12-18, 41-61   /   results/SimpleRNN.json`

160 IDs become 160 vectors of length 64. A forward RNN with 64 hidden units gives 160 states. Masked mean and maximum make 128 values. Adding 156 style values gives 284 inputs to a 128-unit layer and then six logits. Softmax converts scores to probabilities at prediction time. C peaked at epoch 4, with 72.17% development F1 and 60.55% test F1.

**Why are there two versions of the text?**
The trimmed copy measures content. The original measures spacing. The check for a blank value never overwrites the returned text.


## Md Saif Altaf
Speaker 2    /    Words, style and classical models    /    English script

### 02:30 - 03:00 | Lexical evidence
**Show**  linear.py 28-39   /   Show fit on train and transform on dev.

Hello, I'm Md Saif Altaf. I’ll show how we represented the same documents without a recurrent network. Our TF-IDF vocabulary contains up to sixteen thousand terms. A term gets more weight if it appears often in this document but is rare across the collection. We fit the vocabulary on training documents and reuse it for validation.

### 03:00 - 03:30 | Writing style
**Show**  style.py 25-44   /   Compare raw and body before pointing at edge_leading.

Word counts alone miss some important details. Our second representation has 156 style features, including punctuation, repetition and sentence length variation. Here, body is a trimmed copy, while raw still has the boundary spaces. That lets us calculate the document’s internal statistics and separately measure how it begins and ends.

### 03:30 - 04:00 | Why one feature can help or hurt
**Show**  linear.py 40-52   /   Show the two estimators and register().

Multinomial Naive Bayes adds evidence from individual features for each class. Logistic regression learns their weights jointly. To make the comparison fair, we held smoothing fixed for Bayes and regularization fixed for logistic regression. Adding style raised validation F1 from 51.50 to 77.62 for Bayes, but lowered it by about two points for logistic regression.

### 04:00 - 04:30 | Why use trees?
**Show**  trees.py 9-27   /   Show the three forest settings and the separate booster.

Random Forest lets several conditions work together. A line break may mean something different in a short document than in a long one. Each tree learns a set of decisions, and we average their class probabilities. The selected forest used two hundred trees. We also tried boosted trees, where later trees try to correct earlier errors.

### 04:30 - 05:00 | A controlled feature test
**Show**  figures/tuning.png   /   Read the right panel in percentage points.

We retrained the same boosted tree configuration after removing groups of features. Removing explicit lengths improved validation macro F1 by 1.60 points. That fits the length changes Sadman showed. Removing outer whitespace cost 2.68 points, suggesting that formatting can help on reviews. Monzur will now explain how the neural models handle context.

**Rehearsal   /   269 written words   /   target 2 min 30 sec**
Open linear.py, style.py, trees.py and the tuning figure in separate tabs. Allow extra time for spoken numbers and handoffs.


## Words, style and classical models
Md Saif Altaf    /    Speaker 2    /    Use these explanations for rehearsal and questions.

### Separate words from layout
`style.py 25-73   /   results/summary.csv`

measure() reads one document. It uses raw for seven edge signals and a trimmed copy for other statistics. The 156 columns include explicit lengths, function-word rates, repeated phrases, punctuation and compression. Leading whitespace occurs in 47% of human training texts and 3% of human reviews. Such variation makes the collection method a possible shortcut.

### Turn text into a sparse row
`linear.py 13-37   /   models/tfidf.joblib`

Sublinear term frequency uses 1 + log(count) for positive counts. IDF discounts terms common across training documents. The lexical vector has up to 16,000 columns. Scaling uses training statistics. Because multinomial Bayes requires nonnegative inputs, split a standardized value such as -2 into positive and negative magnitudes [0, 2]. The optional style block adds 312 columns.

### Use the correct matched runs
`linear.py 40-52   /   refine.py 11-26`

A, B and C change several settings. D supplies a control. Compare Bayes C with D at alpha 0.01, then logistic B with D at C = 3. Alpha smooths rare counts. Larger logistic C weakens regularization. The best logistic setting was D without style. The best Bayes setting was C with style. Read the correct column for each model.

### Explain the forest and the two extensions
`trees.py 9-28   /   surprisal.py 26-46, 65-77`

The forest uses randomized trees on style. Its selected C setting uses 200 trees, no fixed depth cap and one example per minimum leaf. Boosting adds trees sequentially. Surprisal adds 21 GPT-2 features, including loss and token rank, for 177 inputs. GPT-2 supplies measurements. LightGBM makes the six-way prediction.

### Distinguish retraining from changing the input
`ablate.py 9-25   /   stress.py 10-25`

Ablation fits a new model with the same LightGBM B settings after removing columns. The baseline is 70.23% review F1. Removing length gives 71.83%, while trimming gives 67.55%. The stress test keeps already fitted models fixed and zeros seven boundary fields at inference. Never mix those two experiments.

**What does a 1.60-point gain prove?**
Removing the explicit length columns helped this model on reviews. Related cues can remain in other columns, and the result may change on another genre.


## Md. Monzur Alam
Speaker 3    /    Memory, attention and BERT    /    English script

### 05:00 - 05:30 | Three kinds of memory
**Show**  neural.py 12-25   /   Point to CELLS and row A of RNN_GRID.

Hello, I'm Md. Monzur Alam. A basic recurrent network can lose early information as it reads a long passage. A GRU uses reset and update gates to control what it keeps. An LSTM has a separate memory cell with input, forget and output gates. These mechanisms can help preserve an opening cue across many later words.

### 05:30 - 06:00 | Reading in both directions
**Show**  neural.py 41-58   /   Point to startswith, removeprefix and bidirectional.

This short block gives us six recurrent models. We choose SimpleRNN, GRU or LSTM. When the name starts with Bi, we also read the sequence backwards. This allows later words to help interpret earlier ones. The bidirectional outputs are combined before pooling. That is useful here because we have the whole document when we classify it.

### 06:00 - 06:30 | Training the recurrent models
**Show**  neural.py 95-110   /   Trace cross-entropy through the validation checkpoint.

We trained each recurrent configuration for five epochs using AdamW and cross-entropy. We clipped the gradient norm to limit unstable updates. The last two lines save a checkpoint when validation improves. With token inputs alone, the LSTM reached about 71 percent validation macro F1, compared with 61 percent for SimpleRNN. Gating is one plausible explanation.

### 06:30 - 07:00 | Frozen BERT Base
**Show**  bert.py 25-33   /   Point to the 94 pieces, mask and hidden states.

BERT uses attention so that each piece of a word can use information from other positions. Our cased BERT Base has twelve transformer blocks. We fit up to ninety-four text pieces and two special tokens in each input. Here we ignore padding and average the contextual vectors. We first kept the encoder fixed and trained a classifier on top.

### 07:00 - 07:30 | What fine-tuning changed
**Show**  finetune.py 35-50   /   Show the separated last block and the frozen prefix.

For our second experiment, we froze eleven blocks and trained the twelfth block with the classifier. That saved GPU memory. Development F1 rose from 76.03 to 77.03, but essay F1 fell from 65.74 to 57.37. The heads and training schedules also differed. Shadman will explain why validation gains did not always transfer.

**Rehearsal   /   278 written words   /   target 2 min 30 sec**
Use the shared encoder in neural.py, then switch to bert.py and finetune.py. Allow extra time for spoken numbers and handoffs.


## Memory, attention and BERT
Md. Monzur Alam    /    Speaker 3    /    Use these explanations for rehearsal and questions.

### Explain the shared recurrent implementation
`neural.py 12-25, 41-61`

CELLS maps SimpleRNN, LSTM and GRU to PyTorch classes. The Bi prefix activates a second direction, so the six required architectures share one implementation. In a width-64 bidirectional model each token contributes 128 values. Mean and maximum pooling give 256. With style the classifier receives 412. Masking removes padded positions from pooling, although the backward state can encounter padding.

### Explain A, B and C
`neural.py 88-110   /   results/tuning.csv`

A uses width 32, dropout 0.20, learning rate 0.004 and no style. B adds style. C uses width 64, dropout 0.35, rate 0.003 and style. A versus B isolates the extra inputs. B versus C changes three settings, so avoid saying width alone caused the change. BiLSTM C leads the recurrent models on reviews. BiGRU C leads them on essays.

### Describe the frozen encoder
`bert.py 13-33   /   neural.py 35-39, 64-77`

The tokenizer preserves case. Long inputs use 47 WordPieces from each end plus two special tokens. Short inputs are padded to 96. Attention masks exclude padding. Each selected block supplies a 768-value mean. Cache all three means, then use layer 12 alone for A and B or layers 4, 8 and 12 together for C. B adds style and wins at epoch 3.

### What actually receives gradients?
`finetune.py 35-59, 87-119`

prefix_and_layer() separates the final transformer block and freezes the first eleven. Three branches share those hidden states. Each has its own trainable last block, normalization and classifier. The selected B uses style, dropout 0.15 and a block rate of 0.00003. The head rate is 0.001. Batch size is 48 for one epoch.

### Compare two different experiments
`results/BERT.json   /   results/TunedBERT.json`

Frozen BERT B went from 76.03% development F1 to 65.74% test F1. TunedBERT B went from 77.03% to 57.37%. Extra adaptation may favor review patterns. Since the classifier, schedule and normalization also differ, the experiment cannot isolate the effect of unfreezing. The 96-position limit also discards middle passages.

**Why can a gated model do better?**
It can learn which earlier information to carry forward. A gain on one split is evidence for that experiment, not a guarantee across domains.


## Muhammad Shadman Sakeeb
Speaker 4    /    Selection, errors and conclusions    /    English script

### 07:30 - 08:00 | How we selected each run
**Show**  registry.py 28-40   /   Point to dev, then F1 and the accuracy tie-break.

Hello, I'm Muhammad Shadman Sakeeb. We compared 49 configurations, with at least three for every required model. We chose the best validation macro F1, using accuracy to break ties. F1 combines precision and recall. Macro averaging gives each source equal weight. After selecting the configurations, we evaluated them on eighteen thousand previously unseen essays.

### 08:00 - 08:30 | Combining predictions
**Show**  ensemble.py 16-29   /   Distinguish averaging from the equal-prior adjustment.

We averaged probabilities from Naive Bayes, partially tuned BERT and logistic regression. On essays, this improved macro F1 over each of those three members, but the forest did better. We also tested a separate method that assumes equally common sources across a batch. It adjusts probability totals across documents, so one prediction now depends on other essays.

### 08:30 - 09:00 | Which score matters?
**Show**  results/scores.csv   /   Compare BatchPrior, RandomForest, Surprisal and NaiveBayes.

With that assumption, the batch method reached 74.07 percent accuracy and 73.97 percent macro F1. For individual documents, Random Forest led macro F1 at 70.32. Naive Bayes came last at 55.55. Adding GPT-2 predictability features to boosted trees gave the highest individual accuracy, 73.42 percent, but that score hides a serious error.

### 09:00 - 09:30 | The error behind the average
**Show**  figures/matrices1.png   /   Read Surprisal, row Co, columns Co and Da.

In the Surprisal matrix, each row is a true source. Look at the Cohere row. Only forty-four out of three thousand essays were correctly identified, while 2,903 went to Davinci. A model can perform well on several classes and almost miss another. This is why we report per-class recall and show the confusion matrices.

### 09:30 - 10:00 | How far the evidence goes
**Show**  stress.py 10-22   /   Show edge_ set to zero and the second prediction.

Our final check simulated trimming spaces at both ends of each essay. The forest changed 3,125 predictions even though the words stayed the same. So formatting and genre matter. We would test on new domains and train with varied formatting next. These scores can guide an audit, but they cannot prove misconduct by a writer. Thank you.

**Rehearsal   /   274 written words   /   target 2 min 30 sec**
Open registry.py, ensemble.py, the test scores and the error heatmaps. Allow extra time for spoken numbers and handoffs.


## Selection, errors and conclusions
Muhammad Shadman Sakeeb    /    Speaker 4    /    Use these explanations for rehearsal and questions.

### Separate trials from epochs
`registry.py 13-40   /   results/history.csv`

register() scores validation probabilities using macro F1. Accuracy breaks ties. The JSON files log each candidate and epoch. There are 133 records, 49 distinct configurations and 15 selected systems. Ten required model families account for 32 configurations. Three additional base models and two pooling methods account for the remaining 17.

### Read the ensemble correctly
`ensemble.py 16-46, 48-61   /   results/selection.json`

A averages Bayes, TunedBERT and logistic probabilities. B and C use a diverse pool. D uses five top base models. The geometric mean penalizes very small probabilities. BatchPrior alternates column and row scaling 100 times. It assumes equal expected class mass and uses other unlabeled documents. It does not force exactly 3,000 hard predictions per class.

### Know the denominators
`evaluate.py 17-53, 56-89   /   results/scores.csv`

infer() loads selected checkpoints and produces 18,000 by 6 probabilities for each system. score() compares the largest score per row with the true label. Precision is correct predictions divided by predictions of that class. Recall divides by true examples. F1 is their harmonic mean. Macro F1 averages six class F1s. Equal support makes macro recall equal accuracy.

### Read one matrix by hand
`verify.py 14-47   /   results/classification.csv`

Surprisal’s Cohere row has 44 correct cases out of 3,000, so recall is 1.47%. Only 60 essays were predicted as Cohere, so precision is 44 / 60 = 73.33%. F1 is 2.88%. In the forest, 1,357 human essays were correct and 1,168 were assigned to Dolly. Good aggregate scores cannot settle an authorship dispute.

### Close with evidence and one next step
`stress.py 10-25   /   results/stress.csv`

For the forest, trimming changes 17.36% of essay decisions and lowers macro F1 from 70.32% to 61.37%. Try random trimming during training and evaluate on a fresh genre. BatchPrior exceeds the published baseline’s macro F1 by 1.38 points, while accuracy trails by 0.54. It does not beat the winning score. The comparison is in report sections 2 and 8.

**Can you use BatchPrior on a single essay?**
No. With one row the column normalization would erase its relative scores. Use the independent models for single-document inference.


## How to navigate the project
Use this page to trace a prediction or locate the saved evidence. These notes cover the supporting files outside the four scripts.

### 1    Start and verify
`run.py 10-48   /   requirements.txt   /   checksums.txt`

The default command runs verification using saved probabilities and targets. A new training run requires --new plus a fresh directory. Adding --test runs the held-out evaluation after selection. The dependencies pin versions and checksums let the downloader reject changed inputs.

### 2    Explain the notebook
`notebook.py 15-197   /   notebook sections 1 to 7`

The Python modules did the training. The notebook displays their recorded histories and recalculates evaluation checks. Keep RETRAIN = False for a walkthrough. Out[ ] numbers can change on a rerun. Use section titles. Sections 1 and 2 cover data, section 3 training, section 4 selection, and sections 5 and 6 the scores and errors.

### 3    Match each result to its source
`results/tuning.csv   /   selection.json   /   scores.csv`

All three live under results/. The tuning table is development-only and keeps the best epoch per configuration. The selection file records the winning settings for each family. The score table describes test performance. A value of 0.7032 means 70.32%. Display scores to two decimals.

### 4    Explain the charts and errors
`figures.py 30-128   /   results/confusion.json   /   classification.csv`

The raw matrices store counts. The heatmaps shade by fraction within each true class. Hu, Ch, Co, Da, Bl and Do map to the six labels in data.py. Read across a true row for recall. Read down a predicted column for precision. classification.csv under results/ gives per-class and average scores.

### 5    Show the local demo only if useful
`demo.html   /   demo.py 27-96   /   PREVIEW.md`

The front end sends text to a local Python server. predict() computes features and model scores using saved checkpoints. BatchPrior is unavailable for individual texts. For a quick tour use the saved figures. Open PREVIEW.md with Ctrl+Shift+V. Model binaries and Parquet files are intended for the program.

### 6    Find the written evidence
`paper/main.tex   /   paper/tables.py   /   output/pdf/`

The ACL source includes opening, methods, findings and appendices. The table builder reads archived CSV files. Report pages 2 to 4 cover EDA and models, pages 5 to 7 explain outcomes, page 9 lists tuning, pages 10 to 12 contain matrices and pages 13 to 14 give class reports.


## What is complete and what remains
Checked against the six-page CSE440 Fall 2026 student guide. The responsibilities above allocate speaking time. All four members should understand every method.

### Verified   /   Data and methods, sections 2 and 3
The approved topic uses 92,027 English documents and six classes. TF-IDF and Word2Vec satisfy the two-representation requirement. The three classical models, six recurrent variants and BERT Base are present. Each required family has at least three manually specified settings and a recorded validation comparison.

### Verified   /   Evaluation, notebook and paper
The verification script reproduced the saved metrics, reports and matrices for 15 systems. All 14 notebook code cells executed with output. Eight plots are embedded. The ACL report has seven body pages, references and appendices. The public copies contain all four names. Recheck the author spelling and the report against your own understanding.

### Additional work   /   Bonus is competitive
There are ensemble comparisons, feature ablations, a formatting stress test, a GitHub repository and a local demo. Participation by all four GitHub accounts is unverified. Public hosting is optional and was not completed. No winning record was surpassed. Only one group per section can receive the bonus.

### Still required   /   Video, viva and submission
Record four 2-to-3-minute English parts, each with a spoken name and visible code. Combine them at normal speed into one MP4 of 8 to 12 minutes. Watch the merged file for audio and legibility. Upload to your own Drive with viewing enabled. Test the link as a viewer and submit it with the PDF and notebook through the course form.

### Still required   /   Course checks
Submit the report to Turnitin. The guide states a 15% threshold for plagiarism and AI. No Turnitin result was checked. Review and disclose AI assistance honestly. Verify the group registration, enrollment key and deadline in the course channels. The viva is individual and covers the whole implementation and lab theory.

**Use the same filename stem for all three files**
GroupNo_ID1_ID2_ID3_ID4
Fill in the group number and student IDs for submission. Use .pdf, .ipynb and .mp4 separately. Only the PDF and notebook are supplied here.
