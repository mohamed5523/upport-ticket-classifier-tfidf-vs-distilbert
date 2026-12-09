# Support-Ticket Classifier: TF-IDF Baseline vs Fine-Tuned DistilBERT

Routing customer tickets for an online electronics store into three queues (billing, delivery, technical). The project builds a cheap TF-IDF baseline and fine-tunes `distilbert-base-uncased` on the same tickets. It then compares both on the same validation rows with per-class metrics, reads the transformer's mistakes, and recommends one model with evidence on performance, cost, speed and licence.

This is Assignment 14 of AMIT Course 4 (Deep Learning, NLP, Deployment & Career Readiness), Topic 14: NLP & Transformers. The full write-up is in [results.md](results.md).

## Results

All three models train on the same 120 tickets and are scored on the same 36 validation tickets (seed 42):

| Model | Validation accuracy | Validation macro F1 | Weakest class (F1) |
|---|---|---|---|
| Dummy (most frequent) | 0.3333 | 0.1667 | delivery / technical (0.0000) |
| TF-IDF + LogisticRegression | 0.9167 | 0.9177 | billing (0.8800) |
| Fine-tuned DistilBERT | 0.5833 | 0.5295 | delivery (0.2857) |

- **Recommendation: TF-IDF + LogisticRegression.** It was chosen on validation by a rule fixed beforehand: the transformer had to win by at least 0.05 macro F1. On the test split, used once, it scored accuracy 0.9444 and macro F1 0.9441.
- **The transformer did not beat the baseline.** With 120 tickets and the required 2 epochs at learning rate 2e-5, it gets only 30 optimisation steps. Its 15 validation errors all have confidence between 0.3351 and 0.3696, close to a one-in-three guess.
- **Cost on CPU:** training takes 10.3 s for DistilBERT against 0.015 s for TF-IDF. Prediction takes 25.74 ms per ticket against 0.47 ms. `distilbert-base-uncased` is licensed apache-2.0.
- **Errors:** 13 of the 15 are clear tickets the undertrained model missed. The other 2 come from shared vocabulary ("update" and "tracking" pull tickets to technical), which word-swap checks confirm. The proposed fix is longer training.
- **Arabic tickets:** `distilbert-base-uncased` is English-only and splits Arabic text letter by letter. The plan is a multilingual model such as `xlm-roberta-base`, scored on separate Arabic validation and test slices.

## Method

| Step | What is done |
|---|---|
| Data | `support_tickets.csv` selected by its `split` column: 120 train (40 per class), 36 validation, 36 test. The test rows are not touched until the final step |
| Cleaning | `clean_text` lowercases, removes links and collapses whitespace into a new `clean` column. Negations (not, no, never) are kept, the raw `text` column is unchanged, and three `assert` tests pass |
| Baselines | `DummyClassifier(strategy="most_frequent")` and `TfidfVectorizer(ngram_range=(1, 2))` + `LogisticRegression`, each inside one scikit-learn `Pipeline`, fitted on the 120 shuffled training rows only |
| Transformer | `distilbert-base-uncased` with its own tokenizer (truncation, `max_length=64`, padding by `DataCollatorWithPadding`), `id2label` / `label2id`, `Trainer` with learning rate 2e-5, 2 epochs, seed 42, `load_best_model_at_end` on macro F1, `report_to="none"`. It reads the raw text, not the cleaned column |
| Saved model | Saved with its tokenizer, reloaded with `pipeline("text-classification")`, and tested on two self-written tickets |
| Comparison | `classification_report` and `confusion_matrix` with a fixed label order for TF-IDF and DistilBERT on validation |
| Error analysis | Every DistilBERT validation error in `errors.csv` (utf-8-sig), highest confidence first, each tagged with an `error_type` after reading the ticket |
| Final test | One model chosen on validation, then evaluated once on the test split. Times measured with `time.perf_counter` |

## Setup

You need Python 3.10 or newer (the saved run used Python 3.13).

### Windows (PowerShell)

```
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### macOS and Linux

```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

Put `support_tickets.csv` (the AMIT starter file for this assignment) next to the script, then run:

```
python ticket_classifier.py
```

- On the first run `distilbert-base-uncased` is downloaded from Hugging Face into the local cache. No token is needed.
- The whole run takes about 2 minutes on a 2-core CPU.
- The script writes `errors.csv`, the saved model in `ticket-model/` and checkpoints in `ticket-checkpoints/`. Neither folder is committed.
- Seed 42 is used everywhere. Two runs on the same CPU gave identical metrics and an identical `errors.csv`; only the measured times change.

## Files

| File | Content |
|---|---|
| `ticket_classifier.py` | The whole pipeline, from loading the data to the single test evaluation |
| `results.md` | Results table, per-class findings, error analysis, recommendation and Arabic tickets |
| `errors.csv` | The 15 misclassified validation tickets with true label, prediction, confidence and error type |
| `console_output.txt` | The full terminal output of the run used in `results.md` |
| `requirements.txt` | Pinned library versions |

The graded submission was `mohamed-ashraf-a14.zip` with the first four files. `support_tickets.csv` is course material and is not included here.
