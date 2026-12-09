# Assignment 14: support-ticket classifier, TF-IDF baseline vs fine-tuned DistilBERT.
# Run it next to support_tickets.csv: python ticket_classifier.py

# 1) imports, seed and settings
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
import transformers
from datasets import Dataset, disable_progress_bars
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer,
                          TrainingArguments, pipeline, set_seed)

SEED = 42
MAX_TRAIN_ROWS = 1000
MODEL_NAME = "distilbert-base-uncased"
MODEL_LICENSE = "apache-2.0"  # licence shown on the distilbert-base-uncased model card
MIN_GAIN = 0.05  # the transformer must beat TF-IDF validation macro F1 by this much to be worth its cost
LABELS = ["billing", "delivery", "technical"]
label2id = {label: i for i, label in enumerate(LABELS)}
id2label = {i: label for label, i in label2id.items()}

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "support_tickets.csv"
CHECKPOINT_DIR = ROOT / "ticket-checkpoints"
MODEL_DIR = ROOT / "ticket-model"

set_seed(SEED)
disable_progress_bars()
transformers.logging.disable_progress_bar()
pd.set_option("display.width", 140)
pd.set_option("display.max_colwidth", 70)
print(f"transformers {transformers.__version__} | torch {torch.__version__} | scikit-learn {sklearn.__version__} "
      f"| pandas {pd.__version__} | seed {SEED}")


# 2) load the data and select the rows by the split column (test rows stay untouched until step 11)
df = pd.read_csv(DATA_FILE)
train_all = df[df["split"] == "train"].copy()
val_df = df[df["split"] == "validation"].copy()
test_df = df[df["split"] == "test"].copy()

print(f"\nShapes: train {train_all.shape}, validation {val_df.shape}, test {test_df.shape}")
print("Training label counts:")
print(train_all["label"].value_counts().reindex(LABELS).to_string())
print("\nThree raw training tickets:")
print(train_all.sample(3, random_state=SEED)[["label", "text"]].to_string(index=False))


# 3) clean the text for TF-IDF: lowercase, drop links, collapse whitespace (not / no / never stay)
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")


def clean_text(text):
    """Lowercase the ticket, remove links and collapse repeated whitespace. Words and punctuation stay."""
    text = URL_PATTERN.sub(" ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


assert clean_text("Payment FAILED!!! see https://x.com") == "payment failed!!! see"
assert clean_text("I did   NOT get my refund, see www.shop.com/r?id=7 ") == "i did not get my refund, see"
assert clean_text("No update, never   arrived") == "no update, never arrived"
print("\nclean_text checks passed")

for part in (train_all, val_df):
    part["clean"] = part["text"].apply(clean_text)
example = train_all.iloc[6]
print(f"raw:   {example['text']}\nclean: {example['clean']}")


# 4) the same training rows for every model: shuffle with seed 42 and keep at most 1000
train_df = train_all.sample(frac=1, random_state=SEED).head(MAX_TRAIN_ROWS).reset_index(drop=True)
print(f"\nTraining rows used by all three models: {len(train_df)} of {len(train_all)}")
print(train_df["label"].value_counts().reindex(LABELS).to_string())


def scores(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    return acc, macro_f1


def show_report(name, split, y_true, y_pred):
    print(f"\n{name}: {split} classification report")
    print(classification_report(y_true, y_pred, labels=LABELS, digits=4, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    print(f"{name}: {split} confusion matrix (rows = true, columns = predicted)")
    print(pd.DataFrame(cm, index=[f"true {c}" for c in LABELS], columns=[f"pred {c}" for c in LABELS]).to_string())


# 5) baselines: each one is a single Pipeline, so the vectorizer only ever sees training rows
dummy = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("model", DummyClassifier(strategy="most_frequent")),
])
tfidf = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
])

dummy.fit(train_df["clean"], train_df["label"])
start = time.perf_counter()
tfidf.fit(train_df["clean"], train_df["label"])
tfidf_train_seconds = time.perf_counter() - start

val_preds = {
    "Dummy (most frequent)": dummy.predict(val_df["clean"]),
    "TF-IDF + LogisticRegression": tfidf.predict(val_df["clean"]),
}
print("\nBaselines on the validation split")
for name, pred in val_preds.items():
    acc, macro_f1 = scores(val_df["label"], pred)
    print(f"  {name:<28} accuracy {acc:.4f} | macro F1 {macro_f1:.4f}")


# 6) validation report for the TF-IDF model
show_report("TF-IDF + LogisticRegression", "validation", val_df["label"], val_preds["TF-IDF + LogisticRegression"])


# 7) fine-tune distilbert-base-uncased on the same rows, fed the raw text (it has its own tokenizer)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def to_dataset(frame):
    data = Dataset.from_dict({"text": frame["text"].tolist(), "label": frame["label"].map(label2id).tolist()})
    return data.map(lambda batch: tokenizer(batch["text"], truncation=True, max_length=64), batched=True)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, labels=list(id2label), average="macro", zero_division=0),
    }


def softmax(logits):
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


train_ds = to_dataset(train_df)
val_ds = to_dataset(val_df)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=len(LABELS), id2label=id2label, label2id=label2id
)
args = TrainingArguments(
    output_dir=str(CHECKPOINT_DIR),
    learning_rate=2e-5,
    num_train_epochs=2,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=32,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",
    save_total_limit=2,
    dataloader_pin_memory=torch.cuda.is_available(),
    seed=SEED,
    report_to="none",
    disable_tqdm=True,
)
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
)

print(f"\nFine-tuning {MODEL_NAME} on {len(train_ds)} tickets, device {trainer.args.device}")
start = time.perf_counter()
trainer.train()
train_seconds = time.perf_counter() - start
print(f"Training time: {train_seconds:.1f} s for {trainer.state.global_step} optimisation steps "
      f"(trainer.train(), 2 epochs with an evaluation after each)")

trainer.save_model(str(MODEL_DIR))
tokenizer.save_pretrained(str(MODEL_DIR))
print(f"Model and tokenizer saved to {MODEL_DIR.name}/")


# 8) reload the saved model with a pipeline, classify two tickets I wrote, and time predictions
classifier = pipeline("text-classification", model=str(MODEL_DIR), tokenizer=str(MODEL_DIR))
my_tickets = [
    "My refund for the returned blender still has not reached my card",
    "The courier keeps saying my parcel is out for delivery but it never comes",
]
print("\nTwo tickets I wrote, classified by the saved model:")
for ticket, out in zip(my_tickets, classifier(my_tickets)):
    print(f"  {out['label']:<9} (score {out['score']:.4f})  {ticket}")

timing_texts = pd.concat([train_df["text"], val_df["text"]]).tolist()  # train + validation only, no test rows
classifier(timing_texts[:5])
start = time.perf_counter()
for ticket in timing_texts:
    classifier(ticket)
transformer_ms = (time.perf_counter() - start) / len(timing_texts) * 1000

start = time.perf_counter()
for ticket in timing_texts:
    tfidf.predict([clean_text(ticket)])
tfidf_ms = (time.perf_counter() - start) / len(timing_texts) * 1000
print(f"\nPrediction time per ticket, one ticket at a time over {len(timing_texts)} tickets:")
print(f"  fine-tuned DistilBERT: {transformer_ms:.2f} ms | TF-IDF + LogisticRegression: {tfidf_ms:.2f} ms")


# 9) validation report for the fine-tuned model and the comparison table
val_probs = softmax(trainer.predict(val_ds).predictions)
val_df["predicted_label"] = [id2label[i] for i in val_probs.argmax(axis=1)]
val_df["confidence"] = val_probs.max(axis=1)
val_preds["Fine-tuned DistilBERT"] = val_df["predicted_label"].to_numpy()

show_report("Fine-tuned DistilBERT", "validation", val_df["label"], val_preds["Fine-tuned DistilBERT"])

rows = []
for name, pred in val_preds.items():
    acc, macro_f1 = scores(val_df["label"], pred)
    per_class = f1_score(val_df["label"], pred, labels=LABELS, average=None, zero_division=0)
    weakest = " / ".join(c for c, v in zip(LABELS, per_class) if v == per_class.min())
    rows.append({"model": name, "accuracy": round(acc, 4), "macro_f1": round(macro_f1, 4),
                 "weakest class": f"{weakest} (F1 {per_class.min():.4f})"})
comparison = pd.DataFrame(rows)
print("\nValidation comparison (same 36 rows, same label order)")
print(comparison.to_string(index=False))


# 10) error analysis: the fine-tuned model's validation mistakes, highest confidence first
# tags set by reading each mistake; word swaps on the saved model showed which words pull a ticket to the wrong class
CLEAR = "clear ticket, model undertrained"
ERROR_TYPES = {
    "Tracking shows no movement for four days": "shared vocabulary",
    "I cannot sign in to my account": CLEAR,
    "Please update the tax number on my invoice": "shared vocabulary",
    "The box arrived crushed with a broken screen": CLEAR,
    "My promo code did not reduce the price": CLEAR,
    "My order went to another city": CLEAR,
    "The invoice has a wrong total": CLEAR,
    "I received the wrong product in the box": CLEAR,
    "Please change my delivery date": CLEAR,
    "The bill shows an item I did not buy": CLEAR,
    "Marked delivered but nothing came": CLEAR,
    "My package is a week late": CLEAR,
    "Delivery to my office failed twice": CLEAR,
    "The driver never called before arriving": CLEAR,
    "The courier delivered to the wrong address": CLEAR,
}

errors = val_df[val_df["label"] != val_df["predicted_label"]].sort_values("confidence", ascending=False)
errors = errors.rename(columns={"label": "true_label"})
errors["error_type"] = errors["text"].map(ERROR_TYPES).fillna("not reviewed")
errors["confidence"] = errors["confidence"].round(4)
errors = errors[["text", "true_label", "predicted_label", "confidence", "error_type"]]
errors.to_csv(ROOT / "errors.csv", index=False, encoding="utf-8-sig")

print(f"\nFine-tuned model validation errors: {len(errors)} of {len(val_df)} (written to errors.csv)")
print(errors.to_string(index=False))
print("\nErrors per type:")
print(errors["error_type"].value_counts().to_string())

word_swaps = [
    ("Please update the tax number on my invoice", "Please correct the tax number on my invoice"),
    ("Tracking shows no movement for four days", "My order shows no movement for four days"),
    ("My promo code did not reduce the price", "My promo code reduced the price wrongly"),
    ("The bill shows an item I did not buy", "The bill shows an item I never bought"),
]
print("\nWord-swap checks on the saved model (prediction before -> after rewording):")
for original, reworded in word_swaps:
    before, after = classifier(original)[0]["label"], classifier(reworded)[0]["label"]
    print(f"  {before:<9} -> {after:<9} {original}  ->  {reworded}")


# 11) choose on validation results only, then score that one model on the test split, once
tfidf_f1 = scores(val_df["label"], val_preds["TF-IDF + LogisticRegression"])[1]
transformer_f1 = scores(val_df["label"], val_preds["Fine-tuned DistilBERT"])[1]
gain = transformer_f1 - tfidf_f1
chosen = "Fine-tuned DistilBERT" if gain >= MIN_GAIN else "TF-IDF + LogisticRegression"
print(f"\nDecision rule: choose the transformer only if its validation macro F1 is at least {MIN_GAIN} higher.")
print(f"Validation macro F1: transformer {transformer_f1:.4f} - TF-IDF {tfidf_f1:.4f} = {gain:+.4f} -> chosen: {chosen}")

if chosen == "Fine-tuned DistilBERT":
    test_pred = [id2label[i] for i in trainer.predict(to_dataset(test_df)).predictions.argmax(axis=1)]
else:
    test_df["clean"] = test_df["text"].apply(clean_text)
    test_pred = tfidf.predict(test_df["clean"])

show_report(chosen, "test", test_df["label"], test_pred)
test_acc, test_f1 = scores(test_df["label"], test_pred)
chosen_val_f1 = transformer_f1 if chosen == "Fine-tuned DistilBERT" else tfidf_f1
print(f"\nTest (used once): accuracy {test_acc:.4f} | macro F1 {test_f1:.4f} "
      f"(validation macro F1 {chosen_val_f1:.4f}, gap {test_f1 - chosen_val_f1:+.4f})")


# 12) cost summary for the recommendation
print("\nCost and licence")
print(f"  DistilBERT training time: {train_seconds:.1f} s | TF-IDF training time: {tfidf_train_seconds:.3f} s")
print(f"  Prediction time per ticket: DistilBERT {transformer_ms:.2f} ms | TF-IDF {tfidf_ms:.2f} ms")
print(f"  {MODEL_NAME} licence (model card): {MODEL_LICENSE}")
