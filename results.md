# Support-ticket classifier: TF-IDF baseline vs fine-tuned DistilBERT

Mohamed Ashraf · AMIT Course 4, Topic 14 · every number below is copied from `console_output.txt`

All three models use the same 120 training tickets (the whole training split, shuffled with seed 42) and are scored on the same 36 validation tickets, with the label order billing, delivery, technical. The test split was used once, at the end, for the chosen model only.

## Results table

| Model | Validation accuracy | Validation macro F1 | Weakest class (F1) |
|---|---|---|---|
| Dummy (most frequent) | 0.3333 | 0.1667 | delivery / technical (0.0000) |
| TF-IDF + LogisticRegression | 0.9167 | 0.9177 | billing (0.8800) |
| Fine-tuned DistilBERT | 0.5833 | 0.5295 | delivery (0.2857) |

**The transformer did not beat the baseline.** Its validation macro F1 is 0.3882 below TF-IDF. The best checkpoint was the one after epoch 2 (macro F1 0.5295 against 0.514 after epoch 1). Through the saved-model pipeline, both tickets I wrote were routed correctly, but with low scores: billing at 0.3719 and delivery at 0.3512.

TF-IDF reads the `clean` column. DistilBERT reads the raw `text` column, because its own uncased tokenizer already lowercases and splits the text, and it was pretrained on normal written text, so extra cleaning would only move the input away from what it learned.

## Per-class findings

- **Dummy:** it predicts billing for every ticket, so delivery and technical get F1 0.0000. This is the floor any real model must beat (macro F1 0.1667).
- **TF-IDF:** the weakest class is billing (F1 0.8800, recall 0.9167, precision 0.8462). Reading the confusion matrix row by row, its three mistakes are spread out: one billing ticket went to technical, and one delivery and one technical ticket went to billing. Billing is part of every mix-up, but no single pair dominates.
- **DistilBERT:** the weakest class is delivery (F1 0.2857, recall 0.1667). Only 2 of the 12 delivery tickets were found; 5 went to billing and 5 to technical. Technical has recall 0.9167 but precision 0.5500, so it is where most wrong predictions land. The classes mixed up most are delivery read as billing and delivery read as technical.

## Error analysis

The fine-tuned model got 15 of the 36 validation tickets wrong. All 15 are in `errors.csv`, highest confidence first.

| error_type | Count |
|---|---|
| clear ticket, model undertrained | 13 |
| shared vocabulary | 2 |

- **clear ticket, model undertrained:** the ticket names its queue plainly ("My package is a week late", "The invoice has a wrong total") and a person would route it at once. The model is barely trained. Its most confident mistake has confidence 0.3696 and its least confident 0.3351, close to a blind one-in-three guess. The average training loss only went from 1.094 in epoch 1 to 1.003 in epoch 2, over 30 optimisation steps.
- **shared vocabulary:** a word linked to another queue in the training tickets pulls the prediction. "update" and "tracking" both pushed tickets to technical. The word-swap check in the output confirms it: rewording "update" to "correct", or "Tracking" to "My order", moves the prediction from technical to billing.
- **No negation errors and no label noise:** the two billing tickets containing "did not" stay technical when reworded without it, and every validation label matches its ticket text.

**Fix:** most errors come from under-training, so the fix is to train longer. Raise `num_train_epochs` from 2 to 10, then compare validation macro F1 with TF-IDF again, without touching the test split.

## Recommendation

Chosen on validation only, with the rule written before the comparison: the transformer had to beat TF-IDF by at least 0.05 validation macro F1. The gap was -0.3882, so TF-IDF was chosen and scored once on the test split:

```
                pred billing  pred delivery  pred technical
true billing              12              0               0
true delivery              2             10               0
true technical             0              0              12
```

| | Test accuracy | Test macro F1 | Validation macro F1 | Gap |
|---|---|---|---|---|
| TF-IDF + LogisticRegression | 0.9444 | 0.9441 | 0.9177 | +0.0263 |

| Cost on this CPU | Fine-tuned DistilBERT | TF-IDF + LogisticRegression |
|---|---|---|
| Training time | 10.3 s | 0.015 s |
| Prediction time per ticket | 25.74 ms | 0.47 ms |
| Licence | apache-2.0 (model card) | own model; scikit-learn is BSD licensed |

I recommend the TF-IDF + LogisticRegression model for this proof of concept. On the same validation tickets it reached macro F1 0.9177 against 0.5295 for the fine-tuned DistilBERT, and on the test split, used once, it scored macro F1 0.9441. It is also much cheaper to run: it trains in 0.015 s instead of 10.3 s and predicts a ticket in 0.47 ms instead of 25.74 ms on the same CPU, with no GPU needed. The licence is not the problem, since distilbert-base-uncased is apache-2.0. The problem is that 120 tickets with the fixed 2 epochs at learning rate 2e-5 give only 30 optimisation steps, which leaves the model close to guessing. With this data the transformer is not worth its extra cost; I would test it again only after training it longer on more labelled tickets, and switch only if it beats TF-IDF on validation by at least 0.05 macro F1.

## Arabic tickets

distilbert-base-uncased is not suitable for Arabic tickets: it was pretrained on English text only (BookCorpus and English Wikipedia), and its vocabulary holds Arabic only as single letters, so an Egyptian delivery complaint such as the course's `arabic_review.txt` is cut into letter-by-letter pieces that carry almost no meaning. Its uncased tokenizer also strips accents, which drops the hamza and diacritics (أ becomes ا) and changes the written words. I would try a multilingual model such as xlm-roberta-base, which was pretrained on text that includes Arabic, and compare it with an Arabic model such as CAMeLBERT, which has a dialect version. To measure Arabic separately, I would label a set of real Arabic tickets (Egyptian dialect and mixed Arabic-English included), add a language column, and report accuracy, macro F1 and per-class recall for Arabic and English on their own validation and test slices, so a strong English score cannot hide weak Arabic performance.
