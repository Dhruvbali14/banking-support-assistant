"""Fine-tune DistilBERT on Banking77 for intent classification.

Usage: python src/train_classifier.py [--epochs 4] [--out models/intent_clf]
"""
import argparse
import json
from collections import Counter

import numpy as np
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments)

from common import CLF_DIR, RESULTS, load_banking77


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="distilbert-base-uncased")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--out", default=str(CLF_DIR))
    args = ap.parse_args()

    train, test, names = load_banking77()
    l2i = {n: i for i, n in enumerate(names)}
    tr, va = train_test_split(train, test_size=0.1, random_state=42, stratify=[l2i[l] for _, l in train])

    tok = AutoTokenizer.from_pretrained(args.base)

    def to_ds(rows):
        ds = Dataset.from_dict({"text": [t for t, _ in rows], "label": [l2i[l] for _, l in rows]})
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=64), batched=True)

    d_tr, d_va, d_te = to_ds(tr), to_ds(va), to_ds(test)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.base, num_labels=len(names), id2label=dict(enumerate(names)), label2id=l2i)

    def metrics(p):
        preds = p.predictions.argmax(-1)
        return {"accuracy": accuracy_score(p.label_ids, preds),
                "macro_f1": f1_score(p.label_ids, preds, average="macro")}

    targs = TrainingArguments(
        output_dir="ckpt_clf", num_train_epochs=args.epochs, per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=64, learning_rate=args.lr, weight_decay=0.01,
        eval_strategy="epoch", save_strategy="no", logging_steps=50, report_to="none", fp16=False)
    trainer = Trainer(model=model, args=targs, train_dataset=d_tr, eval_dataset=d_va,
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)
    trainer.train()

    # final evaluation on the official test split
    pred = trainer.predict(d_te)
    y_pred, y_true = pred.predictions.argmax(-1), pred.label_ids
    report = classification_report(y_true, y_pred, target_names=names, output_dict=True, zero_division=0)
    confusions = Counter((names[t], names[p]) for t, p in zip(y_true, y_pred) if t != p)
    out = {
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "test_macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "top_confusions": [{"true": t, "pred": p, "count": c} for (t, p), c in confusions.most_common(15)],
        "per_class": {n: report[n] for n in names},
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "classifier_eval.json").write_text(json.dumps(out, indent=2))
    print(f"TEST accuracy={out['test_accuracy']:.4f} macro_f1={out['test_macro_f1']:.4f}")

    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
