"""Fine-tune DistilBERT on either task. Uses the SAME splits the classical scripts saved,
so the comparison is apples-to-apples.

  python -m src.train_transformer --task sms
  python -m src.train_transformer --task url --max_train 30000      # URLs are big: subsample on CPU

GPU strongly recommended (free Colab T4 is enough: SMS ~3 min, 30k URLs ~10 min).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments)

from src.evaluate import evaluate, save_cm, save_results

ROOT = Path(__file__).resolve().parents[1]
NAME = "distilbert-base-uncased"


class DS(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tok, max_len):
        self.enc = tok(list(texts), truncation=True, max_length=max_len, padding=True)
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.labels[i])
        return item


def main(a):
    d = ROOT / "data"
    col = "text" if a.task == "sms" else "url"
    tr, va, te = (pd.read_csv(d / f"{a.task}_{s}.csv") for s in ["train", "val", "test"])
    if a.max_train and len(tr) > a.max_train:
        tr = tr.sample(a.max_train, random_state=42)
    max_len = 128 if a.task == "sms" else 64

    tok = AutoTokenizer.from_pretrained(NAME)
    model = AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=2)
    ds_tr, ds_va, ds_te = (DS(x[col], x.y, tok, max_len) for x in (tr, va, te))

    args = TrainingArguments(
        output_dir=str(ROOT / "models" / f"_ckpt_{a.task}"), num_train_epochs=a.epochs,
        per_device_train_batch_size=a.batch, per_device_eval_batch_size=64, learning_rate=2e-5,
        weight_decay=0.01, logging_steps=50, save_strategy="no",
        report_to="none", fp16=torch.cuda.is_available())
    trainer = Trainer(model=model, args=args, train_dataset=ds_tr)
    trainer.train()

    def probs(ds):
        logits = trainer.predict(ds).predictions
        e = np.exp(logits - logits.max(1, keepdims=True))
        return (e / e.sum(1, keepdims=True))[:, 1]

    m = evaluate(te.y, probs(ds_te))
    m["val_f1"] = evaluate(va.y, probs(ds_va))["f1"]
    print(m)
    save_results(a.task, {"DistilBERT (fine-tuned)": m})
    save_cm(m, "DistilBERT", f"cm_{a.task}_distilbert.png")
    out = ROOT / "models" / f"distilbert_{a.task}"
    trainer.save_model(str(out))
    tok.save_pretrained(str(out))
    print("saved ->", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["sms", "url"], required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max_train", type=int, default=None)
    main(ap.parse_args())
