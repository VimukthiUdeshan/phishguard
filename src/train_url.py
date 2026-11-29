"""Train + compare classical URL models.
Run:  python -m src.train_url [--sample 100000]

Design choices (good interview material):
 * Dedupe URLs BEFORE splitting -> no train/test leakage from duplicates.
 * Stratified 70/15/15 train/val/test. Val picks the best model; test is touched once.
 * Imbalance: class_weight='balanced' / scale_pos_weight (no SMOTE needed for text-ish features).
 * Two model families: (a) char n-gram TF-IDF + LR  (b) handcrafted features + RF / XGBoost.
"""
import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.evaluate import evaluate, save_cm, save_results
from src.features import feature_matrix

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)


def load(sample=None, seed=42):
    df = pd.read_csv(ROOT / "data" / "raw" / "phishing_site_urls.csv")
    df.columns = [c.lower() for c in df.columns]           # URL,Label -> url,label
    df["url"] = df["url"].str.replace(r"^[a-zA-Z]+://", "", regex=True)
    df["y"] = (df["label"].astype(str).str.lower().isin(["bad", "phishing", "1"])).astype(int)
    tranco = ROOT / "data" / "raw" / "tranco.csv"
    if tranco.exists():
        t = pd.read_csv(tranco, header=None, names=["rank", "domain"]).head(100_000)
        df = pd.concat([df, pd.DataFrame({"url": t.domain, "label": "good", "y": 0})])
    df = df.drop_duplicates(subset="url")
    if sample and len(df) > sample:
        df, _ = train_test_split(df, train_size=sample, stratify=df["y"], random_state=seed)
    return df[["url", "y"]].reset_index(drop=True)


def split(df, seed=42):
    tr, tmp = train_test_split(df, test_size=0.30, stratify=df.y, random_state=seed)
    va, te = train_test_split(tmp, test_size=0.50, stratify=tmp.y, random_state=seed)
    return tr, va, te


def build_models(pos_weight):
    models = {
        "LogReg (char 3-5gram TF-IDF)": Pipeline([
            ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=300_000, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=5))]),
        "RandomForest (handcrafted)": Pipeline([
            ("feat", FunctionTransformer(feature_matrix)),
            ("clf", RandomForestClassifier(n_estimators=300, n_jobs=-1, class_weight="balanced", random_state=42))]),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost (handcrafted)"] = Pipeline([
            ("feat", FunctionTransformer(feature_matrix)),
            ("clf", XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1, subsample=0.9,
                                  scale_pos_weight=pos_weight, n_jobs=-1, eval_metric="logloss"))])
    except ImportError:
        print("xgboost not installed -> skipping XGBoost")
    return models


def main(sample):
    df = load(sample)
    print(f"{len(df):,} unique URLs | phishing share = {df.y.mean():.2%}")
    tr, va, te = split(df)
    pos_weight = (tr.y == 0).sum() / max((tr.y == 1).sum(), 1)

    best, best_f1, results = None, -1, {}
    for name, pipe in build_models(pos_weight).items():
        t0 = time.time()
        pipe.fit(tr.url.values, tr.y.values)
        train_s = time.time() - t0
        val_f1 = evaluate(va.y, pipe.predict_proba(va.url.values)[:, 1])["f1"]
        t0 = time.time()
        m = evaluate(te.y, pipe.predict_proba(te.url.values)[:, 1])
        m.update(val_f1=val_f1, train_seconds=round(train_s, 1),
                 predict_seconds=round(time.time() - t0, 2))
        results[name] = m
        print(f"{name:32s} val F1={val_f1:.4f} | test F1={m['f1']:.4f} AUC={m['roc_auc']:.4f} FPR={m['fpr']:.4f}")
        save_cm(m, name, f"cm_url_{name.split()[0].lower()}.png")
        joblib.dump(pipe, MODELS / f"url_{name.split()[0].lower()}.joblib")
        if val_f1 > best_f1:
            best, best_f1 = (name, pipe), val_f1

    joblib.dump(best[1], MODELS / "url_best.joblib")
    print("Best on validation:", best[0])
    save_results("url", results)
    # save the exact test split so the transformer is evaluated on identical rows
    te.to_csv(ROOT / "data" / "url_test.csv", index=False)
    tr.to_csv(ROOT / "data" / "url_train.csv", index=False)
    va.to_csv(ROOT / "data" / "url_val.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=None, help="subsample rows for quick runs")
    main(ap.parse_args().sample)
