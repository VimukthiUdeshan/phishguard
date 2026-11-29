"""Train + compare classical SMS models.   Run: python -m src.train_sms"""
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.evaluate import evaluate, save_cm, save_results

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)


def load():
    df = pd.read_csv(ROOT / "data" / "raw" / "SMSSpamCollection", sep="\t", header=None,
                     names=["label", "text"], quoting=3, encoding="utf-8")
    df["y"] = (df.label == "spam").astype(int)
    df = df.drop_duplicates(subset="text")      # the UCI set has ~400 duplicates -> leakage risk
    # OPTIONAL: append your own Sinhala/Singlish rows here (columns: label,text,y)
    extra = ROOT / "data" / "raw" / "sinhala_singlish.csv"
    if extra.exists():
        e = pd.read_csv(extra)
        e["y"] = (e.label == "spam").astype(int)
        df = pd.concat([df, e[["label", "text", "y"]]]).drop_duplicates(subset="text")
    return df[["text", "y"]].reset_index(drop=True)


def tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True, max_features=50_000)


def main():
    df = load()
    print(f"{len(df):,} unique messages | spam share = {df.y.mean():.2%}")
    tr, tmp = train_test_split(df, test_size=0.30, stratify=df.y, random_state=42)
    va, te = train_test_split(tmp, test_size=0.50, stratify=tmp.y, random_state=42)
    pos_weight = (tr.y == 0).sum() / (tr.y == 1).sum()

    models = {
        "LogReg (TF-IDF)": Pipeline([("tfidf", tfidf()), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=10))]),
        "RandomForest (TF-IDF)": Pipeline([("tfidf", tfidf()), ("clf", RandomForestClassifier(n_estimators=300, n_jobs=-1, class_weight="balanced", random_state=42))]),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost (TF-IDF)"] = Pipeline([("tfidf", tfidf()), ("clf", XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1, scale_pos_weight=pos_weight, eval_metric="logloss", n_jobs=-1))])
    except ImportError:
        print("xgboost not installed -> skipping")

    best, best_f1, results = None, -1, {}
    for name, pipe in models.items():
        t0 = time.time()
        pipe.fit(tr.text.values, tr.y.values)
        secs = time.time() - t0
        val_f1 = evaluate(va.y, pipe.predict_proba(va.text.values)[:, 1])["f1"]
        m = evaluate(te.y, pipe.predict_proba(te.text.values)[:, 1])
        m.update(val_f1=val_f1, train_seconds=round(secs, 1))
        results[name] = m
        print(f"{name:24s} val F1={val_f1:.4f} | test F1={m['f1']:.4f} AUC={m['roc_auc']:.4f} FPR={m['fpr']:.4f}")
        key = name.split()[0].lower()
        save_cm(m, name, f"cm_sms_{key}.png")
        joblib.dump(pipe, MODELS / f"sms_{key}.joblib")
        if val_f1 > best_f1:
            best, best_f1 = (name, pipe), val_f1
    joblib.dump(best[1], MODELS / "sms_best.joblib")
    print("Best on validation:", best[0])
    save_results("sms", results)
    for n, d in [("train", tr), ("val", va), ("test", te)]:
        d.to_csv(ROOT / "data" / f"sms_{n}.csv", index=False)


if __name__ == "__main__":
    main()
