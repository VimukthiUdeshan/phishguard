"""Model loading + inference + explanations used by the API."""
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np

from src.features import FEATURE_NAMES, extract

MODELS = Path(__file__).resolve().parents[1] / "models"


@lru_cache(maxsize=None)
def _load(name: str):
    path = MODELS / name
    return joblib.load(path) if path.exists() else None


@lru_cache(maxsize=None)
def _bert(task: str):
    path = MODELS / f"distilbert_{task}"
    if not path.exists():
        return None
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).eval()
    return tok, model, torch


def _bert_prob(task: str, text: str):
    loaded = _bert(task)
    if loaded is None:
        raise FileNotFoundError(f"models/distilbert_{task} not found - train it first")
    tok, model, torch = loaded
    with torch.no_grad():
        enc = tok(text, return_tensors="pt", truncation=True, max_length=128 if task == "sms" else 64)
        return torch.softmax(model(**enc).logits, dim=-1)[0, 1].item()


def predict_url(url: str, engine: str = "classical", threshold: float = 0.5) -> dict:
    import re
    url = re.sub(r"^[a-zA-Z]+://", "", url.strip())
    if engine == "distilbert":
        p = _bert_prob("url", url)
    else:
        pipe = _load("url_best.joblib")
        if pipe is None:
            raise FileNotFoundError("Train first: python -m src.train_url")
        p = float(pipe.predict_proba([url])[0, 1])
    return {"label": "phishing" if p >= threshold else "legitimate", "probability": round(p, 4),
            "engine": engine, "explanation": explain_url(url)}

def explain_url(url: str, top_k: int = 6):
    """Character n-gram contributions from the same LogReg model that made the verdict."""
    pipe = _load("url_logreg.joblib")
    if pipe is None:
        return []
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    x = vec.transform([url]).tocoo()
    names = vec.get_feature_names_out()
    contrib = [(names[j], v * clf.coef_[0][j]) for j, v in zip(x.col, x.data)]
    contrib.sort(key=lambda t: -abs(t[1]))
    return [{"token": t, "impact": round(float(c), 3)} for t, c in contrib[:top_k]]


def predict_sms(text: str, engine: str = "classical", threshold: float = 0.5) -> dict:
    if engine == "distilbert":
        p = _bert_prob("sms", text)
    else:
        pipe = _load("sms_best.joblib")
        if pipe is None:
            raise FileNotFoundError("Train first: python -m src.train_sms")
        p = float(pipe.predict_proba([text])[0, 1])
    return {"label": "spam" if p >= threshold else "ham", "probability": round(p, 4),
            "engine": engine, "explanation": explain_sms(text)}


def explain_sms(text: str, top_k: int = 6):
    """Token contributions = tfidf value * LogReg coefficient (exact for a linear model)."""
    pipe = _load("sms_logreg.joblib")
    if pipe is None:
        return []
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    x = vec.transform([text]).tocoo()
    names = vec.get_feature_names_out()
    contrib = [(names[j], v * clf.coef_[0][j]) for j, v in zip(x.col, x.data)]
    contrib.sort(key=lambda t: -abs(t[1]))
    return [{"token": t, "impact": round(float(c), 3)} for t, c in contrib[:top_k]]
