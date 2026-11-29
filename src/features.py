"""Hand-crafted URL features. Every feature is cheap, explainable and works offline
(domain age needs WHOIS lookups -> slow/flaky, so it's deliberately left out)."""
import math
import re
from collections import Counter
from urllib.parse import urlparse

import numpy as np

SUSPICIOUS_WORDS = ["login", "verify", "update", "secure", "account", "bank", "paypal",
                    "signin", "confirm", "password", "free", "bonus", "webscr", "wallet",
                    "support", "billing", "suspend"]
SHORTENERS = {"bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly", "cutt.ly"}
IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def normalize(url: str) -> str:
    """Many public datasets store URLs without a scheme; urlparse needs one to find the host."""
    url = str(url).strip()
    return url if SCHEME_RE.match(url) else "http://" + url


def _port(p):
    try:
        return p.port
    except ValueError:
        return None


def extract(url: str) -> dict:
    raw = str(url).strip()
    had_scheme = bool(SCHEME_RE.match(raw))
    try:
        p = urlparse(normalize(raw))
        host = (p.hostname or "").lower()
    except ValueError:
        p, host = urlparse("http://invalid"), ""
    path = p.path or ""
    lower = raw.lower()
    parts = host.split(".") if host else []
    n_digits = sum(c.isdigit() for c in raw)
    return {
        "url_len": len(raw),
        "host_len": len(host),
        "path_len": len(path),
        "query_len": len(p.query),
        "n_dots": raw.count("."),
        "n_hyphens": raw.count("-"),
        "n_hyphens_host": host.count("-"),
        "n_at": raw.count("@"),
        "n_qmark": raw.count("?"),
        "n_eq": raw.count("="),
        "n_amp": raw.count("&"),
        "n_slash": raw.count("/"),
        "n_percent": raw.count("%"),
        "n_digits": n_digits,
        "digit_ratio": n_digits / max(len(raw), 1),
        "n_subdomains": max(len(parts) - 2, 0),
        "has_ip_host": int(bool(IP_RE.match(host))),
        "is_https": int(had_scheme and p.scheme == "https"),
        "has_port": int(_port(p) is not None),
        "entropy_url": shannon_entropy(lower),
        "entropy_host": shannon_entropy(host),
        "n_susp_words": sum(w in lower for w in SUSPICIOUS_WORDS),
        "is_shortener": int(host in SHORTENERS),
        "tld_len": len(parts[-1]) if parts else 0,
        "path_depth": path.count("/"),
        "has_double_slash_path": int("//" in path),
        "has_www": int(host.startswith("www.")),
    }


FEATURE_NAMES = list(extract("http://example.com").keys())


def feature_matrix(urls) -> np.ndarray:
    """Used inside sklearn Pipelines via FunctionTransformer."""
    return np.array([list(extract(u).values()) for u in urls], dtype=float)
