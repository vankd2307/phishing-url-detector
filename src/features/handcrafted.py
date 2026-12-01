"""Đặc trưng thủ công (lexical features) cho baseline LR và RF.

Chỉ dùng chuỗi URL, không truy cập mạng. Danh sách bám theo nhóm đặc trưng nêu ở mục 1.2.2
bản nháp: độ dài, đếm ký tự, tỉ lệ, IP, HTTPS, entropy Shannon, từ khóa đáng ngờ.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import pandas as pd

from src.data.normalize import _IPV4, extract_host

SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")
SUSPICIOUS_WORDS = (
    "login", "signin", "logon", "verify", "account", "update", "secure", "banking",
    "confirm", "password", "webscr", "ebayisapi", "paypal", "free", "bonus", "lucky",
)

FEATURE_NAMES = [
    "url_len", "host_len", "path_len", "query_len", "n_dots", "n_hyphen", "n_underscore",
    "n_slash", "n_question", "n_equal", "n_amp", "n_at", "n_percent", "n_digits", "n_letters",
    "n_upper", "n_non_ascii", "digit_ratio", "letter_ratio", "special_ratio", "host_n_dots",
    "has_ip", "has_port", "has_scheme", "is_https", "has_www", "tld_len", "entropy",
    "n_suspicious_words",
]


def _split_parts(url: str):
    rest = SCHEME_RE.sub("", url, count=1)
    m = re.search(r"[/?#]", rest)
    authority = rest[: m.start()] if m else rest
    tail = rest[m.start():] if m else ""
    path = re.split(r"[?#]", tail, maxsplit=1)[0]
    q = tail.split("?", 1)[1].split("#", 1)[0] if "?" in tail else ""
    return authority, path, q


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def _one(url: str) -> list:
    authority, path, query = _split_parts(url)
    host = extract_host(url)
    L = len(url)
    digits = sum(ch.isdigit() for ch in url)
    letters = sum(ch.isalpha() for ch in url)
    special = L - digits - letters
    low = url.lower()
    tld = host.rsplit(".", 1)[-1] if "." in host else ""
    return [
        L, len(host), len(path), len(query), url.count("."), url.count("-"), url.count("_"),
        url.count("/"), url.count("?"), url.count("="), url.count("&"), url.count("@"),
        url.count("%"), digits, letters, sum(ch.isupper() for ch in url),
        sum(ord(ch) > 127 for ch in url), digits / L if L else 0.0, letters / L if L else 0.0,
        special / L if L else 0.0, host.count("."), int(bool(_IPV4.match(host))),
        int(bool(re.search(r":\d+$", authority))), int(bool(SCHEME_RE.match(url))),
        int(low.startswith("https://")), int(host.startswith("www.")),
        0 if tld.isdigit() else len(tld), _entropy(url),
        sum(low.count(w) for w in SUSPICIOUS_WORDS),
    ]


def extract_features(urls) -> pd.DataFrame:
    return pd.DataFrame([_one(u) for u in urls], columns=FEATURE_NAMES).astype(np.float32)
