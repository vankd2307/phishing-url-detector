"""Đo tỉ lệ URL trong bộ dữ liệu bị bộ kiểm tra URL của backend từ chối (backend/app/url_check.py).

Mục đích: bảo đảm bộ kiểm tra chỉ chặn chuỗi không phải URL web, không âm thầm bỏ sót một phần
đáng kể URL phishing thật. Kết quả ghi vào experiments/03_backend_validator.json.

    python scripts/check_backend_validator.py
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.url_check import InvalidURL, prepare_url  # noqa: E402
from src.data.normalize import extract_host  # noqa: E402


def category(url: str, code: str) -> str:
    """Phân loại thô nguyên nhân bị từ chối, chỉ để mô tả trong báo cáo."""
    if code != "invalid_host":
        return code
    if url[:1] in "'\"":
        return "invalid_host:leading_quote"
    host = extract_host(url)
    if any(ord(ch) > 127 for ch in host) and not all(ch.isalnum() or ch in ".-_" for ch in host):
        return "invalid_host:binary_garbage"
    if "." not in host:
        return "invalid_host:no_dot"
    return "invalid_host:other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "data/processed"))
    ap.add_argument("--out", default=str(ROOT / "experiments/03_backend_validator.json"))
    args = ap.parse_args()

    result = {}
    for split in ("train", "val", "test"):
        df = pd.read_csv(Path(args.data_dir) / f"{split}.csv")
        by_label = collections.Counter(df["label"])
        rej = collections.Counter()
        cats = collections.Counter()
        for url, label in zip(df["url"], df["label"]):
            try:
                prepare_url(url)
            except InvalidURL as e:
                rej[int(label)] += 1
                cats[f"{category(url, e.code)}|{'phishing' if label == 1 else 'benign'}"] += 1
        n_rej = sum(rej.values())
        result[split] = {
            "n": len(df),
            "rejected": n_rej,
            "rejected_rate": round(n_rej / len(df), 6),
            "rejected_benign": rej[0], "benign_total": by_label[0],
            "rejected_phishing": rej[1], "phishing_total": by_label[1],
            "rejected_phishing_rate": round(rej[1] / by_label[1], 6),
            "by_reason": dict(sorted(cats.items(), key=lambda kv: -kv[1])),
        }
        r = result[split]
        print(f"{split}: từ chối {n_rej}/{len(df)} ({r['rejected_rate']:.2%}); phishing {rej[1]}/{by_label[1]} "
              f"({r['rejected_phishing_rate']:.2%}); {r['by_reason']}")
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Đã ghi", args.out)


if __name__ == "__main__":
    main()
