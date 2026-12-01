"""Tiền xử lý: làm sạch theo phương án A rồi chia train/val/test theo tên miền.

Chạy từ thư mục gốc dự án:
    python -m scripts.preprocess data/raw/malicious_phish.csv

Đầu ra:
    data/processed/{clean_option_a,train,val,test}.csv   (cột: url, label, domain)
    experiments/01_preprocess.json                       (thống kê để ghi nhật ký)
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

from src.data.clean import clean_option_a
from src.data.split import SEED, split_report, stratified_group_split

OUT = Path("data/processed")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(raw_path: str) -> None:
    t0 = time.time()
    df = pd.read_csv(raw_path, dtype=str, keep_default_na=False, na_values=[""])
    clean, stats = clean_option_a(df)
    train, val, test = stratified_group_split(clean, seed=SEED)
    report = {
        "raw_file": raw_path,
        "raw_sha256": sha256(raw_path),
        "seed": SEED,
        "cleaning": stats,
        "split": split_report(train, val, test),
        "seconds": round(time.time() - t0, 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for name, part in {"clean_option_a": clean, "train": train, "val": val, "test": test}.items():
        part.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8")
    Path("experiments").mkdir(exist_ok=True)
    Path("experiments/01_preprocess.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw/malicious_phish.csv")
