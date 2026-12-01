"""Dựng tokenizer ký tự từ tập train (đã áp dụng cấu hình) và chọn MAX_LEN.

Chạy:  python -m scripts.build_tokenizer canon_aug      (cấu hình chính)
       python -m scripts.build_tokenizer raw            (đối chứng)
Đầu ra: models/<cấu hình>/tokenizer.json, experiments/02_tokenizer_<cấu hình>.json
"""
import sys
import json
from pathlib import Path

import pandas as pd

from src.data.tokenizer import UNK_ID, CharTokenizer, choose_max_len
from src.data.variants import VARIANTS, train_frame, transform

MIN_FREQ = 5
CANDIDATES = (128, 200, 256, 300, 384)
COVERAGE = 0.99


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(f"data/processed/{name}.csv", dtype={"url": str}, keep_default_na=False)


def main(variant: str) -> None:
    assert variant in VARIANTS, variant
    raw = {n: load(n) for n in ("train", "val", "test")}
    T = transform(variant)
    parts = {
        "train": train_frame(raw["train"], variant),
        "val": raw["val"].assign(url=T(raw["val"]["url"])),
        "test": raw["test"].assign(url=T(raw["test"]["url"])),
    }
    lens = parts["train"]["url"].str.len().to_numpy()
    max_len = choose_max_len(lens, CANDIDATES, COVERAGE)
    tok = CharTokenizer.fit(parts["train"]["url"], max_len=max_len, min_freq=MIN_FREQ)

    rep = {
        "variant": variant,
        "min_freq": MIN_FREQ,
        "max_len_rule": f"nhỏ nhất trong {list(CANDIDATES)} giữ trọn >= {COVERAGE:.0%} URL train",
        "max_len": max_len,
        "train_coverage_by_candidate": {m: round(float((lens <= m).mean()), 4) for m in CANDIDATES},
        "train_distinct_chars": len(set("".join(parts["train"]["url"]))),
        "vocab_chars": len(tok.char_to_id),
        "embedding_rows(vocab_size)": tok.vocab_size,
        "top_chars": list(tok.char_to_id)[:20],
    }
    for n, df in parts.items():
        x = tok.encode(df["url"])
        nonpad = (x != 0).sum()
        L = df["url"].str.len()
        rep[n] = {
            "rows": len(df),
            "truncated_share": round(float((L > max_len).mean()), 4),
            "unk_share_of_chars": round(float((x == UNK_ID).sum() / nonpad), 6),
            "rows_with_unk": int((x == UNK_ID).any(axis=1).sum()),
        }
    out = Path("models") / variant
    out.mkdir(parents=True, exist_ok=True)
    tok.to_json(out / "tokenizer.json")
    Path(f"experiments/02_tokenizer_{variant}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "canon_aug")
