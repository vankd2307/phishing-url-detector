"""Tokenizer mức ký tự cho CNN.

- Chỉ số 0 = PAD (đệm), 1 = UNK (ký tự lạ); ký tự thật bắt đầu từ 2, xếp theo tần suất giảm dần
  trong tập TRAIN (cùng tần suất thì xếp theo mã Unicode để kết quả luôn giống nhau).
- Ký tự xuất hiện ít hơn min_freq lần trong train được coi là UNK. Nhờ vậy vector UNK cũng
  được học trong lúc huấn luyện, thay vì để ngẫu nhiên.
- URL dài hơn max_len bị cắt phần đuôi (giữ phần đầu chứa tên miền); URL ngắn hơn được đệm 0 ở cuối.
- Lưu/nạp bằng JSON (không dùng pickle) để backend dùng đúng ánh xạ.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np

PAD_ID, UNK_ID = 0, 1


class CharTokenizer:
    def __init__(self, char_to_id: dict[str, int], max_len: int, min_freq: int):
        self.char_to_id = char_to_id
        self.max_len = max_len
        self.min_freq = min_freq

    @property
    def vocab_size(self) -> int:
        """Số dòng của ma trận Embedding = số ký tự + PAD + UNK."""
        return len(self.char_to_id) + 2

    @classmethod
    def fit(cls, urls: Iterable[str], max_len: int, min_freq: int = 5) -> "CharTokenizer":
        cnt = Counter()
        for u in urls:
            cnt.update(u)
        kept = sorted((c for c, n in cnt.items() if n >= min_freq), key=lambda c: (-cnt[c], ord(c)))
        return cls({c: i + 2 for i, c in enumerate(kept)}, max_len, min_freq)

    def encode(self, urls: Iterable[str]) -> np.ndarray:
        urls = list(urls)
        out = np.zeros((len(urls), self.max_len), dtype=np.int32)
        get = self.char_to_id.get
        for r, u in enumerate(urls):
            ids = [get(ch, UNK_ID) for ch in u[: self.max_len]]
            out[r, : len(ids)] = ids
        return out

    def to_json(self, path: str | Path) -> None:
        data = {
            "type": "char",
            "pad_id": PAD_ID,
            "unk_id": UNK_ID,
            "max_len": self.max_len,
            "min_freq": self.min_freq,
            "vocab_size": self.vocab_size,
            "char_to_id": self.char_to_id,
        }
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> "CharTokenizer":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls({k: int(v) for k, v in d["char_to_id"].items()}, int(d["max_len"]), int(d["min_freq"]))


def choose_max_len(lengths: np.ndarray, candidates=(128, 200, 256, 300, 384), coverage=0.99) -> int:
    """Chọn ứng viên nhỏ nhất giữ trọn ít nhất `coverage` URL của tập train."""
    for m in candidates:
        if (lengths <= m).mean() >= coverage:
            return m
    return candidates[-1]
