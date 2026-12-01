"""Các cấu hình đầu vào (variant) và phép thử độ bền, dùng chung cho baseline và CNN.

raw        : URL sau normalize_url (đối chứng, so sánh với các nghiên cứu khác)
noscheme   : bỏ http(s):// ở mọi tập (thử nghiệm, đã thay bằng canon)
canon      : canonicalize_for_model ở mọi tập
canon_aug  : canon + thêm mẫu trang chủ benign vào TRAIN (CẤU HÌNH CHÍNH, chốt 2026-11-05)
"""
from __future__ import annotations

import pandas as pd

from src.data.normalize import _HAS_SCHEME, _WWW

VARIANTS = ("raw", "noscheme", "canon", "canon_aug")


def strip_scheme(urls: pd.Series) -> pd.Series:
    return urls.str.replace(_HAS_SCHEME, "", n=1, regex=True)


def canon(urls: pd.Series) -> pd.Series:
    """Bản vector hóa của normalize.canonicalize_for_model (test kiểm tra hai bản cho cùng kết quả)."""
    return strip_scheme(urls).str.replace(_WWW, "", n=1, regex=True)


def add_https(urls: pd.Series) -> pd.Series:
    """Mô phỏng người dùng thật: URL nào chưa có giao thức thì thêm https://."""
    return urls.where(urls.str.match(_HAS_SCHEME), "https://" + urls)


def transform(variant: str):
    return {"raw": lambda x: x, "noscheme": strip_scheme, "canon": canon, "canon_aug": canon}[variant]


def benign_homepages(train: pd.DataFrame) -> pd.DataFrame:
    """Một mẫu trang chủ (chỉ tên miền) cho mỗi tên miền TRAIN mà mọi URL đều benign.

    Giả định: trang chủ của một tên miền chỉ có URL benign trong dữ liệu là benign.
    Bỏ các khóa nhóm không phải tên miền (__nohost__) và địa chỉ IP / TLD dạng số.
    """
    g = train.groupby("domain")["label"].max()
    d = [x for x in g[g == 0].index if not x.startswith("__nohost__") and x[-1].isalpha()]
    return pd.DataFrame({"url": d, "label": 0, "domain": d})


def train_frame(train: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Tập train đã áp dụng cấu hình (gồm tăng cường nếu là canon_aug)."""
    if variant == "canon_aug":
        train = pd.concat([train, benign_homepages(train)], ignore_index=True)
    return train.assign(url=transform(variant)(train["url"]))


def homepage_forms(test: pd.DataFrame) -> dict[str, pd.Series]:
    """Phép thử trang chủ: tên miền trong TEST mà mọi URL đều benign, viết dưới 3 dạng."""
    g = test.groupby("domain")["label"].max()
    doms = pd.Series(sorted(d for d in g[g == 0].index if not d.startswith("__nohost__") and d[-1].isalpha()))
    return {"domain": doms, "www.domain": "www." + doms, "https://www.domain/": "https://www." + doms + "/"}
