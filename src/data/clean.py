"""Làm sạch dữ liệu và gán nhãn theo phương án A (benign = 0, phishing = 1).

Thứ tự: kiểm tra cột -> bỏ dòng thiếu -> chuẩn hóa -> bỏ URL không hợp lệ
-> bỏ URL mâu thuẫn nhãn (xét trên cả 4 nhãn gốc) -> giữ benign/phishing
-> bỏ trùng -> gán nhãn số và khóa nhóm tên miền.
"""
from __future__ import annotations

import pandas as pd

from src.data.normalize import group_key, normalize_url, validate_url

EXPECTED_LABELS = {"benign", "defacement", "phishing", "malware"}
LABEL_MAP_A = {"benign": 0, "phishing": 1}
MALICIOUS = {"defacement", "phishing", "malware"}


def clean_option_a(df: pd.DataFrame, url_col: str = "url", label_col: str = "type"):
    """Trả về (DataFrame sạch với cột url, label, domain; dict thống kê từng bước)."""
    stats: dict = {}
    missing_cols = {url_col, label_col} - set(df.columns)
    if missing_cols:
        raise ValueError(f"Thiếu cột {missing_cols}; các cột hiện có: {list(df.columns)}")

    d = df[[url_col, label_col]].rename(columns={url_col: "url", label_col: "type"}).copy()
    stats["0_raw_rows"] = len(d)
    stats["0_raw_label_counts"] = d["type"].value_counts(dropna=False).to_dict()
    d["type"] = d["type"].astype("string").str.strip().str.lower()
    unexpected = set(d["type"].dropna().unique()) - EXPECTED_LABELS
    if unexpected:
        raise ValueError(f"Nhãn lạ ngoài 4 nhãn gốc: {unexpected}")

    n = len(d)
    d = d.dropna(subset=["url", "type"])
    stats["1_dropped_missing"] = n - len(d)

    d["url"] = d["url"].map(normalize_url)
    err = d["url"].map(validate_url)
    stats["2_dropped_invalid"] = err.value_counts().to_dict()
    d = d[err.isna()]

    # URL mâu thuẫn: cùng một URL vừa là benign vừa mang nhãn độc hại.
    # (phishing + malware/defacement không coi là mâu thuẫn với phương án A:
    #  dòng phishing vẫn đúng là độc hại nên được giữ.)
    label_sets = d.groupby("url")["type"].agg(lambda x: frozenset(x))
    conflict = label_sets[label_sets.map(lambda s: "benign" in s and bool(s & MALICIOUS))]
    stats["3_conflict_unique_urls"] = int(len(conflict))
    stats["3_conflict_combos"] = (
        conflict.map(lambda s: " + ".join(sorted(s))).value_counts().to_dict()
    )
    n = len(d)
    d = d[~d["url"].isin(conflict.index)]
    stats["3_dropped_conflict_rows"] = n - len(d)
    stats["3_phishing_with_other_malicious_label"] = int(
        label_sets.map(lambda s: "phishing" in s and len(s & {"malware", "defacement"}) > 0).sum()
    )

    d = d[d["type"].isin(LABEL_MAP_A)]
    stats["4_option_a_rows_before_dedup"] = len(d)
    stats["4_option_a_counts_before_dedup"] = d["type"].value_counts().to_dict()

    n = len(d)
    d = d.drop_duplicates(subset=["url"], keep="first")
    stats["5_dropped_duplicates"] = n - len(d)

    d["label"] = d["type"].map(LABEL_MAP_A).astype("int8")
    d["domain"] = d["url"].map(group_key)
    d = d[["url", "label", "domain"]].reset_index(drop=True)

    stats["6_final_rows"] = len(d)
    stats["6_final_counts"] = {
        "benign(0)": int((d["label"] == 0).sum()),
        "phishing(1)": int((d["label"] == 1).sum()),
    }
    stats["6_final_ratio_benign_per_phishing"] = round(
        stats["6_final_counts"]["benign(0)"] / max(1, stats["6_final_counts"]["phishing(1)"]), 3
    )
    return d, stats
