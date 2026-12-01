"""Chia train/val/test 80/10/10 theo nhóm tên miền, giữ tỉ lệ lớp (stratified group split).

Một tên miền chỉ nằm trong đúng một tập, để kết quả trên Test đo được khả năng
tổng quát hóa với tên miền chưa gặp thay vì khả năng "nhớ" tên miền.
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42


def _take_one_fold(df: pd.DataFrame, n_splits: int, seed: int):
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rest_idx, hold_idx = next(sgkf.split(df, df["label"], groups=df["domain"]))
    return df.iloc[rest_idx], df.iloc[hold_idx]


def stratified_group_split(df: pd.DataFrame, seed: int = SEED):
    """Test = 1/10 tổng; Val = 1/9 phần còn lại (= 1/10 tổng); Train = phần còn lại."""
    trainval, test = _take_one_fold(df, n_splits=10, seed=seed)
    train, val = _take_one_fold(trainval, n_splits=9, seed=seed)
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def split_report(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, top_k: int = 15):
    parts = {"train": train, "val": val, "test": test}
    total = sum(len(p) for p in parts.values())
    rep: dict = {"splits": {}}
    for name, p in parts.items():
        n1 = int(p["label"].sum())
        rep["splits"][name] = {
            "rows": len(p),
            "share_of_total": round(len(p) / total, 4),
            "benign": len(p) - n1,
            "phishing": n1,
            "phishing_rate": round(n1 / max(1, len(p)), 4),
            "domains": int(p["domain"].nunique()),
        }
    doms = {k: set(v["domain"]) for k, v in parts.items()}
    rep["domain_overlap"] = {
        "train&val": len(doms["train"] & doms["val"]),
        "train&test": len(doms["train"] & doms["test"]),
        "val&test": len(doms["val"] & doms["test"]),
    }
    allp = pd.concat([p.assign(split=k) for k, p in parts.items()])
    top = (
        allp.groupby("domain")
        .agg(rows=("label", "size"), phishing=("label", "sum"), split=("split", "first"))
        .sort_values("rows", ascending=False)
        .head(top_k)
    )
    top["share_of_total"] = (top["rows"] / total).round(4)
    rep["top_domains"] = top.reset_index().to_dict(orient="records")
    rep["n_domains_total"] = int(allp["domain"].nunique())
    return rep
