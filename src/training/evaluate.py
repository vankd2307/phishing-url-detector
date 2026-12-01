"""Quy trình đánh giá dùng chung cho baseline và CNN.

1. Chọn ngưỡng theo F1 lớn nhất trên Val.
2. Báo cáo trên Test ở ngưỡng 0,5 và ngưỡng đã chọn.
3. Phép thử độ bền: (a) bỏ http(s):// khỏi URL Test; (b) thêm https:// vào URL Test chưa có giao thức;
   (c) trang chủ benign dưới 3 dạng viết.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.normalize import _HAS_SCHEME
from src.data.variants import add_https, homepage_forms, strip_scheme, transform
from src.training.metrics import best_f1_threshold, compute_metrics, round_metrics


def evaluation_inputs(val: pd.DataFrame, test: pd.DataFrame, variant: str) -> dict[str, pd.Series]:
    """Mọi chuỗi URL cần dự đoán, đã áp dụng biến đổi của cấu hình."""
    T = transform(variant)
    U = {
        "val": T(val["url"]),
        "test": T(test["url"]),
        "test_noscheme": T(strip_scheme(test["url"])),
        "test_https": T(add_https(test["url"])),
    }
    for f, v in homepage_forms(test).items():
        U[f"home::{f}"] = T(v)
    return U


def evaluation_report(P: dict[str, np.ndarray], val: pd.DataFrame, test: pd.DataFrame) -> dict:
    """P: xác suất phishing cho từng khóa của evaluation_inputs."""
    thr = best_f1_threshold(val["label"], P["val"])
    yv, yt = val["label"].to_numpy(), test["label"].to_numpy()
    has_scheme = test["url"].str.match(_HAS_SCHEME).to_numpy()
    forms = [k.split("::", 1)[1] for k in P if k.startswith("home::")]
    return {
        "threshold_selected_on_val": round(thr, 4),
        "val@0.5": round_metrics(compute_metrics(yv, P["val"], 0.5)),
        "val@thr": round_metrics(compute_metrics(yv, P["val"], thr)),
        "test@0.5": round_metrics(compute_metrics(yt, P["test"], 0.5)),
        "test@thr": round_metrics(compute_metrics(yt, P["test"], thr)),
        "scheme_robustness": {
            "test_rows_with_scheme": int(has_scheme.sum()),
            "subset_with_scheme@thr_original": round_metrics(
                compute_metrics(yt[has_scheme], P["test"][has_scheme], thr)),
            "subset_with_scheme@thr_scheme_removed": round_metrics(
                compute_metrics(yt[has_scheme], P["test_noscheme"][has_scheme], thr)),
            "full_test@thr_scheme_removed": round_metrics(compute_metrics(yt, P["test_noscheme"], thr)),
            "full_test@thr_https_added_if_missing": round_metrics(compute_metrics(yt, P["test_https"], thr)),
        },
        "benign_homepage_test": {
            "n_domains": int(len(P[f"home::{forms[0]}"])) if forms else 0,
            "flagged_as_phishing@thr": {f: round(float((P[f"home::{f}"] >= thr).mean()), 4) for f in forms},
        },
    }


def print_summary(title: str, r: dict) -> None:
    print(f"== {title} thr={r['threshold_selected_on_val']}")
    for k in ("val@thr", "test@0.5", "test@thr"):
        m = r[k]
        print(f"  {k:9s} acc={m['accuracy']} P={m['precision']} R={m['recall']} F1={m['f1']} "
              f"FPR={m['fpr']} ROC={m['roc_auc']} PR={m['pr_auc']}")
    s = r["scheme_robustness"]
    h = s["full_test@thr_https_added_if_missing"]
    print(f"  test with https:// added: P={h['precision']} R={h['recall']} F1={h['f1']} FPR={h['fpr']}")
    print(f"  benign homepages flagged: {r['benign_homepage_test']}", flush=True)
