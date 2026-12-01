"""Quyết định ba mức từ điểm phishing p của mô hình kết hợp (cơ chế hai ngưỡng).

    p <  t_low            -> "benign"      (An toàn)
    t_low <= p < t_high   -> "suspicious"  (Nghi ngờ, vùng xám)
    p >= t_high           -> "phishing"    (Rất có thể là phishing)

Cách chọn hai ngưỡng (chỉ dùng tập Validation):
  Ràng buộc 1: trong các URL benign, tỉ lệ bị kết luận "phishing" (FPR của mức đỏ) không quá max_fpr.
  Ràng buộc 2: trong các URL phishing, tỉ lệ bị kết luận "benign" (tỉ lệ bỏ sót của mức xanh)
               không quá max_fnr.
  Mục tiêu: vùng xám nhỏ nhất (ít URL phải kết luận "nghi ngờ" nhất).

Vì FPR của mức đỏ chỉ giảm khi tăng t_high và tỉ lệ bỏ sót của mức xanh chỉ tăng khi tăng t_low,
lời giải tối ưu là t_high nhỏ nhất thỏa ràng buộc 1 và t_low lớn nhất thỏa ràng buộc 2. Đây là
dạng bài toán phân loại có lựa chọn từ chối (classification with reject option) với hai ràng
buộc lỗi đặt trước.

Ngưỡng tối ưu lưu với 4 chữ số thập phân và được làm tròn theo hướng an toàn: t_high làm tròn
LÊN, t_low làm tròn XUỐNG, nên hai ràng buộc vẫn đúng với giá trị đã làm tròn.

Ngưỡng vận hành có thể được làm tròn thêm cho dễ đọc (round_thresholds, làm tròn gần nhất, ví dụ
0,346 -> 0,35). Cách làm tròn này KHÔNG giữ ràng buộc: t_low tăng thì tỉ lệ bỏ sót của mức xanh
tăng theo. Script chọn ngưỡng tính lại mọi chỉ số với đúng giá trị vận hành và ghi rõ ràng buộc nào
còn thỏa trên tập Validation.
"""
from __future__ import annotations

import math
from decimal import ROUND_HALF_UP, Decimal

import numpy as np

STATES = ("benign", "suspicious", "phishing")
DECIMALS = 4


def decide(p: float, t_low: float, t_high: float) -> str:
    if p >= t_high:
        return "phishing"
    if p >= t_low:
        return "suspicious"
    return "benign"


def decide_array(p, t_low: float, t_high: float) -> np.ndarray:
    """Mã trạng thái: 0 = benign, 1 = suspicious, 2 = phishing."""
    p = np.asarray(p, dtype=float)
    return np.where(p >= t_high, 2, np.where(p >= t_low, 1, 0))


def check_thresholds(t_low: float, t_high: float) -> None:
    if not (0.0 < t_low <= t_high < 1.0):
        raise ValueError(f"Cần 0 < t_low ≤ t_high < 1, nhận t_low={t_low}, t_high={t_high}")


def select_two_thresholds(y_true, prob, max_fpr: float, max_fnr: float,
                          decimals: int = DECIMALS) -> tuple[float, float]:
    """Hai ngưỡng tối ưu theo quy tắc ở đầu tệp. CHỈ gọi trên tập validation."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob, dtype=float)
    if not (0 <= max_fpr < 1 and 0 <= max_fnr < 1):
        raise ValueError("max_fpr, max_fnr phải nằm trong [0, 1)")
    neg = np.sort(p[y == 0])
    pos = np.sort(p[y == 1])
    if len(neg) == 0 or len(pos) == 0:
        raise ValueError("Cần cả hai lớp trong dữ liệu chọn ngưỡng")
    scale = 10 ** decimals

    # t_high: số URL benign có p >= t_high không vượt k = floor(max_fpr * N).
    # Ngưỡng nhỏ nhất làm được việc đó nằm ngay trên điểm benign lớn thứ (k + 1).
    k = int(math.floor(max_fpr * len(neg) + 1e-9))
    t_high = math.floor(neg[len(neg) - k - 1] * scale) / scale + 1 / scale   # làm tròn lên, luôn > điểm đó
    # t_low: số URL phishing có p < t_low không vượt j = floor(max_fnr * P).
    # Ngưỡng lớn nhất làm được việc đó là điểm phishing nhỏ thứ (j + 1).
    j = int(math.floor(max_fnr * len(pos) + 1e-9))
    t_low = math.floor(pos[j] * scale) / scale                               # làm tròn xuống
    t_high, t_low = round(t_high, decimals), round(t_low, decimals)
    # Phòng sai số dấu phẩy động khi làm tròn: kiểm tra lại đúng hai ràng buộc
    while (neg >= t_high).sum() > k:
        t_high = round(t_high + 1 / scale, decimals)
    while (pos < t_low).sum() > j:
        t_low = round(t_low - 1 / scale, decimals)
    if t_low >= t_high:   # hai ràng buộc thỏa được bằng một ngưỡng: không cần vùng xám
        t_low = t_high
    t_low = max(t_low, 1 / scale)
    t_high = min(t_high, 1 - 1 / scale)
    check_thresholds(t_low, t_high)
    return t_low, t_high


def three_state_metrics(y_true, prob, t_low: float, t_high: float) -> dict:
    """Ma trận 2 × 3 (nhãn thật × mức kết luận) và các tỉ lệ dùng trong báo cáo."""
    y = np.asarray(y_true).astype(int)
    s = decide_array(prob, t_low, t_high)
    n_b, n_p = int((y == 0).sum()), int((y == 1).sum())
    counts = {
        "benign": {st: int(((y == 0) & (s == i)).sum()) for i, st in enumerate(STATES)},
        "phishing": {st: int(((y == 1) & (s == i)).sum()) for i, st in enumerate(STATES)},
    }
    cb, cp = counts["benign"], counts["phishing"]

    def ratio(a, b):
        return a / b if b else 0.0

    n_red, n_gray, n_green = cb["phishing"] + cp["phishing"], cb["suspicious"] + cp["suspicious"], \
        cb["benign"] + cp["benign"]
    return {
        "t_low": t_low, "t_high": t_high,
        "n": int(len(y)), "n_benign": n_b, "n_phishing": n_p,
        "counts": counts,
        # Mức đỏ
        "fpr_red": ratio(cb["phishing"], n_b),               # URL benign bị kết luận phishing
        "recall_red": ratio(cp["phishing"], n_p),            # URL phishing được kết luận phishing
        "precision_red": ratio(cp["phishing"], n_red),       # trong các lần báo đỏ, tỉ lệ đúng
        # Mức xanh
        "fnr_green": ratio(cp["benign"], n_p),               # URL phishing bị kết luận an toàn
        "npv_green": ratio(cb["benign"], n_green),           # trong các lần báo xanh, tỉ lệ đúng
        "benign_green": ratio(cb["benign"], n_b),            # URL benign được kết luận an toàn
        # Vùng xám
        "gray_share": ratio(n_gray, len(y)),
        "benign_gray": ratio(cb["suspicious"], n_b),
        "phishing_gray": ratio(cp["suspicious"], n_p),
        "phishing_share_in_gray": ratio(cp["suspicious"], n_gray),
        # Gộp "nghi ngờ" với "phishing" thành một cảnh báo chung
        "benign_warned": ratio(cb["suspicious"] + cb["phishing"], n_b),
        "phishing_warned": ratio(cp["suspicious"] + cp["phishing"], n_p),
    }


def round_thresholds(t_low: float, t_high: float, decimals: int) -> tuple[float, float]:
    """Làm tròn gần nhất (nửa lên) tới `decimals` chữ số, ví dụ (0.346, 0.846) -> (0.35, 0.85)."""
    q = Decimal(1).scaleb(-decimals)
    lo = float(Decimal(repr(t_low)).quantize(q, rounding=ROUND_HALF_UP))
    hi = float(Decimal(repr(t_high)).quantize(q, rounding=ROUND_HALF_UP))
    lo = min(lo, hi)
    check_thresholds(lo, hi)
    return lo, hi


def round_three_state(d: dict, nd: int = 4) -> dict:
    return {k: (round(v, nd) if isinstance(v, float) and k not in ("t_low", "t_high") else v)
            for k, v in d.items()}
