"""Kết hợp CNN và TF-IDF bằng trung bình có trọng số xác suất (quyết định 2026-11-10).

    p = w × p_CNN + (1 − w) × p_TFIDF,   0 ≤ w ≤ 1

Hai mô hình nhận CÙNG một chuỗi URL đã chuẩn hóa (normalize_url rồi canonicalize_for_model).
"""
from __future__ import annotations

import numpy as np


def combine(p_cnn, p_tfidf, w: float) -> np.ndarray:
    if not 0.0 <= w <= 1.0:
        raise ValueError(f"w phải nằm trong [0, 1], nhận {w}")
    a, b = np.asarray(p_cnn, dtype=np.float64), np.asarray(p_tfidf, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Hai mô hình trả về số dự đoán khác nhau: {a.shape} và {b.shape}")
    return w * a + (1.0 - w) * b


class EnsemblePredictor:
    """cnn, tfidf: đối tượng có phương thức predict_proba(urls) -> mảng xác suất."""

    def __init__(self, cnn, tfidf, w: float):
        combine([0.0], [0.0], w)  # kiểm tra w hợp lệ ngay khi khởi tạo
        self.cnn, self.tfidf, self.w = cnn, tfidf, w

    def predict_components(self, urls) -> dict[str, np.ndarray]:
        urls = list(urls)
        pc = self.cnn.predict_proba(urls)
        pt = self.tfidf.predict_proba(urls)
        return {"cnn": pc, "tfidf": pt, "ensemble": combine(pc, pt, self.w)}

    def predict_proba(self, urls) -> np.ndarray:
        return self.predict_components(urls)["ensemble"]
