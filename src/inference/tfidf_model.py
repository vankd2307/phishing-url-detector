"""Mô hình TF-IDF n-gram ký tự + Logistic Regression, lưu và nạp KHÔNG dùng pickle.

Lý do không dùng pickle/joblib: nạp một tệp pickle có thể thực thi mã tùy ý, và tệp phụ thuộc
phiên bản scikit-learn. Ở đây mô hình được lưu thành:
  tfidf_config.json : tham số HashingVectorizer, TF-IDF, intercept
  tfidf_arrays.npz  : vector idf (float32) và vector hệ số LR (float64), mỗi vector 2^20 phần tử

Cách tính xác suất (giống hệt scikit-learn 1.9, kiểm chứng bằng tests/test_tfidf_model.py):
  1. x = đếm n-gram ký tự bằng HashingVectorizer (không có trạng thái, chỉ cần tham số)
  2. TF-IDF: mỗi giá trị đếm c -> (ln(c) + 1) × idf[cột]; rồi chuẩn hóa L2 theo từng URL
  3. z = tổng (x_j × w_j) + b ;  xác suất phishing = 1 / (1 + e^(−z))
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize

FORMAT_VERSION = 1


class TfidfLRModel:
    def __init__(self, hv_params: dict, sublinear_tf: bool, norm: str | None, idf: np.ndarray,
                 coef: np.ndarray, intercept: float):
        self.hv_params = hv_params
        self.sublinear_tf = sublinear_tf
        self.norm = norm
        self.idf = np.asarray(idf)
        self.coef = np.asarray(coef, dtype=np.float64).ravel()
        self.intercept = float(intercept)
        p = dict(hv_params)
        p["ngram_range"] = tuple(p["ngram_range"])
        p["dtype"] = np.dtype(p["dtype"]).type
        self._hv = HashingVectorizer(**p)

    # ---------- tạo từ pipeline scikit-learn đã huấn luyện ----------
    @classmethod
    def from_pipeline(cls, pipeline) -> "TfidfLRModel":
        hv, tfidf, lr = pipeline[0], pipeline[1], pipeline[-1]
        if not isinstance(hv, HashingVectorizer):
            raise TypeError("Bước đầu của pipeline phải là HashingVectorizer")
        if lr.coef_.shape[0] != 1:
            raise ValueError("Chỉ hỗ trợ phân loại nhị phân")
        keys = ("analyzer", "ngram_range", "lowercase", "n_features", "alternate_sign", "norm", "dtype")
        hv_params = {k: getattr(hv, k) for k in keys}
        hv_params["ngram_range"] = list(hv_params["ngram_range"])
        hv_params["dtype"] = np.dtype(hv_params["dtype"]).name
        return cls(hv_params, bool(tfidf.sublinear_tf), tfidf.norm, tfidf.idf_, lr.coef_, lr.intercept_[0])

    # ---------- dự đoán ----------
    def transform(self, urls):
        X = self._hv.transform(list(urls)).tocsr()
        if self.sublinear_tf:
            np.log(X.data, X.data)
            X.data += 1.0
        X.data *= self.idf[X.indices]
        if self.norm is not None:
            X = normalize(X, norm=self.norm, copy=False)
        return X

    def predict_proba(self, urls) -> np.ndarray:
        """Xác suất phishing cho mỗi URL (đã chuẩn hóa theo cấu hình)."""
        z = self.transform(urls) @ self.coef + self.intercept
        return expit(np.asarray(z).ravel())

    # ---------- lưu / nạp ----------
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        (d / "tfidf_config.json").write_text(json.dumps({
            "format_version": FORMAT_VERSION,
            "hashing_vectorizer": self.hv_params,
            "sublinear_tf": self.sublinear_tf,
            "norm": self.norm,
            "intercept": self.intercept,
            "idf_dtype": self.idf.dtype.name,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        np.savez_compressed(d / "tfidf_arrays.npz", idf=self.idf, coef=self.coef)

    @classmethod
    def load(cls, directory: str | Path) -> "TfidfLRModel":
        d = Path(directory)
        cfg = json.loads((d / "tfidf_config.json").read_text(encoding="utf-8"))
        if cfg.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"Không hỗ trợ format_version {cfg.get('format_version')}")
        with np.load(d / "tfidf_arrays.npz", allow_pickle=False) as arr:
            idf, coef = arr["idf"], arr["coef"]
        n = cfg["hashing_vectorizer"]["n_features"]
        if idf.shape != (n,) or coef.shape != (n,):
            raise ValueError("Kích thước idf/coef không khớp n_features")
        return cls(cfg["hashing_vectorizer"], cfg["sublinear_tf"], cfg["norm"], idf, coef, cfg["intercept"])
