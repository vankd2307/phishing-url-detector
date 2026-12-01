"""Huấn luyện và đánh giá các mô hình cơ sở (baseline).

    python -m scripts.run_baselines                 # chạy cả 3
    python -m scripts.run_baselines tfidf_lr        # chạy 1 mô hình
    python -m scripts.run_baselines --noscheme      # bỏ http(s):// ở mọi tập
    python -m scripts.run_baselines --canon         # bỏ http(s):// và www.
    python -m scripts.run_baselines --canon_aug     # canon + thêm mẫu trang chủ benign vào train

Mô hình:
  lr_feat   : Logistic Regression trên 29 đặc trưng thủ công (chuẩn hóa StandardScaler)
  rf_feat   : Random Forest trên 29 đặc trưng thủ công
  tfidf_lr  : TF-IDF n-gram ký tự (1-5, băm 2^20 chiều) + Logistic Regression

Quy trình đánh giá (giống hệt cho CNN sau này):
  - Huấn luyện trên train; chọn ngưỡng theo F1 lớn nhất trên val; báo cáo trên test ở
    ngưỡng 0,5 và ngưỡng đã chọn.
  - Thử độ bền (src/training/evaluate.py): bỏ http(s)://, thêm https://, trang chủ benign.
Đầu ra: experiments/runs/baseline_<tên>/{metrics.json, preds_test.npy}
"""
import json
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.variants import train_frame
from src.features.handcrafted import FEATURE_NAMES, extract_features
from src.inference.tfidf_model import TfidfLRModel
from src.training.evaluate import evaluation_inputs, evaluation_report, print_summary

SEED = 42
RUNS = Path("experiments/runs")
FEAT_CACHE = Path("data/processed/features")


def load(name):
    return pd.read_csv(f"data/processed/{name}.csv", dtype={"url": str}, keep_default_na=False)


def features(name: str, urls: pd.Series) -> np.ndarray:
    FEAT_CACHE.mkdir(parents=True, exist_ok=True)
    p = FEAT_CACHE / (re.sub(r"[^A-Za-z0-9_.-]+", "_", name) + ".npy")
    if p.exists():
        return np.load(p)
    x = extract_features(urls).to_numpy()
    np.save(p, x)
    return x


def build(name: str):
    if name == "lr_feat":
        cfg = {"features": "29 handcrafted", "scaler": "StandardScaler", "C": 1.0,
               "class_weight": "balanced", "max_iter": 2000}
        model = make_pipeline(StandardScaler(), LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=2000, random_state=SEED))
        return model, cfg, "feat"
    if name == "rf_feat":
        cfg = {"features": "29 handcrafted", "n_estimators": 200, "min_samples_leaf": 2,
               "class_weight": "balanced", "max_features": "sqrt"}
        model = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced",
                                       max_features="sqrt", n_jobs=-1, random_state=SEED)
        return model, cfg, "feat"
    if name == "tfidf_lr":
        cfg = {"analyzer": "char", "ngram_range": [1, 5], "lowercase": False,
               "hashing_n_features": 2 ** 20, "tfidf": "sublinear_tf=True, l2",
               "C": 1.0, "solver": "liblinear", "class_weight": "balanced"}
        model = make_pipeline(
            HashingVectorizer(analyzer="char", ngram_range=(1, 5), lowercase=False,
                              n_features=2 ** 20, alternate_sign=False, norm=None, dtype=np.float32),
            TfidfTransformer(sublinear_tf=True),
            LogisticRegression(C=1.0, solver="liblinear", class_weight="balanced",
                               max_iter=1000, random_state=SEED),
        )
        return model, cfg, "text"
    raise ValueError(name)


def run(name: str, data: dict, variant: str = "raw") -> dict:
    """variant: raw | noscheme | canon | canon_aug (xem src/data/variants.py)."""
    model, cfg, kind = build(name)
    cfg = {**cfg, "input_variant": variant}
    va, te = data["val"], data["test"]
    tr = train_frame(data["train"], variant)
    if variant == "canon_aug":
        cfg["augmented_benign_homepages"] = len(tr) - len(data["train"])
    U = {"train": tr["url"], **evaluation_inputs(va, te, variant)}

    if kind == "feat":
        X = {k: features(f"{k}_{variant}", v) for k, v in U.items()}
    else:
        X = U

    t0 = time.time()
    model.fit(X["train"], tr["label"])
    fit_s = time.time() - t0
    t0 = time.time()
    P = {k: model.predict_proba(X[k])[:, 1] for k in U if k != "train"}
    pred_s = time.time() - t0

    res = {
        "model": name,
        "config": cfg,
        "seed": SEED,
        "env": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                "machine": platform.platform()},
        "fit_seconds": round(fit_s, 1),
        "predict_seconds_val+3_test_versions": round(pred_s, 1),
        **evaluation_report(P, va, te),
    }
    if name == "rf_feat":
        imp = sorted(zip(FEATURE_NAMES, model.feature_importances_), key=lambda x: -x[1])
        res["feature_importance"] = {k: round(float(v), 4) for k, v in imp}
    if name == "lr_feat":
        coef = model[-1].coef_[0]
        res["standardized_coefficients"] = {
            k: round(float(v), 4) for k, v in sorted(zip(FEATURE_NAMES, coef), key=lambda x: -abs(x[1]))}

    out = RUNS / (f"baseline_{name}" + ("" if variant == "raw" else f"_{variant}"))
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "preds_test.npy", P["test"].astype(np.float32))
    np.save(out / "preds_val.npy", P["val"].astype(np.float32))
    if name == "tfidf_lr":
        # Lưu mô hình dạng json + npz (không pickle) để dùng trong mô hình kết hợp và backend
        TfidfLRModel.from_pipeline(model).save(out / "tfidf_model")
        reloaded = TfidfLRModel.load(out / "tfidf_model").predict_proba(X["val"])
        max_diff = float(np.max(np.abs(reloaded - P["val"])))
        assert max_diff < 1e-9, f"Mô hình TF-IDF nạp lại cho kết quả khác ({max_diff})"
        res["saved_model"] = {"dir": str(out / "tfidf_model"), "reload_max_abs_diff_val": max_diff}
    (out / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def main(names, variant="raw"):
    data = {k: load(k) for k in ("train", "val", "test")}
    for n in names:
        t0 = time.time()
        r = run(n, data, variant)
        print_summary(f"{n} [{variant}] ({time.time() - t0:.0f}s)", r)


if __name__ == "__main__":
    args = sys.argv[1:]
    var = next((a[2:] for a in args if a.startswith("--")), "raw")
    names = [a for a in args if not a.startswith("--")] or ["lr_feat", "rf_feat", "tfidf_lr"]
    main(names, var)
