"""Chẩn đoán test_backend_ensemble_matches_evaluated_predictions: tìm nguồn sai khác giữa xác suất
backend (dự đoán từng URL) và preds_test.npy (dự đoán theo lô lúc đánh giá).

    python scripts/diag_backend_cnn.py            # cấu hình mặc định của TensorFlow
    python scripts/diag_backend_cnn.py notf32     # tắt TensorFloat-32 (TF32) trên GPU

Ghi kết quả vào experiments/diag_backend_cnn_<chế độ>.json.
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODE = sys.argv[1] if len(sys.argv) > 1 else "default"
N = 300

import tensorflow as tf  # noqa: E402

if MODE == "notf32":
    tf.config.experimental.enable_tensor_float_32_execution(False)

from backend.app.model_service import ModelService  # noqa: E402
from backend.app.url_check import InvalidURL, prepare_url  # noqa: E402


def maxdiff(a, b):
    return float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))


out = {"mode": MODE, "tensorflow": tf.__version__,
       "gpus": [d.name for d in tf.config.list_physical_devices("GPU")],
       "tf32_enabled": bool(tf.config.experimental.tensor_float_32_execution_enabled())}
try:
    model_dir = ROOT / "models/canon_aug"
    ens = json.loads((model_dir / "ensemble.json").read_text())
    test = pd.read_csv(ROOT / "data/processed/test.csv")
    idx, inputs = [], []
    for i, u in enumerate(test["url"]):
        try:
            inputs.append(prepare_url(u).model_input)
            idx.append(i)
        except InvalidURL:
            continue
        if len(idx) == N:
            break
    idx = np.array(idx)

    ref_ens = np.load(ROOT / ens["source_run"] / "preds_test.npy")[idx]
    ref_cnn = np.load(ROOT / "experiments/runs" / ens["cnn_run"] / "preds_test.npy")[idx]
    ref_tf = np.load(ROOT / "experiments/runs" / ens["tfidf_run"] / "preds_test.npy")[idx]

    svc = ModelService.load(model_dir, "ensemble")
    single = [svc.predict(u) for u in inputs]                       # đường của backend: từng URL
    p_single = np.array([p.probability for p in single])
    c_single = np.array([p.components["cnn"] for p in single])
    t_single = np.array([p.components["tfidf"] for p in single])
    c_batch = np.asarray(svc.cnn.predict_proba(inputs))            # 300 URL: model.predict, batch 512

    from src.inference.decision import decide
    lo, hi = svc.t_low, svc.t_high
    flips = [(int(i), float(r), float(p)) for i, r, p in zip(idx, ref_ens, p_single)
             if decide(p, lo, hi) != decide(r, lo, hi)]
    out.update({
        "n": int(len(idx)), "t_low": lo, "t_high": hi,
        "maxdiff_ensemble_single_vs_ref": maxdiff(p_single, ref_ens),
        "maxdiff_cnn_single_vs_ref": maxdiff(c_single, ref_cnn),
        "maxdiff_cnn_batch_vs_ref": maxdiff(c_batch, ref_cnn),
        "maxdiff_cnn_single_vs_batch": maxdiff(c_single, c_batch),
        "maxdiff_tfidf_vs_ref": maxdiff(t_single, ref_tf),
        "maxdiff_ref_formula": maxdiff(ens["w"] * ref_cnn.astype(float) + (1 - ens["w"]) * ref_tf, ref_ens),
        "n_cnn_single_diff_gt_1e-5": int(np.sum(np.abs(c_single - ref_cnn) > 1e-5)),
        "label_flips_vs_ref": flips,
    })
except Exception:
    out["error"] = traceback.format_exc()

path = ROOT / "experiments" / f"diag_backend_cnn_{MODE}.json"
path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2))
print("Đã ghi", path)
