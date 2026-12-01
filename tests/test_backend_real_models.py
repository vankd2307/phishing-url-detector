"""Đối chiếu dự đoán của backend với dự đoán đã dùng để tính chỉ số trong nhật ký.

Backend dự đoán từng URL một (đường nhanh model(x) của Keras), còn lúc đánh giá dự đoán theo
lô (model.predict). Hai cách phải cho cùng xác suất trong phạm vi sai số số học của GPU.
Các test tự bỏ qua nếu thiếu dữ liệu, mô hình hoặc TensorFlow.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.app.url_check import InvalidURL, prepare_url

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "canon_aug"
TEST_CSV = ROOT / "data" / "processed" / "test.csv"
N = 300


def _sample():
    test = pd.read_csv(TEST_CSV)
    idx, inputs = [], []
    for i, u in enumerate(test["url"]):
        try:
            inputs.append(prepare_url(u).model_input)
            idx.append(i)
        except InvalidURL:
            continue
        if len(idx) == N:
            break
    return np.array(idx), inputs


def _tfidf_pair():
    """(thư mục mô hình TF-IDF, preds_test.npy của chính lần chạy tạo ra nó)."""
    ens = MODEL_DIR / "ensemble.json"
    if ens.is_file() and (MODEL_DIR / "tfidf").is_dir():
        run = json.loads(ens.read_text())["tfidf_run"]
        return MODEL_DIR / "tfidf", ROOT / "experiments/runs" / run / "preds_test.npy"
    run = ROOT / "experiments/runs/baseline_tfidf_lr_canon_aug"
    return run / "tfidf_model", run / "preds_test.npy"


@pytest.mark.skipif(not TEST_CSV.is_file(), reason="chưa có data/processed/test.csv")
def test_tfidf_component_matches_evaluation():
    from src.inference.tfidf_model import TfidfLRModel
    model_dir, preds = _tfidf_pair()
    if not (model_dir / "tfidf_config.json").is_file() or not (model_dir / "tfidf_arrays.npz").is_file() \
            or not preds.is_file():
        pytest.skip("chưa có mô hình TF-IDF hoặc preds_test.npy")
    model = TfidfLRModel.load(model_dir)
    idx, inputs = _sample()
    got = np.array([model.predict_proba([u])[0] for u in inputs])  # từng URL một, như backend
    # preds_test.npy lưu dạng float32 nên sai khác cỡ 1e-8 là do làm tròn khi lưu
    assert np.max(np.abs(got - np.load(preds)[idx])) < 1e-6


def _ensemble_ready():
    files = ["config.json", "ensemble.json", "model.keras", "tokenizer.json", "tfidf/tfidf_config.json"]
    if not all((MODEL_DIR / f).is_file() for f in files) or not TEST_CSV.is_file():
        return False
    try:
        import keras  # noqa: F401
    except ImportError:
        return False
    return True


@pytest.mark.skipif(not _ensemble_ready(), reason="cần models/canon_aug đầy đủ, dữ liệu test và TensorFlow")
def test_backend_ensemble_matches_evaluated_predictions():
    from backend.app.model_service import ModelService
    ens = json.loads((MODEL_DIR / "ensemble.json").read_text())
    preds = ROOT / ens["source_run"] / "preds_test.npy"
    if not preds.is_file():
        pytest.skip(f"chưa có {preds}")
    svc = ModelService.load(MODEL_DIR, "ensemble")
    idx, inputs = _sample()
    ref = np.load(preds)[idx]
    ref_cnn = np.load(ROOT / "experiments/runs" / ens["cnn_run"] / "preds_test.npy")[idx]

    # (1) Dự đoán theo lô (giống lúc đánh giá) phải tái tạo đúng preds_test của CNN:
    #     chứng tỏ mô hình đang nạp chính là mô hình đã đánh giá.
    import tensorflow as tf
    on_gpu = bool(tf.config.list_physical_devices("GPU"))
    batch = np.asarray(svc.cnn.predict_proba(inputs))  # 300 URL -> model.predict, batch 512
    assert np.max(np.abs(batch - ref_cnn)) < (1e-5 if on_gpu else 1e-3)

    # (2) Backend dự đoán từng URL một. Trên GPU Ampere (RTX 2050), TensorFlow mặc định bật TF32
    #     (phép nhân ma trận/tích chập với 10 bit phần định trị) và cuDNN chọn thuật toán theo kích
    #     thước lô, nên xác suất của cùng một URL lệch cỡ 1e-4 giữa dự đoán đơn lẻ và theo lô
    #     (đo 2026-11-11: CNN lệch tối đa 3,6e-4, mô hình kết hợp 1,8e-4; tắt TF32 thì hai cách
    #     khớp đến 6e-8). Ngưỡng 1e-3 phản ánh sai số số học này, không che lỗi logic.
    out = [svc.predict(u) for u in inputs]
    got = np.array([p.probability for p in out])
    assert np.max(np.abs(got - ref)) < 1e-3
    # Mức kết luận phải trùng với quy tắc hai ngưỡng áp lên điểm đã đánh giá, trừ điểm sát một ngưỡng
    from src.inference.decision import decide
    far = (np.abs(ref - svc.t_low) > 1e-3) & (np.abs(ref - svc.t_high) > 1e-3)
    assert all(p.label == decide(r, svc.t_low, svc.t_high) for p, r, f in zip(out, ref, far) if f)


def test_thresholds_in_backend_reproduce_selection_on_validation():
    """Hai ngưỡng backend đang dùng phải đúng là kết quả của scripts/select_thresholds.py trên
    preds_val.npy (không ai sửa tay ensemble.json)."""
    ens_path = MODEL_DIR / "ensemble.json"
    val_csv = ROOT / "data/processed/val.csv"
    if not ens_path.is_file() or not val_csv.is_file():
        pytest.skip("chưa có models/canon_aug/ensemble.json hoặc dữ liệu val")
    ens = json.loads(ens_path.read_text())
    th = ens.get("thresholds")
    preds = ROOT / ens["source_run"] / "preds_val.npy"
    if th is None or not preds.is_file():
        pytest.skip("chưa chạy scripts/select_thresholds.py --apply hoặc thiếu preds_val.npy")
    from src.inference.decision import round_thresholds, select_two_thresholds
    y = pd.read_csv(val_csv)["label"].to_numpy()
    lo, hi = select_two_thresholds(y, np.load(preds), th["max_fpr_red"], th["max_fnr_green"])
    if "optimal_low" in th:
        assert (lo, hi) == (th["optimal_low"], th["optimal_high"])
        lo, hi = round_thresholds(lo, hi, th["round_to"])
    assert (lo, hi) == (th["low"], th["high"])
