"""Cơ chế hai ngưỡng: quy tắc kết luận và cách chọn ngưỡng (src/inference/decision.py)."""
import numpy as np
import pytest

from src.inference.decision import (
    check_thresholds, decide, decide_array, round_thresholds, select_two_thresholds, three_state_metrics,
)


def test_decide_boundaries():
    assert decide(0.17359, 0.1736, 0.8918) == "benign"
    assert decide(0.1736, 0.1736, 0.8918) == "suspicious"      # bằng t_low: đã vào vùng xám
    assert decide(0.89179, 0.1736, 0.8918) == "suspicious"
    assert decide(0.8918, 0.1736, 0.8918) == "phishing"        # bằng t_high: mức đỏ
    assert decide_array([0.0, 0.5, 1.0], 0.2, 0.8).tolist() == [0, 1, 2]


def test_equal_thresholds_give_two_states():
    assert decide(0.49, 0.5, 0.5) == "benign" and decide(0.5, 0.5, 0.5) == "phishing"


@pytest.mark.parametrize("lo,hi", [(0.0, 0.5), (0.6, 0.5), (0.2, 1.0)])
def test_invalid_thresholds(lo, hi):
    with pytest.raises(ValueError):
        check_thresholds(lo, hi)


def _data(seed=0, n_neg=20000, n_pos=4000):
    rng = np.random.default_rng(seed)
    p = np.concatenate([rng.beta(2, 6, n_neg), rng.beta(5, 2, n_pos)])
    y = np.concatenate([np.zeros(n_neg, int), np.ones(n_pos, int)])
    return y, p


@pytest.mark.parametrize("max_fpr,max_fnr", [(0.01, 0.05), (0.005, 0.02), (0.05, 0.15)])
def test_selection_satisfies_constraints_and_is_tightest(max_fpr, max_fnr):
    y, p = _data()
    lo, hi = select_two_thresholds(y, p, max_fpr, max_fnr)
    neg, pos = p[y == 0], p[y == 1]
    assert (neg >= hi).mean() <= max_fpr + 1e-12
    assert (pos < lo).mean() <= max_fnr + 1e-12
    # Tối ưu (vùng xám nhỏ nhất ở độ phân giải 4 chữ số): hạ t_high hay nâng t_low thêm một
    # bậc đều làm vi phạm ràng buộc tương ứng
    assert (neg >= round(hi - 1e-4, 4)).mean() > max_fpr
    if lo < hi:   # khi lo == hi, hai ràng buộc thỏa bằng một ngưỡng và t_low bị kẹp về t_high
        assert (pos < round(lo + 1e-4, 4)).mean() > max_fnr
    assert lo == round(lo, 4) and hi == round(hi, 4)


def test_selection_without_gray_zone_when_classes_separate():
    y = np.array([0] * 100 + [1] * 100)
    p = np.concatenate([np.linspace(0.01, 0.3, 100), np.linspace(0.7, 0.99, 100)])
    lo, hi = select_two_thresholds(y, p, 0.01, 0.05)
    assert lo == hi                      # một ngưỡng đã thỏa cả hai ràng buộc
    m = three_state_metrics(y, p, lo, hi)
    assert m["gray_share"] == 0 and m["fpr_red"] <= 0.01 and m["fnr_green"] <= 0.05


def test_three_state_metrics_counts():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = np.array([0.1, 0.3, 0.5, 0.95, 0.15, 0.4, 0.92, 0.99])
    m = three_state_metrics(y, p, 0.2, 0.9)
    assert m["counts"] == {"benign": {"benign": 1, "suspicious": 2, "phishing": 1},
                           "phishing": {"benign": 1, "suspicious": 1, "phishing": 2}}
    assert m["fpr_red"] == 0.25 and m["fnr_green"] == 0.25 and m["recall_red"] == 0.5
    assert m["precision_red"] == pytest.approx(2 / 3) and m["gray_share"] == 3 / 8
    assert m["phishing_warned"] == 0.75 and m["benign_warned"] == 0.75


def test_round_thresholds_nearest():
    assert round_thresholds(0.346, 0.846, 2) == (0.35, 0.85)
    assert round_thresholds(0.345, 0.8449, 2) == (0.35, 0.84)     # nửa lên, không làm tròn kiểu ngân hàng
    assert round_thresholds(0.1736, 0.8918, 4) == (0.1736, 0.8918)
    with pytest.raises(ValueError):
        round_thresholds(0.001, 0.5, 2)                             # 0,00 không phải ngưỡng hợp lệ

