"""Chỉ số của HỆ THỐNG với cơ chế hai ngưỡng (ba mức kết luận), đo đúng theo đường của backend.

1. Toàn bộ tập Test: prepare_url + dự đoán từng URL một như /predict, so với preds_test.npy của
   lần đánh giá (dự đoán theo lô). Trên GPU có TF32, hai cách lệch nhau cỡ 1e-4 nên vài URL sát
   một ngưỡng có thể đổi mức kết luận; script đếm chính xác số URL đó.
2. Phép thử trang chủ hợp lệ: 10.016 tên miền trong Test chỉ có URL benign, viết dưới 3 dạng
   (tên miền trần, www.tên-miền, https://www.tên-miền/), qua prepare_url rồi dự đoán theo lô.
3. Để đối chiếu: các chỉ số khi dùng một ngưỡng (khóa "threshold" cũ của ensemble.json).

Chạy khoảng 12 phút trên RTX 2050. Cần ensemble.json đã có hai ngưỡng
(python -m scripts.select_thresholds --apply).

    python scripts/eval_backend_path.py
Kết quả: experiments/07_backend_two_thresholds.json
(tệp 05_backend_path_test.json của bản một ngưỡng được giữ nguyên để đối chiếu)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.model_service import ModelService  # noqa: E402
from backend.app.url_check import InvalidURL, prepare_url  # noqa: E402
from src.data.variants import homepage_forms  # noqa: E402
from src.inference.decision import STATES, decide_array, round_three_state, three_state_metrics  # noqa: E402
from src.training.metrics import compute_metrics, round_metrics  # noqa: E402

OUT = ROOT / "experiments/07_backend_two_thresholds.json"


def homepage_test(svc: ModelService, test: pd.DataFrame) -> dict:
    res = {}
    for form, urls in homepage_forms(test).items():
        inputs, rejected = [], 0
        for u in urls:
            try:
                inputs.append(prepare_url(u).model_input)
            except InvalidURL:
                rejected += 1
        s = decide_array(svc.predict_many(inputs), svc.t_low, svc.t_high)
        res[form] = {"n": len(inputs), "rejected_by_validator": rejected,
                     **{st: round(float((s == i).mean()), 4) for i, st in enumerate(STATES)}}
    return res


def main():
    model_dir = ROOT / "models/canon_aug"
    ens = json.loads((model_dir / "ensemble.json").read_text())
    ref_all = np.load(ROOT / ens["source_run"] / "preds_test.npy").astype(float)
    test = pd.read_csv(ROOT / "data/processed/test.csv")
    y_all = test["label"].to_numpy()

    svc = ModelService.load(model_dir, "ensemble")
    svc.warmup()
    lo, hi = svc.t_low, svc.t_high
    single = float(ens["threshold"])
    idx, got, rejected = [], [], {}
    t0 = time.perf_counter()
    for i, u in enumerate(test["url"]):
        try:
            p = prepare_url(u)
        except InvalidURL as e:
            rejected[e.code] = rejected.get(e.code, 0) + 1
            continue
        idx.append(i)
        got.append(svc.predict(p.model_input).probability)
        if len(idx) % 5000 == 0:
            print(f"{len(idx)} URL, {time.perf_counter() - t0:.0f} giây", flush=True)
    seconds = time.perf_counter() - t0
    idx, got = np.array(idx), np.array(got)
    ref, y = ref_all[idx], y_all[idx]
    s_got, s_ref = decide_array(got, lo, hi), decide_array(ref, lo, hi)
    changed = np.flatnonzero(s_got != s_ref)
    diff = np.abs(got - ref)
    m_backend = compute_metrics(y, got, single)

    print("Phép thử trang chủ hợp lệ...", flush=True)
    homepage = homepage_test(svc, test)

    out = {
        "format": "two_thresholds",
        "t_low": lo, "t_high": hi, "model_version": svc.version,
        "n_test": len(test), "n_accepted": int(len(idx)), "rejected_by_code": rejected,
        "max_abs_diff": float(diff.max()), "p99_abs_diff": float(np.percentile(diff, 99)),
        "n_diff_gt_1e-4": int((diff > 1e-4).sum()),
        "state_changes_vs_evaluation": int(len(changed)),
        "state_change_examples": [{"test_index": int(idx[k]), "ref": float(ref[k]), "backend": float(got[k]),
                                   "label": int(y[k])} for k in changed[:20]],
        "three_state_accepted_backend_path": round_three_state(three_state_metrics(y, got, lo, hi)),
        "three_state_accepted_evaluation_preds": round_three_state(three_state_metrics(y, ref, lo, hi)),
        "three_state_all_evaluation_preds": round_three_state(three_state_metrics(y_all, ref_all, lo, hi)),
        "ranking_accepted_backend_path": {"roc_auc": round(m_backend["roc_auc"], 4),
                                          "pr_auc": round(m_backend["pr_auc"], 4)},
        "single_threshold_reference": {
            "threshold": single,
            "accepted_backend_path": round_metrics(m_backend),
            "all_evaluation_preds": round_metrics(compute_metrics(y_all, ref_all, single)),
        },
        "benign_homepage": homepage,
        "benign_homepage_note": "dự đoán theo lô (predict_many), sau prepare_url như backend",
        "seconds": round(seconds, 1),
        "ms_per_url": round(seconds * 1000 / len(idx), 3),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    m = out["three_state_accepted_backend_path"]
    print(json.dumps(out, ensure_ascii=False, indent=2, default=float))
    print(f"\nHai ngưỡng {lo} / {hi} trên {len(idx)} URL Test (đường backend): "
          f"FPR đỏ {m['fpr_red']:.2%}, bỏ sót xanh {m['fnr_green']:.2%}, vùng xám {m['gray_share']:.2%}; "
          f"{len(changed)} URL đổi mức so với lúc đánh giá")
    print("Đã ghi", OUT)


if __name__ == "__main__":
    main()
