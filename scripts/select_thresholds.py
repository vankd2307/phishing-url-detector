"""Chọn hai ngưỡng (ba mức kết luận) cho mô hình kết hợp, chỉ dựa trên tập Validation.

Quy tắc (xem src/inference/decision.py):
  - mức "phishing" (đỏ): FPR trên Validation không quá --max-fpr   (mặc định 2%)
  - mức "an toàn" (xanh): tỉ lệ URL phishing bị cho qua không quá --max-fnr   (mặc định 15%)
  - trong các cặp ngưỡng thỏa hai điều kiện, chọn cặp có vùng xám nhỏ nhất (ngưỡng tối ưu);
  - ngưỡng vận hành = ngưỡng tối ưu làm tròn gần nhất tới --round-to chữ số (mặc định 2,
    ví dụ 0,346 -> 0,35). Mọi chỉ số được tính lại với ngưỡng vận hành; script ghi rõ ràng buộc nào
    còn thỏa sau khi làm tròn.
Mặc định (2%, 15%, làm tròn 2 chữ số) là cấu hình nhóm chốt ngày 2026-11-29.

Đầu vào: preds_val.npy, preds_test.npy của lần chạy ghi trong models/canon_aug/ensemble.json
(source_run) và nhãn trong data/processed/{val,test}.csv. Không chạy lại mô hình.
Đầu ra:  experiments/runs/<lần chạy>/two_thresholds.json (ngưỡng, chỉ số trên Val và Test,
         bảng độ nhạy theo hai mức ràng buộc, so sánh với cách dùng một ngưỡng).
--apply: ghi thêm khóa "thresholds" vào models/canon_aug/ensemble.json để backend dùng.

    python -m scripts.select_thresholds            # chỉ tính và in kết quả
    python -m scripts.select_thresholds --apply    # tính và đưa vào backend
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.inference.decision import (
    round_three_state, round_thresholds, select_two_thresholds, three_state_metrics,
)
from src.training.metrics import compute_metrics, round_metrics

ROOT = Path(__file__).resolve().parents[1]
GRID_FPR = (0.005, 0.01, 0.02, 0.03, 0.05)
GRID_FNR = (0.02, 0.05, 0.10, 0.15)


def load_inputs(model_dir: Path):
    ens_path = model_dir / "ensemble.json"
    ens = json.loads(ens_path.read_text(encoding="utf-8"))
    run = ROOT / ens["source_run"]
    pv = np.load(run / "preds_val.npy").astype(float)
    pt = np.load(run / "preds_test.npy").astype(float)
    yv = pd.read_csv(ROOT / "data/processed/val.csv")["label"].to_numpy()
    yt = pd.read_csv(ROOT / "data/processed/test.csv")["label"].to_numpy()
    if len(pv) != len(yv) or len(pt) != len(yt):
        raise SystemExit("Số dự đoán không khớp số URL của tập Val/Test: kiểm tra lại data/processed")
    return ens_path, ens, run, (yv, pv), (yt, pt)


def single_threshold_view(y, p, thr: float) -> dict:
    """Cách cũ (một ngưỡng), diễn đạt bằng cùng các đại lượng để so sánh."""
    m = compute_metrics(y, p, thr)
    return round_metrics({"threshold": thr, "fpr": m["fpr"], "fnr": m["fn"] / (m["fn"] + m["tp"]),
                          "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
                          "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "tn": m["tn"]})


def main(max_fpr: float, max_fnr: float, apply: bool, model_dir: Path, round_to: int = 2) -> dict:
    ens_path, ens, run, (yv, pv), (yt, pt) = load_inputs(model_dir)
    opt_low, opt_high = select_two_thresholds(yv, pv, max_fpr, max_fnr)
    t_low, t_high = round_thresholds(opt_low, opt_high, round_to)

    grid = []
    for a in GRID_FPR:
        for b in GRID_FNR:
            lo, hi = select_two_thresholds(yv, pv, a, b)
            m = three_state_metrics(yv, pv, lo, hi)
            grid.append(round_three_state({
                "max_fpr": a, "max_fnr": b, "t_low": lo, "t_high": hi,
                **{k: m[k] for k in ("fpr_red", "fnr_green", "precision_red", "recall_red",
                                     "gray_share", "benign_gray", "phishing_gray")}}))

    single = float(ens["threshold"])
    out = {
        "model_version": Path(ens["source_run"]).name,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rule": {
            "selected_on": "validation",
            "max_fpr_red": max_fpr, "max_fnr_green": max_fnr,
            "objective": "vùng xám nhỏ nhất: t_high nhỏ nhất có FPR(p >= t_high) <= max_fpr; "
                         "t_low lớn nhất có FNR(p < t_low) <= max_fnr",
            "rounding_optimal": "4 chữ số; t_high làm tròn lên, t_low làm tròn xuống",
            "round_to": round_to,
            "rounding_deployed": f"làm tròn gần nhất (nửa lên) tới {round_to} chữ số",
        },
        "optimal": {
            "t_low": opt_low, "t_high": opt_high,
            "val": round_three_state(three_state_metrics(yv, pv, opt_low, opt_high)),
            "test": round_three_state(three_state_metrics(yt, pt, opt_low, opt_high)),
        },
        # Ngưỡng vận hành (backend dùng) và chỉ số tính với đúng giá trị này
        "t_low": t_low, "t_high": t_high,
        "val": round_three_state(three_state_metrics(yv, pv, t_low, t_high)),
        "test": round_three_state(three_state_metrics(yt, pt, t_low, t_high)),
        "single_threshold_reference": {
            "note": "ngưỡng F1 lớn nhất trên Val, cách hệ thống kết luận trước khi có hai ngưỡng",
            "val": single_threshold_view(yv, pv, single),
            "test": single_threshold_view(yt, pt, single),
        },
        "sensitivity_val": grid,
        "source": {"preds": str(Path(ens["source_run"])), "labels": "data/processed/{val,test}.csv"},
    }
    mv = three_state_metrics(yv, pv, t_low, t_high)
    out["constraints_on_val_after_rounding"] = {
        "fpr_red_ok": bool(mv["fpr_red"] <= max_fpr), "fnr_green_ok": bool(mv["fnr_green"] <= max_fnr)}
    path = run / "two_thresholds.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    v, t = out["val"], out["test"]
    print(f"Ngưỡng tối ưu trên Val: t_low = {opt_low}, t_high = {opt_high} "
          f"(ràng buộc FPR đỏ <= {max_fpr:.1%}, bỏ sót xanh <= {max_fnr:.1%})")
    print(f"Ngưỡng vận hành (làm tròn {round_to} chữ số): t_low = {t_low}, t_high = {t_high}")
    for name, m in (("Val", v), ("Test", t)):
        print(f"  {name:4s} FPR đỏ {m['fpr_red']:.2%} | bỏ sót xanh {m['fnr_green']:.2%} | "
              f"precision đỏ {m['precision_red']:.2%} | vùng xám {m['gray_share']:.2%} "
              f"(benign {m['benign_gray']:.2%}, phishing {m['phishing_gray']:.2%})")
    for k, ok in out["constraints_on_val_after_rounding"].items():
        if not ok:
            print(f"  CHÚ Ý: sau khi làm tròn, ràng buộc {k[:-3]} không còn thỏa trên Val "
                  f"(xem số ở dòng Val phía trên)")
    s = out["single_threshold_reference"]["test"]
    print(f"  Một ngưỡng {single} trên Test: FPR {s['fpr']:.2%}, bỏ sót {s['fnr']:.2%}")
    print("Đã ghi", path.relative_to(ROOT))

    if apply:
        ens["thresholds"] = {
            "low": t_low, "high": t_high,
            "optimal_low": opt_low, "optimal_high": opt_high, "round_to": round_to,
            "max_fpr_red": max_fpr, "max_fnr_green": max_fnr, "selected_on": "validation",
            "source": str(path.relative_to(ROOT)),
        }
        ens_path.write_text(json.dumps(ens, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Đã ghi thresholds vào {ens_path.relative_to(ROOT)}; khởi động lại backend để áp dụng.")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-fpr", type=float, default=0.02, help="FPR tối đa của mức phishing trên Val")
    ap.add_argument("--max-fnr", type=float, default=0.15, help="tỉ lệ bỏ sót tối đa của mức an toàn trên Val")
    ap.add_argument("--round-to", type=int, default=2,
                    help="số chữ số của ngưỡng vận hành (làm tròn gần nhất); 4 = giữ ngưỡng tối ưu")
    ap.add_argument("--apply", action="store_true", help="ghi ngưỡng vào models/canon_aug/ensemble.json")
    ap.add_argument("--model-dir", type=Path, default=ROOT / "models/canon_aug")
    a = ap.parse_args()
    main(a.max_fpr, a.max_fnr, a.apply, a.model_dir, a.round_to)
