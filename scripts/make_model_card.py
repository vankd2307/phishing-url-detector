"""Tạo models/canon_aug/model_card.json: tóm tắt số liệu ĐÃ ĐO của mô hình đang phục vụ, để
giao diện web (trang "Cách hoạt động") hiển thị qua GET /model-info.

Chỉ chép số từ các tệp kết quả, không tính hay ước lượng thêm:
  experiments/07_backend_two_thresholds.json         ba mức kết luận trên Test theo đường backend,
                                                     phép thử trang chủ, đối chiếu một ngưỡng
  experiments/runs/<ensemble>/two_thresholds.json    cách chọn hai ngưỡng, kết quả trên Validation
  experiments/04_backend_benchmark.json              thời gian phản hồi qua HTTP
  experiments/01_preprocess.json                     quy mô dữ liệu

    python scripts/make_model_card.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THREE_STATE_KEYS = ("counts", "fpr_red", "recall_red", "precision_red", "fnr_green", "npv_green",
                    "benign_green", "gray_share", "benign_gray", "phishing_gray", "phishing_share_in_gray",
                    "benign_warned", "phishing_warned")


def load(p: Path) -> dict:
    if not p.is_file():
        sys.exit(f"Thiếu {p.relative_to(ROOT)}")
    return json.loads(p.read_text(encoding="utf-8"))


def main(model_dir: Path = ROOT / "models/canon_aug") -> Path:
    ens = load(model_dir / "ensemble.json")
    th = ens.get("thresholds")
    if not th:
        sys.exit("ensemble.json chưa có hai ngưỡng: chạy python -m scripts.select_thresholds --apply")
    sel = load(ROOT / th["source"])
    ev = load(ROOT / "experiments/07_backend_two_thresholds.json")
    bench = load(ROOT / "experiments/04_backend_benchmark.json")
    prep = load(ROOT / "experiments/01_preprocess.json")

    version = Path(ens["source_run"]).name
    if ev["model_version"] != version or (ev["t_low"], ev["t_high"]) != (th["low"], th["high"]):
        sys.exit("07_backend_two_thresholds.json không thuộc mô hình / hai ngưỡng đang dùng: "
                 "chạy lại scripts/eval_backend_path.py")
    m = ev["three_state_accepted_backend_path"]
    single = ev["single_threshold_reference"]["accepted_backend_path"]
    splits = prep["split"]["splits"]
    card = {
        "format_version": 2,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_version": version,
        "combination": {"formula": ens["formula"], "w": ens["w"],
                        "cnn_run": ens["cnn_run"], "tfidf_run": ens["tfidf_run"]},
        "thresholds": {"low": th["low"], "high": th["high"], "max_fpr_red": th["max_fpr_red"],
                       "max_fnr_green": th["max_fnr_green"], "selected_on": th["selected_on"],
                       "optimal_low": th.get("optimal_low"), "optimal_high": th.get("optimal_high"),
                       "round_to": th.get("round_to")},
        "data": {
            "name": "Malicious URLs Dataset (Kaggle, tệp malicious_phish.csv)",
            "labels": "benign (0) và phishing (1); bỏ defacement và malware",
            "clean_urls": prep["cleaning"]["6_final_rows"],
            "train": splits["train"]["rows"], "val": splits["val"]["rows"], "test": splits["test"]["rows"],
            "split": "80/10/10 theo tên miền đăng ký: không tên miền nào có mặt ở hai tập",
        },
        "val": {k: sel["val"][k] for k in ("fpr_red", "fnr_green", "gray_share")},
        "test": {
            "n": ev["n_accepted"], "rejected_by_validator": sum(ev["rejected_by_code"].values()),
            **{k: m[k] for k in THREE_STATE_KEYS},
            **ev["ranking_accepted_backend_path"],
            "source": "experiments/07_backend_two_thresholds.json",
        },
        "single_threshold_test": {
            "threshold": ev["single_threshold_reference"]["threshold"],
            "fpr": single["fpr"], "fnr": round(single["fn"] / (single["fn"] + single["tp"]), 4),
            "precision": single["precision"], "recall": single["recall"],
        },
        "benign_homepage": ev["benign_homepage"],
        "latency": {
            "roundtrip_median_ms": bench["roundtrip_ms"]["median"],
            "server_median_ms": bench["server_latency_ms"]["median"],
            "throughput_req_per_s": bench["throughput_req_per_s"],
            "hardware": "Laptop, GPU NVIDIA RTX 2050, WSL2",
            "source": "experiments/04_backend_benchmark.json",
        },
    }
    out = model_dir / "model_card.json"
    out.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Đã ghi", out)
    return out


if __name__ == "__main__":
    main()
