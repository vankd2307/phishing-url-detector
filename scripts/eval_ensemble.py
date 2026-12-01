"""Đánh giá mô hình kết hợp CNN + TF-IDF và (tùy chọn) đưa vào backend.

    python -m scripts.eval_ensemble                       # mặc định: cnn_canon_aug_B1 + baseline_tfidf_lr_canon_aug, w = 0,5
    python -m scripts.eval_ensemble --promote             # đánh giá xong thì đưa vào models/canon_aug/

Yêu cầu: experiments/runs/<cnn-run>/model.keras và experiments/runs/<tfidf-run>/tfidf_model/
(tạo bằng: python -m scripts.run_baselines tfidf_lr --canon_aug).

Trọng số w = 0,5 được CỐ ĐỊNH trước khi xem kết quả (không dò trên Val, tránh số liệu lạc quan).
Bảng độ nhạy theo w trên Val chỉ để phân tích, không dùng để chọn.
Đầu ra: experiments/runs/ensemble_<cấu hình>_<tag>/{metrics.json, preds_val.npy, preds_test.npy}
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.normalize import canonicalize_for_model, normalize_url, validate_url
from src.inference.ensemble import EnsemblePredictor, combine
from src.inference.tfidf_model import TfidfLRModel
from src.training.evaluate import evaluation_inputs, evaluation_report, print_summary
from src.training.metrics import best_f1_threshold, compute_metrics, round_metrics

RUNS = Path("experiments/runs")


def load(name):
    return pd.read_csv(f"data/processed/{name}.csv", dtype={"url": str}, keep_default_na=False)


def promote_ensemble(out: Path, res: dict, variant: str, cnn_run: str, tfidf_run: str,
                     runs: Path = RUNS, models: Path = Path("models")) -> Path:
    """Chép mô hình TF-IDF vào models/<cấu hình>/tfidf/ và ghi ensemble.json. CNN phải được promote trước."""
    dst = models / variant
    cfg_path = dst / "config.json"
    cnn_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    if Path(cnn_cfg.get("source_run", "")).name != cnn_run:
        raise SystemExit(f"models/{variant}/model.keras chưa phải {cnn_run}. "
                         f"Chạy trước: python -m scripts.promote_run {cnn_run}")
    if (dst / "tfidf").exists():
        shutil.rmtree(dst / "tfidf")
    shutil.copytree(runs / tfidf_run / "tfidf_model", dst / "tfidf")
    ens = {
        "type": "weighted_average",
        "formula": "p = w * p_cnn + (1 - w) * p_tfidf",
        "w": res["config"]["w"],
        "threshold": res["threshold_selected_on_val"],
        "variant": variant,
        "canonicalize_for_model": variant in ("canon", "canon_aug"),
        "cnn_model": "model.keras",
        "tfidf_dir": "tfidf",
        "cnn_run": cnn_run,
        "tfidf_run": tfidf_run,
        "source_run": str(out),
        "val_pr_auc": res["val@thr"]["pr_auc"],
    }
    (dst / "ensemble.json").write_text(json.dumps(ens, ensure_ascii=False, indent=2), encoding="utf-8")
    return dst


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnn-run", default="cnn_canon_aug_B1")
    ap.add_argument("--tfidf-run", default="baseline_tfidf_lr_canon_aug")
    ap.add_argument("--w", type=float, default=0.5)
    ap.add_argument("--tag", default="")
    ap.add_argument("--promote", action="store_true")
    args = ap.parse_args()

    cnn_m = json.loads((RUNS / args.cnn_run / "metrics.json").read_text(encoding="utf-8"))
    tf_m = json.loads((RUNS / args.tfidf_run / "metrics.json").read_text(encoding="utf-8"))
    variant = cnn_m["config"]["input_variant"]
    if tf_m["config"]["input_variant"] != variant:
        raise SystemExit("Hai mô hình dùng cấu hình đầu vào khác nhau")
    if not (RUNS / args.tfidf_run / "tfidf_model").exists():
        raise SystemExit(f"Chưa có {RUNS / args.tfidf_run / 'tfidf_model'}. "
                         f"Chạy: python -m scripts.run_baselines tfidf_lr --{variant}")

    import tensorflow as tf

    from src.inference.cnn_predictor import CNNPredictor

    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    cnn = CNNPredictor(RUNS / args.cnn_run / "model.keras", Path("models") / variant / "tokenizer.json")
    tfidf = TfidfLRModel.load(RUNS / args.tfidf_run / "tfidf_model")
    ens = EnsemblePredictor(cnn, tfidf, args.w)

    va, te = load("val"), load("test")
    U = evaluation_inputs(va, te, variant)
    t0 = time.time()
    C = {k: ens.predict_components(v) for k, v in U.items()}
    pred_s = time.time() - t0
    P = {k: c["ensemble"] for k, c in C.items()}

    # Kiểm tra: từng thành phần phải tái tạo đúng PR-AUC trên Val đã ghi khi huấn luyện
    yv = va["label"].to_numpy()
    check = {
        "cnn_val_pr_auc_recomputed": round(compute_metrics(yv, C["val"]["cnn"])["pr_auc"], 4),
        "cnn_val_pr_auc_in_run": cnn_m["val@thr"]["pr_auc"],
        "tfidf_val_pr_auc_recomputed": round(compute_metrics(yv, C["val"]["tfidf"])["pr_auc"], 4),
        "tfidf_val_pr_auc_in_run": tf_m["val@thr"]["pr_auc"],
        "corr_cnn_tfidf_val": round(float(np.corrcoef(C["val"]["cnn"], C["val"]["tfidf"])[0, 1]), 4),
    }

    # Độ nhạy theo w trên Val (chỉ để phân tích)
    sens = {}
    for w in np.round(np.arange(0, 1.01, 0.1), 1):
        pv = combine(C["val"]["cnn"], C["val"]["tfidf"], float(w))
        thr = best_f1_threshold(yv, pv)
        m = compute_metrics(yv, pv, thr)
        sens[f"{w:.1f}"] = {"val_pr_auc": round(m["pr_auc"], 4), "val_f1@thr": round(m["f1"], 4)}

    # Độ trễ đầu-cuối cho 1 URL: chuẩn hóa + kiểm tra + 2 mô hình + kết hợp
    raw = te["url"].iloc[:200].tolist()
    for u in raw[:10]:
        ens.predict_proba([canonicalize_for_model(normalize_url(u))])
    lat, lat_c, lat_t = [], [], []
    for u in raw:
        t1 = time.perf_counter()
        x = normalize_url(u)
        assert validate_url(x) is None
        x = canonicalize_for_model(x)
        t2 = time.perf_counter()
        pc = cnn.predict_proba([x])
        t3 = time.perf_counter()
        pt = tfidf.predict_proba([x])
        t4 = time.perf_counter()
        combine(pc, pt, args.w)
        t5 = time.perf_counter()
        lat.append((t5 - t1) * 1000)
        lat_c.append((t3 - t2) * 1000)
        lat_t.append((t4 - t3) * 1000)

    def stat(a):
        return {"median": round(float(np.median(a)), 2), "p95": round(float(np.percentile(a, 95)), 2)}

    tag = args.tag or f"w{args.w:g}"
    run_name = f"ensemble_{variant}_{tag}"
    out = RUNS / run_name
    out.mkdir(parents=True, exist_ok=True)
    res = {
        "model": "ensemble_cnn_tfidf",
        "run_name": run_name,
        "config": {"input_variant": variant, "w": args.w, "cnn_run": args.cnn_run, "tfidf_run": args.tfidf_run,
                   "w_choice": "cố định 0,5 trước khi đánh giá, không dò trên Val" if args.w == 0.5 else "do người chạy đặt"},
        "env": {"python": platform.python_version(), "tensorflow": tf.__version__,
                "gpus": [g.name for g in tf.config.list_physical_devices("GPU")], "machine": platform.platform()},
        "component_check": check,
        "w_sensitivity_val": sens,
        "predict_seconds_all_eval_sets": round(pred_s, 1),
        "latency_ms_single_url": {"end_to_end": stat(lat), "cnn": stat(lat_c), "tfidf": stat(lat_t), "n": len(lat)},
        "components_test@own_thr": {
            "cnn": round_metrics({k: cnn_m["test@thr"][k] for k in ("f1", "pr_auc", "roc_auc", "fpr")}),
            "tfidf": round_metrics({k: tf_m["test@thr"][k] for k in ("f1", "pr_auc", "roc_auc", "fpr")}),
        },
        **evaluation_report(P, va, te),
    }
    np.save(out / "preds_val.npy", P["val"].astype(np.float32))
    np.save(out / "preds_test.npy", P["test"].astype(np.float32))
    (out / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print_summary(f"ensemble [{variant}] w={args.w}", res)
    print("  kiểm tra thành phần:", check)
    print("  độ nhạy theo w (Val PR-AUC):", {k: v["val_pr_auc"] for k, v in sens.items()})
    print("  độ trễ 1 URL (ms):", res["latency_ms_single_url"])

    if args.promote:
        dst = promote_ensemble(out, res, variant, args.cnn_run, args.tfidf_run)
        print(f"Đã đưa mô hình kết hợp vào {dst} (ensemble.json, tfidf/).")


if __name__ == "__main__":
    main()
