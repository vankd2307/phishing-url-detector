"""Chọn một lần chạy CNN đã huấn luyện làm mô hình cho backend (không huấn luyện lại).

    python -m scripts.promote_run cnn_canon_aug_B1

Việc làm:
  1. Chuyển mô hình đang dùng (models/<cấu hình>/model.keras, config.json) vào models/<cấu hình>/previous/.
  2. Chép experiments/runs/<lần chạy>/model.keras sang models/<cấu hình>/model.keras.
  3. Ghi models/<cấu hình>/config.json từ metrics.json của lần chạy (ngưỡng chọn trên Val, max_len, kiến trúc...).
"""
import json
import shutil
import sys
from pathlib import Path


def promote(run_name: str, runs_dir: Path = Path("experiments/runs"), models_dir: Path = Path("models")) -> Path:
    run = runs_dir / run_name
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    if metrics.get("smoke_test"):
        raise SystemExit("Không được chọn lần chạy smoke test.")
    src_model = run / "model.keras"
    if not src_model.exists():
        raise SystemExit(f"Không thấy {src_model}")
    cfg = metrics["config"]
    variant = cfg["input_variant"]
    dst = models_dir / variant
    if not (dst / "tokenizer.json").exists():
        raise SystemExit(f"Thiếu {dst / 'tokenizer.json'}")

    prev = dst / "previous"
    if (dst / "model.keras").exists():
        prev.mkdir(exist_ok=True)
        old_cfg = json.loads((dst / "config.json").read_text(encoding="utf-8")) if (dst / "config.json").exists() else {}
        tag = Path(old_cfg.get("source_run", "unknown")).name
        shutil.move(str(dst / "model.keras"), str(prev / f"{tag}.keras"))
        if (dst / "config.json").exists():
            shutil.move(str(dst / "config.json"), str(prev / f"{tag}.config.json"))

    shutil.copy2(src_model, dst / "model.keras")
    new_cfg = {
        "variant": variant,
        "canonicalize_for_model": variant in ("canon", "canon_aug"),
        "threshold": metrics["threshold_selected_on_val"],
        "max_len": cfg["max_len"],
        "head": cfg.get("head", "flatten"),
        "params": metrics.get("params"),
        "seed": metrics.get("seed"),
        "tensorflow": metrics.get("env", {}).get("tensorflow"),
        "source_run": str(run),
        "val_pr_auc": metrics["val@thr"]["pr_auc"],
    }
    (dst / "config.json").write_text(json.dumps(new_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(new_cfg, ensure_ascii=False, indent=2))
    print(f"Đã chọn {run_name} làm mô hình cho backend ({dst}). Bản cũ nằm trong {prev}.")
    return dst


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Cách dùng: python -m scripts.promote_run <tên lần chạy>")
    promote(sys.argv[1])
