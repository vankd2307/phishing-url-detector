"""Huấn luyện và đánh giá CNN mức ký tự.

Cấu hình chính:   python -m scripts.train_cnn --variant canon_aug
Đối chứng:        python -m scripts.train_cnn --variant raw
Chạy thử nhanh:   python -m scripts.train_cnn --variant canon_aug --smoke
Thử cấu hình:     python -m scripts.train_cnn --variant canon_aug --lr 0.0003 --l2 0.0001 --tag A2
                  (có --tag: lưu vào experiments/runs/cnn_<variant>_<tag>/, KHÔNG ghi đè models/<variant>/;
                   thêm --promote để chép mô hình của lần chạy này sang models/<variant>/ cho backend)

Yêu cầu: đã chạy scripts.preprocess và scripts.build_tokenizer <variant>.

Đầu ra (bản chạy thật):
  experiments/runs/cnn_<variant>/  metrics.json, history.csv, summary.txt, preds_test.npy, model.keras
  models/<variant>/                model.keras, tokenizer.json (đã có), config.json  -> backend dùng
"""
from __future__ import annotations

import argparse
import io
import json
import platform
import shutil
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.tokenizer import CharTokenizer
from src.data.variants import VARIANTS, train_frame
from src.training.cnn import DEFAULTS, build_cnn, expected_param_count
from src.training.evaluate import evaluation_inputs, evaluation_report, print_summary

SEED = 42


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(f"data/processed/{name}.csv", dtype={"url": str}, keep_default_na=False)


def stratified_head(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Lấy mẫu nhỏ giữ tỉ lệ lớp (chỉ dùng cho --smoke)."""
    frac = min(1.0, n / len(df))
    return df.groupby("label", group_keys=False).sample(frac=frac, random_state=seed).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=VARIANTS, default="canon_aug")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--lr", type=float, default=DEFAULTS["learning_rate"])
    ap.add_argument("--l2", type=float, default=DEFAULTS["l2"], help="hệ số L2 cho Conv1D và Dense ẩn")
    ap.add_argument("--dropout", type=float, default=DEFAULTS["dropout"])
    ap.add_argument("--head", choices=["flatten", "gmp"], default=DEFAULTS["head"],
                    help="flatten = Bảng 6; gmp = GlobalMaxPooling1D (phương án B)")
    ap.add_argument("--seed", type=int, default=SEED,
                    help="seed khởi tạo trọng số và thứ tự batch (cách chia dữ liệu luôn cố định seed 42)")
    ap.add_argument("--tag", default="", help="tên lần chạy thử; có tag thì không ghi đè models/")
    ap.add_argument("--promote", action="store_true", help="chép mô hình lần chạy có tag sang models/")
    ap.add_argument("--jit", action="store_true", help="bật XLA jit_compile (mặc định tắt)")
    ap.add_argument("--allow-cpu", action="store_true", help="cho phép huấn luyện khi không thấy GPU")
    ap.add_argument("--smoke", action="store_true", help="chạy thử: 4.000 train / 2.000 val / 2.000 test, 2 epoch")
    args = ap.parse_args()

    import keras
    import tensorflow as tf

    keras.utils.set_random_seed(args.seed)
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus and not args.allow_cpu:
        raise SystemExit(
            "KHÔNG thấy GPU -> dừng để tránh huấn luyện nhầm bằng CPU.\n"
            "Trong WSL2: kiểm tra LD_LIBRARY_PATH đã có các thư mục site-packages/nvidia/*/lib "
            "(xem docs/cai_dat_moi_truong.md), hoặc chạy lại với --allow-cpu nếu cố ý dùng CPU.")
    print("Thiết bị huấn luyện:", [g.name for g in gpus] or "CPU", flush=True)
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)

    tok_path = Path("models") / args.variant / "tokenizer.json"
    if not tok_path.exists():
        raise SystemExit(f"Chưa có {tok_path}. Chạy: python -m scripts.build_tokenizer {args.variant}")
    tok = CharTokenizer.from_json(tok_path)

    tr0, va, te = load("train"), load("val"), load("test")
    if args.smoke:
        tr0, va, te = (stratified_head(tr0, 4000, SEED), stratified_head(va, 2000, SEED),
                       stratified_head(te, 2000, SEED))
        args.epochs = 2
    tr = train_frame(tr0, args.variant)
    Xtr, ytr = tok.encode(tr["url"]), tr["label"].to_numpy().astype("float32")
    U = evaluation_inputs(va, te, args.variant)
    Xva, yva = tok.encode(U["val"]), va["label"].to_numpy().astype("float32")

    # Trọng số lớp: w_c = N / (2 * N_c), lớp thiểu số (phishing) có trọng số lớn hơn.
    n, n1 = len(ytr), int(ytr.sum())
    class_weight = {0: n / (2 * (n - n1)), 1: n / (2 * n1)}

    cfg = {**DEFAULTS, "learning_rate": args.lr, "l2": args.l2, "dropout": args.dropout, "head": args.head,
           "jit_compile": args.jit}
    model = build_cnn(tok.vocab_size, tok.max_len, cfg)
    assert model.count_params() == expected_param_count(tok.vocab_size, tok.max_len, cfg)

    run_name = ("smoke_cnn_" if args.smoke else "cnn_") + args.variant + (f"_{args.tag}" if args.tag else "")
    out = Path("experiments/runs") / run_name
    out.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    with redirect_stdout(buf):
        model.summary()
    (out / "summary.txt").write_text(buf.getvalue(), encoding="utf-8")

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=args.patience,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ModelCheckpoint(str(out / "model.keras"), monitor="val_pr_auc", mode="max",
                                        save_best_only=True),
        keras.callbacks.CSVLogger(str(out / "history.csv")),
    ]
    t0 = time.time()
    hist = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=args.epochs, batch_size=args.batch,
                     class_weight=class_weight, shuffle=True, callbacks=callbacks, verbose=2)
    train_s = time.time() - t0
    pr = hist.history["val_pr_auc"]
    best_epoch = int(np.argmax(pr)) + 1

    # Nạp lại mô hình tốt nhất từ file để chắc chắn file lưu dùng được
    model = keras.models.load_model(str(out / "model.keras"))
    t0 = time.time()
    P = {k: model.predict(tok.encode(v), batch_size=512, verbose=0).ravel() for k, v in U.items()}
    pred_s = time.time() - t0

    # Độ trễ suy luận 1 URL (mã hóa + chạy mô hình), phục vụ yêu cầu phi chức năng
    sample = U["test"].iloc[:1].tolist()
    for _ in range(10):
        model(tok.encode(sample), training=False)
    lat = []
    for u in U["test"].iloc[:200]:
        t1 = time.perf_counter()
        model(tok.encode([u]), training=False).numpy()
        lat.append((time.perf_counter() - t1) * 1000)

    res = {
        "model": "char_cnn",
        "run_name": run_name,
        "smoke_test": args.smoke,
        "config": {
            **{k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
            "input_variant": args.variant, "vocab_size": tok.vocab_size, "max_len": tok.max_len,
            "batch_size": args.batch, "max_epochs": args.epochs, "early_stopping": f"val_pr_auc, patience {args.patience}",
            "class_weight": {str(k): round(v, 4) for k, v in class_weight.items()},
            "train_rows": len(tr), "augmented_benign_homepages": len(tr) - len(tr0),
        },
        "params": int(model.count_params()),
        "seed": args.seed,
        "data_split_seed": SEED,
        "env": {"python": platform.python_version(), "tensorflow": tf.__version__,
                "keras": keras.__version__, "gpus": [g.name for g in gpus], "machine": platform.platform()},
        "epochs_run": len(pr),
        "best_epoch": best_epoch,
        "train_seconds": round(train_s, 1),
        "predict_seconds_all_eval_sets": round(pred_s, 1),
        "latency_ms_single_url": {"median": round(float(np.median(lat)), 2),
                                  "p95": round(float(np.percentile(lat, 95)), 2), "n": len(lat)},
        **evaluation_report(P, va, te),
    }
    np.save(out / "preds_test.npy", P["test"].astype(np.float32))
    np.save(out / "preds_val.npy", P["val"].astype(np.float32))
    (out / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print_summary(f"char_cnn [{args.variant}]{' SMOKE' if args.smoke else ''}", res)
    print(f"  epochs_run={res['epochs_run']} best_epoch={best_epoch} train={train_s/60:.1f} phút "
          f"latency median={res['latency_ms_single_url']['median']} ms")

    if args.smoke:
        # Kiểm tra nạp lại cho cùng kết quả
        m2 = keras.models.load_model(str(out / "model.keras"))
        p2 = m2.predict(tok.encode(U["test"].iloc[:64]), verbose=0).ravel()
        assert np.allclose(p2, P["test"][:64], atol=1e-5), "Nạp lại mô hình cho kết quả khác!"
        print("SMOKE TEST ĐẠT: huấn luyện, lưu, nạp lại và đánh giá đều chạy được.")
        return
    if args.tag and not args.promote:
        print(f"Lần chạy thử '{args.tag}': kết quả ở {out}; models/{args.variant}/ giữ nguyên.")
        return

    dst = Path("models") / args.variant
    shutil.copy2(out / "model.keras", dst / "model.keras")
    (dst / "config.json").write_text(json.dumps({
        "variant": args.variant,
        "canonicalize_for_model": args.variant in ("canon", "canon_aug"),
        "threshold": res["threshold_selected_on_val"],
        "max_len": tok.max_len,
        "tensorflow": tf.__version__,
        "source_run": str(out),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Đã lưu mô hình cho backend vào {dst}")


if __name__ == "__main__":
    main()
