"""Đo thời gian phản hồi của backend đang chạy và đối chiếu kết quả với lần đánh giá mô hình.

Cần backend đang chạy (uvicorn) và PostgreSQL. Chỉ dùng thư viện chuẩn của Python.

    python scripts/bench_backend.py --n 300                 # gửi tuần tự
    python scripts/bench_backend.py --n 300 --concurrency 4 # 4 yêu cầu song song

Lưu ý: mỗi yêu cầu /predict thêm 1 dòng vào bảng url_history.
Kết quả ghi vào experiments/04_backend_benchmark[_c<concurrency>].json.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.url_check import InvalidURL, prepare_url  # noqa: E402
from src.inference.decision import decide  # noqa: E402


def call(method: str, url: str, body: dict | None = None, timeout: float = 30.0):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"} if data else {})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status, payload = r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        status, payload = e.code, json.loads(e.read() or b"{}")
    return status, payload, (time.perf_counter() - t0) * 1000.0


def stats(values) -> dict:
    a = np.asarray(values, dtype=float)
    return {"median": round(float(np.median(a)), 2), "p95": round(float(np.percentile(a, 95)), 2),
            "mean": round(float(a.mean()), 2), "max": round(float(a.max()), 2), "n": int(a.size)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model-dir", default=str(ROOT / "models/canon_aug"))
    ap.add_argument("--out", default=None, help="mặc định experiments/04_backend_benchmark[_cN].json")
    args = ap.parse_args()

    status, health, _ = call("GET", f"{args.server}/health")
    print("health:", status, health)
    if status != 200 or not health.get("model_loaded"):
        sys.exit("Backend chưa sẵn sàng (mô hình chưa nạp).")
    if health.get("database") != "ok":
        print("CẢNH BÁO: CSDL chưa kết nối, thời gian đo sẽ không gồm bước ghi CSDL.")

    test = pd.read_csv(ROOT / "data/processed/test.csv")
    rng = np.random.default_rng(args.seed)
    idx = [int(i) for i in rng.permutation(len(test))]
    chosen = []
    for i in idx:
        try:
            prepare_url(test["url"][i])
        except InvalidURL:
            continue
        chosen.append(i)
        if len(chosen) == args.n:
            break

    # Làm nóng (không tính)
    for i in chosen[:5]:
        call("POST", f"{args.server}/predict", {"url": test["url"][i]})

    def one(i):
        s, d, ms = call("POST", f"{args.server}/predict", {"url": test["url"][i]})
        return i, s, d, ms

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        results = list(ex.map(one, chosen))
    wall = time.perf_counter() - t0

    ok = [(i, d, ms) for i, s, d, ms in results if s == 200]
    errors = {}
    for _, s, d, _ in results:
        if s != 200:
            errors[str(s)] = errors.get(str(s), 0) + 1

    out = {
        "server": args.server, "n_requests": len(chosen), "concurrency": args.concurrency, "seed": args.seed,
        "client": {"python": platform.python_version(), "machine": platform.platform()},
        "health": health, "errors_by_status": errors,
        "roundtrip_ms": stats([ms for _, _, ms in ok]),
        "server_latency_ms": stats([d["latency_ms"] for _, d, _ in ok]),
        "throughput_req_per_s": round(len(ok) / wall, 1),
        "saved_to_db": sum(d["id"] is not None for _, d, _ in ok),
    }

    ens_path = Path(args.model_dir) / "ensemble.json"
    if ens_path.is_file() and health.get("model_kind") == "ensemble":
        ens = json.loads(ens_path.read_text())
        preds_path = ROOT / ens["source_run"] / "preds_test.npy"
        if preds_path.is_file():
            ref = np.load(preds_path)
            got = np.array([d["probability"] for _, d, _ in ok])
            r = np.array([float(ref[i]) for i, _, _ in ok])
            th = ok[0][1]["thresholds"]
            lo, hi = th["low"], th["high"]
            far = (np.abs(r - lo) > 1e-5) & (np.abs(r - hi) > 1e-5)
            lab = np.array([d["label"] for _, d, _ in ok])
            ref_lab = np.array([decide(x, lo, hi) for x in r])
            out["consistency_vs_evaluation"] = {
                "reference": str(preds_path.relative_to(ROOT)),
                "thresholds": th,
                "max_abs_diff_probability": float(np.max(np.abs(got - r))),
                "label_mismatches_excluding_near_threshold": int(np.sum((lab != ref_lab) & far)),
                "labels": {k: int((lab == k).sum()) for k in ("benign", "suspicious", "phishing")},
            }

    hist = [call("GET", f"{args.server}/history?limit=50")[2] for _ in range(20)]
    out["history_limit50_roundtrip_ms"] = stats(hist)

    name = "04_backend_benchmark" + ("" if args.concurrency == 1 else f"_c{args.concurrency}") + ".json"
    path = Path(args.out) if args.out else ROOT / "experiments" / name
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("Đã ghi", path)


if __name__ == "__main__":
    main()
