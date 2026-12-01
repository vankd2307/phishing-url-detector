"""Tổng hợp mọi lần chạy trong experiments/runs thành một bảng Markdown.

    python -m scripts.summarize_runs            # in ra màn hình và ghi experiments/runs_summary.md

Quy tắc: CHỌN cấu hình theo cột "Val PR-AUC". Các cột Test chỉ để báo cáo, không dùng để chọn.
"""
import json
from pathlib import Path


def fmt(x, pct=False):
    if x is None:
        return "-"
    return (f"{x * 100:.1f}%" if pct else f"{x:.4f}").replace(".", ",")


def main() -> None:
    rows = []
    for f in sorted(Path("experiments/runs").glob("*/metrics.json")):
        if f.parent.name.startswith("smoke_"):
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        cfg = r.get("config", {})
        home = r.get("benign_homepage_test", {}).get("flagged_as_phishing@thr", {})
        rows.append({
            "run": f.parent.name,
            "variant": cfg.get("input_variant", "?"),
            "val_pr": r["val@thr"]["pr_auc"],
            "val_f1": r["val@thr"]["f1"],
            "thr": r["threshold_selected_on_val"],
            "test_f1": r["test@thr"]["f1"],
            "test_pr": r["test@thr"]["pr_auc"],
            "test_fpr": r["test@thr"]["fpr"],
            "https_fpr": r["scheme_robustness"]["full_test@thr_https_added_if_missing"]["fpr"],
            "home_domain": home.get("domain"),
            "epochs": f"{r['best_epoch']}/{r['epochs_run']}" if "best_epoch" in r else "-",
            "machine": "nhóm" if "WSL2" in r.get("env", {}).get("machine", "") else "cloud",
        })
    rows.sort(key=lambda x: (x["variant"], -x["val_pr"]))
    head = ("| Lần chạy | Cấu hình | Val PR-AUC | Val F1 | Ngưỡng | Test F1 | Test PR-AUC | Test FPR | "
            "FPR khi thêm https:// | Trang chủ 'domain' bị báo nhầm | Epoch tốt nhất/đã chạy | Máy |")
    lines = [head, "|" + "---|" * 12]
    for x in rows:
        lines.append(
            f"| {x['run']} | {x['variant']} | {fmt(x['val_pr'])} | {fmt(x['val_f1'])} | {fmt(x['thr'])} | "
            f"{fmt(x['test_f1'])} | {fmt(x['test_pr'])} | {fmt(x['test_fpr'], True)} | {fmt(x['https_fpr'], True)} | "
            f"{fmt(x['home_domain'], True)} | {x['epochs']} | {x['machine']} |")
    text = "\n".join(lines)
    print(text)
    Path("experiments/runs_summary.md").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
