"""Kiểm tra bộ dữ liệu Malicious URLs (Kaggle) trước khi tiền xử lý.

Chỉ đọc và thống kê, không sửa dữ liệu. Kết quả in ra màn hình và ghi JSON
để đưa vào nhật ký thực nghiệm.

Chạy:  python scripts/inspect_dataset.py data/raw/malicious_phish.csv
"""
import json
import sys
from pathlib import Path

import pandas as pd

# Số liệu ghi trong bản nháp đề cương (Bảng 5 và mục 3.1.2), dùng để đối chiếu.
DRAFT = {
    "total": 651_191,
    "benign": 428_103,
    "defacement": 96_457,
    "phishing": 94_111,
    "malware": 32_520,
    "option_a_total": 522_214,
}


def scheme_of(u: str) -> str:
    u = u.lower()
    if u.startswith("https://"):
        return "https://"
    if u.startswith("http://"):
        return "http://"
    return "(không có)"


def main(path: str) -> None:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    out: dict = {"file": str(path), "columns": list(df.columns), "rows": len(df)}

    url_col = "url" if "url" in df.columns else df.columns[0]
    label_col = "type" if "type" in df.columns else df.columns[1]
    out["url_col"], out["label_col"] = url_col, label_col

    out["missing"] = {c: int(df[c].isna().sum()) for c in df.columns}
    s = df[url_col].fillna("")
    out["blank_or_space_only"] = int((s.str.strip() == "").sum())
    out["leading_trailing_space"] = int((s != s.str.strip()).sum())

    out["label_counts"] = df[label_col].value_counts(dropna=False).to_dict()

    # Trùng lặp chính xác (giữ nguyên chuỗi)
    out["dup_rows_exact"] = int(df.duplicated([url_col, label_col]).sum())
    out["dup_urls_exact"] = int(df.duplicated(url_col).sum())
    n_lab = df.groupby(url_col)[label_col].nunique()
    conflict_urls = n_lab[n_lab > 1].index
    out["conflict_unique_urls"] = int(len(conflict_urls))
    out["conflict_rows"] = int(df[url_col].isin(conflict_urls).sum())
    pairs = (
        df[df[url_col].isin(conflict_urls)]
        .groupby(url_col)[label_col]
        .apply(lambda x: " + ".join(sorted(set(x))))
        .value_counts()
        .to_dict()
    )
    out["conflict_label_combos"] = pairs

    # Trùng sau chuẩn hóa nhẹ (strip + lower), vì bản nháp dự định chuyển chữ thường
    norm = s.str.strip().str.lower()
    out["dup_urls_after_strip_lower"] = int(norm.duplicated().sum())
    n_lab_norm = pd.Series(df[label_col].values, index=norm).groupby(level=0).nunique()
    out["conflict_unique_urls_after_strip_lower"] = int((n_lab_norm > 1).sum())

    # Phương án A: chỉ benign + phishing
    a = df[df[label_col].isin(["benign", "phishing"])]
    out["option_a_raw_rows"] = len(a)
    a = a[a[url_col].fillna("").str.strip() != ""]
    a_dedup = a.drop_duplicates([url_col, label_col])
    n_a = a_dedup.groupby(url_col)[label_col].nunique()
    a_clean = a_dedup[~a_dedup[url_col].isin(n_a[n_a > 1].index)]
    out["option_a_after_dedup_and_conflict_removal"] = {
        "rows": len(a_clean),
        "labels": a_clean[label_col].value_counts().to_dict(),
    }

    # Dấu hiệu rò rỉ nhãn: tỉ lệ có tiền tố http(s):// theo từng nhãn
    sch = pd.crosstab(df[label_col], s.map(scheme_of), normalize="index").round(4)
    out["scheme_share_by_label"] = sch.to_dict(orient="index")

    lens = s.str.len()
    out["length_by_label"] = (
        lens.groupby(df[label_col])
        .describe(percentiles=[0.5, 0.95, 0.99])
        .round(1)
        .to_dict(orient="index")
    )
    out["length_overall_pct"] = {
        q: float(lens.quantile(q)) for q in (0.5, 0.9, 0.95, 0.99, 0.999)
    }
    out["non_ascii_rows"] = int(s.map(lambda u: any(ord(c) > 127 for c in u)).sum())
    out["distinct_chars_raw"] = len(set("".join(s)))
    out["distinct_chars_lower"] = len(set("".join(norm)))

    # Đối chiếu với bản nháp
    lc = out["label_counts"]
    cmp = {
        "total": (DRAFT["total"], out["rows"]),
        **{k: (DRAFT[k], int(lc.get(k, 0))) for k in ("benign", "defacement", "phishing", "malware")},
        "option_a_total (chưa loại trùng)": (DRAFT["option_a_total"], out["option_a_raw_rows"]),
        "option_a_total (đã loại trùng + mâu thuẫn)": (
            DRAFT["option_a_total"],
            out["option_a_after_dedup_and_conflict_removal"]["rows"],
        ),
    }
    out["draft_comparison"] = {k: {"draft": d, "actual": a_, "diff": a_ - d} for k, (d, a_) in cmp.items()}

    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    dst = Path("experiments") / "00_data_inspection.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\nĐã ghi {dst}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw/malicious_phish.csv")
