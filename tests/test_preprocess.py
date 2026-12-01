import random

import pandas as pd
import pytest

from src.data.clean import clean_option_a
from src.data.normalize import (
    extract_host,
    group_key,
    normalize_url,
    registered_domain,
    validate_url,
)
from src.data.split import split_report, stratified_group_split


# ---------- normalize ----------
def test_normalize_keeps_case_and_scheme():
    assert normalize_url("  HTTP://PayPal.com/Login\n") == "HTTP://PayPal.com/Login"
    assert normalize_url("google.com") == "google.com"  # không tự thêm http://


def test_normalize_removes_control_chars_and_nfc():
    assert normalize_url("a\tb\x00c") == "abc"
    decomposed = "việt.vn"  # 'ệ' dạng tổ hợp
    assert normalize_url(decomposed) == "việt.vn"


def test_normalize_non_string():
    assert normalize_url(None) == "" and normalize_url(3.5) == ""


def test_validate():
    assert validate_url("") == "empty"
    assert validate_url("a" * 3000) == "too_long"
    assert validate_url("google.com") is None


@pytest.mark.parametrize(
    "url,host,dom",
    [
        ("https://video.google.co.uk:80/videoplay?x=1#y", "video.google.co.uk", "google.co.uk"),
        ("mail.example.com/inbox", "mail.example.com", "example.com"),
        ("http://user:pw@login.paypal.com.evil.ru/x", "login.paypal.com.evil.ru", "evil.ru"),
        ("http://192.168.1.10:8080/a", "192.168.1.10", "192.168.1.10"),
        ("abc.com.vn/tin-tuc", "abc.com.vn", "abc.com.vn"),
        ("WWW.Example.ORG", "www.example.org", "example.org"),
    ],
)
def test_host_and_domain(url, host, dom):
    assert extract_host(url) == host
    assert registered_domain(host) == dom


def test_group_key_fallback_unique():
    assert group_key("///").startswith("__nohost__:")


# ---------- clean ----------
def _toy():
    rows = [
        ("google.com", "benign"),
        ("google.com", "benign"),             # trùng chính xác
        ("http://bad.xyz/a", "phishing"),
        ("http://bad.xyz/a", "benign"),       # mâu thuẫn -> bỏ cả hai
        ("http://evil.ru/p", "phishing"),
        ("http://evil.ru/p", "malware"),      # phishing+malware -> giữ dòng phishing
        ("http://x.com/d", "defacement"),
        ("  Google.com ", "benign"),          # khác hoa/thường -> URL khác, giữ
        ("", "phishing"),                     # rỗng -> bỏ
        ("http://site.vn/\t", "benign"),      # sau chuẩn hóa = http://site.vn/
        ("http://site.vn/", "benign"),        # -> trùng với dòng trên
    ]
    return pd.DataFrame(rows, columns=["url", "type"])


def test_clean_option_a():
    clean, st = clean_option_a(_toy())
    assert st["3_conflict_unique_urls"] == 1
    assert st["3_dropped_conflict_rows"] == 2
    assert set(clean["url"]) == {"google.com", "Google.com", "http://evil.ru/p", "http://site.vn/"}
    assert clean.set_index("url").loc["http://evil.ru/p", "label"] == 1
    assert st["5_dropped_duplicates"] == 2
    assert st["6_final_counts"] == {"benign(0)": 3, "phishing(1)": 1}
    assert not clean["url"].duplicated().any()


def test_clean_rejects_unknown_columns_or_labels():
    with pytest.raises(ValueError):
        clean_option_a(pd.DataFrame({"link": ["a"], "type": ["benign"]}))
    with pytest.raises(ValueError):
        clean_option_a(pd.DataFrame({"url": ["a"], "type": ["spam"]}))


# ---------- split ----------
def test_stratified_group_split_no_domain_leak():
    rng = random.Random(0)
    rows = []
    for i in range(3000):
        lab = 1 if i % 5 == 0 else 0
        n = rng.choice([1, 1, 1, 2, 3, 8])
        for j in range(n):
            rows.append((f"http://d{i}.com/p{j}", lab, f"d{i}.com"))
    df = pd.DataFrame(rows, columns=["url", "label", "domain"])
    tr, va, te = stratified_group_split(df)
    rep = split_report(tr, va, te)
    assert all(v == 0 for v in rep["domain_overlap"].values())
    assert len(tr) + len(va) + len(te) == len(df)
    for name in ("train", "val", "test"):
        assert abs(rep["splits"][name]["phishing_rate"] - df["label"].mean()) < 0.02
    assert abs(rep["splits"]["test"]["share_of_total"] - 0.10) < 0.02
    assert abs(rep["splits"]["val"]["share_of_total"] - 0.10) < 0.02
