from pathlib import Path

import pandas as pd
import pytest

from backend.app.url_check import InvalidURL, is_valid_host, prepare_url
from src.data.normalize import MAX_URL_CHARS
from src.data.variants import transform

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("raw, url, model_input", [
    ("https://www.google.com/", "https://www.google.com/", "google.com/"),
    ("  HTTPS://WWW.Example.COM/Login\n", "HTTPS://WWW.Example.COM/Login", "Example.COM/Login"),  # giữ hoa/thường
    ("paypal.com.secure-login.xyz/webscr?cmd=_login", "paypal.com.secure-login.xyz/webscr?cmd=_login",
     "paypal.com.secure-login.xyz/webscr?cmd=_login"),  # không có giao thức: nhận, không tự thêm http://
    ("http://192.168.1.10:8080/admin", "http://192.168.1.10:8080/admin", "192.168.1.10:8080/admin"),
    ("http://[2001:db8::1]/a", "http://[2001:db8::1]/a", "[2001:db8::1]/a"),
    ("http://3232235777/login", "http://3232235777/login", "3232235777/login"),  # IP dạng số nguyên
    ("http://bücher.de/", "http://bücher.de/", "bücher.de/"),  # tên miền quốc tế
    ("http://user:pass@evil.com/x", "http://user:pass@evil.com/x", "user:pass@evil.com/x"),
    ("http://ex\x00am\tple.com/", "http://example.com/", "example.com/"),  # bỏ ký tự điều khiển
    ("example.com/a b", "example.com/a b", "example.com/a b"),
])
def test_accepts_and_prepares(raw, url, model_input):
    p = prepare_url(raw)
    assert p.url == url and p.model_input == model_input


@pytest.mark.parametrize("raw, code", [
    ("", "empty"), ("   \n\t", "empty"), (None, "empty"), (123, "empty"),
    ("a.com/" + "x" * MAX_URL_CHARS, "too_long"),
    ("javascript:alert(1)", "unsupported_scheme"),
    ("JavaScript:alert(1)", "unsupported_scheme"),
    ("data:text/html,<script>alert(1)</script>", "unsupported_scheme"),
    ("file:///etc/passwd", "unsupported_scheme"),
    ("mailto:a@b.com", "unsupported_scheme"),
    ("ftp://files.example.com/x", "unsupported_scheme"),
    ("http://www.", "invalid_host"),
    ("http://", "invalid_host"),
    ("hello world", "invalid_host"),
    ("localhost/admin", "invalid_host"),
    ("'example.com/login", "invalid_host"),  # dấu nháy ở đầu (gặp trong bộ dữ liệu)
    ("http://exa mple.com/", "invalid_host"),
    ("http://a..b.com/", "invalid_host"),
    ("http://[zz::1]/", "invalid_host"),
])
def test_rejects(raw, code):
    with pytest.raises(InvalidURL) as e:
        prepare_url(raw)
    assert e.value.code == code and e.value.message


def test_host_rules():
    assert is_valid_host("a.b") and is_valid_host("xn--bcher-kva.de") and is_valid_host("my_host.example.com")
    assert not is_valid_host("") and not is_valid_host("a" * 254 + ".com") and not is_valid_host("com")


def test_host_is_returned():
    assert prepare_url("HTTPS://WWW.Example.COM:8080/x").host == "www.example.com"


def test_port_and_userinfo_not_mistaken_for_scheme():
    assert prepare_url("example.com:8080/login").model_input == "example.com:8080/login"


@pytest.mark.skipif(not (ROOT / "data/processed/test.csv").is_file(), reason="chưa có data/processed/test.csv")
def test_model_input_matches_evaluation_pipeline():
    """Chuỗi backend đưa vào mô hình phải giống hệt chuỗi đã dùng khi đánh giá (cấu hình canon_aug)."""
    test = pd.read_csv(ROOT / "data/processed/test.csv")
    expected = transform("canon_aug")(test["url"]).tolist()
    n_checked = 0
    for raw, exp in zip(test["url"], expected):
        try:
            got = prepare_url(raw).model_input
        except InvalidURL:
            continue
        assert got == exp, raw
        n_checked += 1
    assert n_checked > 0.99 * len(test)
