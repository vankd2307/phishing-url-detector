"""Kiểm tra và chuẩn bị URL trước khi đưa vào mô hình (mục 3.2.4 của báo cáo).

Thứ tự xử lý:
  1. normalize_url        : Unicode NFC, bỏ ký tự điều khiển, bỏ khoảng trắng đầu/cuối
                            (dùng CHUNG với bước tiền xử lý dữ liệu huấn luyện).
  2. validate_url         : không rỗng, không dài quá MAX_URL_CHARS ký tự.
  3. Kiểm tra giao thức   : nếu URL có giao thức thì chỉ nhận http/https; từ chối các dạng
                            không phải trang web như javascript:, data:, file:, mailto:.
  4. Kiểm tra host        : host phải có dạng tên miền (ít nhất 2 nhãn) hoặc địa chỉ IP.
  5. canonicalize_for_model: bỏ http(s):// và www. ở đầu (cấu hình canon_aug, giống lúc
                            huấn luyện), rồi kiểm tra lại chuỗi rỗng.

Backend KHÔNG truy cập URL (không gửi yêu cầu mạng tới địa chỉ người dùng nhập): mô hình
chỉ phân tích chuỗi ký tự. Nhờ vậy không có nguy cơ SSRF (server-side request forgery, máy
chủ bị lợi dụng để gửi yêu cầu tới địa chỉ do kẻ tấn công chọn) và không tải nội dung độc hại.

Không chuyển chữ thường và không tự thêm http:// (khác bản nháp mục 3.2.4), vì mô hình được
huấn luyện trên URL giữ nguyên hoa/thường và dạng canon_aug đã bỏ tiền tố giao thức.
"""
from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass

from src.data.normalize import (
    MAX_URL_CHARS,
    canonicalize_for_model,
    extract_host,
    normalize_url,
    validate_url,
)

ALLOWED_SCHEMES = frozenset({"http", "https"})

_SCHEME = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.\-]*)://")
# Giao thức không có "//" (javascript:alert(1), mailto:a@b.com, ...). Liệt kê tường minh để
# không nhầm với "tenmien.com:8080/..." hay "user:pass@host".
_OPAQUE_SCHEME = re.compile(
    r"^(?:javascript|vbscript|data|file|mailto|tel|sms|about|blob|ftp|ws|wss|chrome|view-source):",
    re.IGNORECASE,
)
_IPV4_LIKE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")
_INT_IP = re.compile(r"^(?:\d+|0x[0-9a-f]+)$")  # IP viết dạng số nguyên, ví dụ 3232235777
_LABEL = re.compile(r"^[\w\-]+$")  # chữ (kể cả Unicode), số, _ và -
MAX_HOST_CHARS = 253

MESSAGES = {
    "empty": "URL rỗng.",
    "too_long": f"URL dài quá {MAX_URL_CHARS} ký tự.",
    "unsupported_scheme": "Chỉ hỗ trợ URL trang web (http hoặc https).",
    "invalid_host": "Không tách được tên miền hoặc địa chỉ IP hợp lệ từ URL.",
}


class InvalidURL(ValueError):
    def __init__(self, code: str):
        super().__init__(MESSAGES[code])
        self.code = code
        self.message = MESSAGES[code]


@dataclass(frozen=True)
class PreparedURL:
    url: str          # URL sau chuẩn hóa: lưu vào cơ sở dữ liệu và trả về cho người dùng
    model_input: str  # chuỗi đưa vào mô hình (sau canonicalize_for_model)
    host: str         # tên host, chữ thường (extract_host)


def is_valid_host(host: str) -> bool:
    if not host or len(host) > MAX_HOST_CHARS:
        return False
    if ":" in host:  # IPv6 (urlsplit đã bỏ dấu ngoặc vuông)
        try:
            ipaddress.IPv6Address(host)
            return True
        except ValueError:
            return False
    if _IPV4_LIKE.match(host) or _INT_IP.match(host):
        return True
    labels = host.split(".")
    return len(labels) >= 2 and all(_LABEL.match(x) for x in labels)


def prepare_url(raw: object) -> PreparedURL:
    """Trả về PreparedURL hoặc ném InvalidURL(code)."""
    url = normalize_url(raw)
    err = validate_url(url, MAX_URL_CHARS)
    if err is not None:
        raise InvalidURL(err)
    m = _SCHEME.match(url)
    if (m and m.group(1).lower() not in ALLOWED_SCHEMES) or (not m and _OPAQUE_SCHEME.match(url)):
        raise InvalidURL("unsupported_scheme")
    host = extract_host(url)
    if not is_valid_host(host):
        raise InvalidURL("invalid_host")
    model_input = canonicalize_for_model(url)
    if not model_input:  # ví dụ "http://www." (đã bị chặn ở bước host, kiểm tra lại cho chắc)
        raise InvalidURL("empty")
    return PreparedURL(url=url, model_input=model_input, host=host)
