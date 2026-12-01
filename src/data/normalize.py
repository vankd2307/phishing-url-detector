"""Chuẩn hóa và kiểm tra URL.

Module này được dùng CHUNG cho bước tiền xử lý dữ liệu huấn luyện và cho backend
FastAPI. Mọi thay đổi ở đây phải được ghi vào nhật ký thực nghiệm, vì nó làm thay
đổi đầu vào của mô hình.

Quy tắc đã chốt (2026-10-29):
- Giữ nguyên chữ hoa/thường.
- Không tự thêm giao thức http:// (tránh lệch giữa lúc huấn luyện và lúc chạy thật).
- Không giải mã phần trăm (%xx), không chuyển punycode.
- Chỉ: chuẩn hóa Unicode NFC, bỏ ký tự điều khiển, bỏ khoảng trắng đầu/cuối.
"""
from __future__ import annotations

import re
import unicodedata
from urllib.parse import urlsplit

MAX_URL_CHARS = 2048  # giới hạn độ dài URL nhận vào (backend và tiền xử lý dùng chung)

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_IPV4 = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
_HAS_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")

# Nhãn cấp hai thường gặp dưới các ccTLD (ví dụ co.uk, com.vn, ac.jp).
# Đây là xấp xỉ của Public Suffix List, chỉ dùng để gom nhóm URL theo tên miền
# khi chia tập; không dùng làm đầu vào mô hình.
SECOND_LEVEL_LABELS = frozenset(
    "ac co com edu gov govt gob go mil net org or ne nic info biz name pro "
    "ltd plc nhs sch res int web firm gen mod police nom".split()
)


def normalize_url(raw: object) -> str:
    """Chuẩn hóa một URL thô. Trả về chuỗi rỗng nếu đầu vào không phải chuỗi."""
    if not isinstance(raw, str):
        return ""
    s = unicodedata.normalize("NFC", raw)
    s = _CONTROL_CHARS.sub("", s)
    return s.strip()


_WWW = re.compile(r"^(?i:www\d?\.)")


def canonicalize_for_model(url: str) -> str:
    """Dạng URL đưa vào mô hình ở cấu hình chính canon_aug (chốt 2026-11-05).

    Bỏ tiền tố giao thức (http://, https://, ...) và www. ở đầu, vì trong bộ dữ liệu hai
    tiền tố này phân bố lệch giữa benign và phishing do cách thu thập, không phải do bản
    chất lừa đảo. Áp dụng SAU normalize_url, giống hệt ở huấn luyện và backend.
    """
    return _WWW.sub("", _HAS_SCHEME.sub("", url, count=1), count=1)


def validate_url(url: str, max_chars: int = MAX_URL_CHARS) -> str | None:
    """Kiểm tra URL ĐÃ chuẩn hóa. Trả về None nếu hợp lệ, ngược lại trả mã lỗi."""
    if not url:
        return "empty"
    if len(url) > max_chars:
        return "too_long"
    return None


def extract_host(url: str) -> str:
    """Lấy hostname (chữ thường, bỏ cổng, bỏ user:pass@) để gom nhóm theo tên miền."""
    target = url if _HAS_SCHEME.match(url) else "http://" + url  # chỉ để phân tích cú pháp
    host = ""
    try:
        host = urlsplit(target).hostname or ""
    except ValueError:
        pass
    if not host:  # dự phòng cho URL dị dạng
        rest = target.split("://", 1)[1]
        rest = re.split(r"[/?#\\]", rest, maxsplit=1)[0]
        rest = rest.rsplit("@", 1)[-1]
        host = rest.split(":", 1)[0]
    return host.strip(".").lower()


def registered_domain(host: str) -> str:
    """Tên miền đăng ký, ví dụ video.google.co.uk -> google.co.uk; IP giữ nguyên."""
    if not host:
        return ""
    if _IPV4.match(host) or ":" in host:
        return host
    labels = [x for x in host.split(".") if x]
    if len(labels) <= 2:
        return ".".join(labels)
    tld, sld = labels[-1], labels[-2]
    if len(tld) == 2 and sld in SECOND_LEVEL_LABELS:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


def group_key(url: str) -> str:
    """Khóa nhóm dùng cho group split. URL không tách được host thành nhóm riêng."""
    dom = registered_domain(extract_host(url))
    return dom if dom else "__nohost__:" + url
