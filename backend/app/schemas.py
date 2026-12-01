"""Định dạng dữ liệu vào/ra của API (Pydantic v2). FastAPI dùng các lớp này để kiểm tra yêu
cầu và sinh tài liệu Swagger tại /docs."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# Ba mức kết luận: benign = An toàn, suspicious = Nghi ngờ, phishing = Rất có thể là phishing
Label = Literal["benign", "suspicious", "phishing"]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    url: str = Field(description="URL cần kiểm tra. Hệ thống không truy cập URL này.",
                     examples=["http://example-login-verify.com/account"])


class Components(BaseModel):
    cnn: float = Field(description="Xác suất phishing của CNN mức ký tự")
    tfidf: float = Field(description="Xác suất phishing của TF-IDF + Logistic Regression")


class Thresholds(BaseModel):
    low: float = Field(description="Điểm < low: an toàn (benign)")
    high: float = Field(description="Điểm ≥ high: rất có thể là phishing; low ≤ điểm < high: nghi ngờ")


class PredictResponse(BaseModel):
    id: int | None = Field(description="Mã bản ghi trong url_history; null nếu không lưu được vào CSDL")
    url: str = Field(description="URL sau chuẩn hóa")
    host: str = Field(description="Tên host (chữ thường)")
    registered_domain: str = Field(description="Tên miền đăng ký, ví dụ secure-login.xyz (quy tắc gần đúng)")
    label: Label = Field(description="benign (an toàn), suspicious (nghi ngờ) hoặc phishing")
    probability: float = Field(ge=0, le=1, description="Điểm phishing của mô hình kết hợp")
    thresholds: Thresholds
    latency_ms: float = Field(description="Thời gian kiểm tra URL và suy luận (không gồm ghi CSDL), mili giây")
    checked_at: datetime
    model_version: str = Field(description="Lần chạy thực nghiệm đã tạo ra mô hình đang phục vụ")
    components: Components | None = Field(default=None, description="Xác suất của từng thành phần (mô hình kết hợp)")


class HistoryItem(BaseModel):
    id: int
    url: str
    registered_domain: str | None = None
    label: Label
    probability: float
    threshold_low: float | None = None
    threshold_high: float | None = None
    latency_ms: float | None = None
    model_version: str | None = None
    checked_at: datetime


class HistoryResponse(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[HistoryItem]


class ModelInfo(BaseModel):
    model_version: str
    model_kind: str
    thresholds: Thresholds
    threshold_rule: dict | None = Field(
        default=None, description="Cách chọn hai ngưỡng, ví dụ {max_fpr_red, max_fnr_green, selected_on}")
    w: float | None = Field(description="Trọng số của CNN trong công thức kết hợp")
    card: dict | None = Field(description="Số liệu đã đo (models/<cấu hình>/model_card.json); null nếu chưa tạo")


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_kind: str | None
    model_version: str | None
    database: Literal["ok", "unavailable"]


class ErrorDetail(BaseModel):
    code: str = Field(description="Mã lỗi để giao diện xử lý, ví dụ invalid_host, model_unavailable")
    message: str = Field(description="Thông báo cho người dùng (tiếng Việt)")
    errors: list[dict] | None = Field(default=None, description="Chi tiết lỗi định dạng yêu cầu (nếu có)")


class ErrorResponse(BaseModel):
    detail: ErrorDetail
