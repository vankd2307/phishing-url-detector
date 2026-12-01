"""Ứng dụng FastAPI: POST /predict, GET /history, GET /model-info, GET /health.

Kết luận ba mức theo hai ngưỡng: benign (an toàn), suspicious (nghi ngờ), phishing.

Chạy từ thư mục gốc dự án:
    uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

Mô hình được nạp MỘT lần trong lifespan (cơ chế khởi động/tắt hiện hành của FastAPI, thay cho
on_event("startup") đã bị đánh dấu lỗi thời). Nếu nạp thất bại, ứng dụng vẫn chạy, ghi log lỗi
và /predict trả 503.

Các endpoint viết dạng hàm đồng bộ (def): FastAPI chạy chúng trong nhóm luồng (thread pool),
nên việc chạy mô hình và truy vấn CSDL không chặn vòng lặp sự kiện. ModelService có khóa để chỉ
một luồng chạy mô hình tại một thời điểm.
"""
from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Callable, Literal

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.app.config import Settings
from backend.app.db import DatabaseUnavailable, HistoryRepository, make_engine
from backend.app.model_service import ModelService
from backend.app.schemas import (
    ErrorResponse, HealthResponse, HistoryItem, HistoryResponse, ModelInfo, PredictRequest,
    PredictResponse, Thresholds,
)
from backend.app.url_check import InvalidURL, prepare_url
from src.data.normalize import extract_host, registered_domain

log = logging.getLogger("phishing.api")

SECURITY_HEADERS = [
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
    (b"x-frame-options", b"DENY"),
]
# Chính sách nội dung cho giao diện web: chỉ nạp mã, kiểu, phông từ chính máy chủ; không cho
# mã nhúng (inline script) chạy -> giảm thiệt hại nếu có lỗi chèn mã (XSS).
# Không áp cho /docs, /redoc vì Swagger UI của FastAPI nạp tệp từ CDN.
CSP = (b"default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
       b"font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; "
       b"form-action 'self'; frame-ancestors 'none'")
CSP_EXEMPT_PREFIXES = ("/docs", "/redoc")


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


class LimitsAndHeadersMiddleware:
    """Middleware ASGI thuần:
    - Từ chối thân yêu cầu lớn hơn max_body_bytes (413) để tránh bị gửi dữ liệu khổng lồ.
      Kiểm tra cả Content-Length lẫn số byte nhận thực tế (trường hợp gửi chunked).
    - Thêm vài header bảo mật cơ bản vào mọi phản hồi.
    """

    def __init__(self, app, max_body_bytes: int):
        self.app, self.max_body_bytes = app, max_body_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        extra = list(SECURITY_HEADERS)
        if not scope.get("path", "").startswith(CSP_EXEMPT_PREFIXES):
            extra.append((b"content-security-policy", CSP))

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                message.setdefault("headers", [])
                message["headers"] = list(message["headers"]) + extra
            await send(message)

        for name, value in scope.get("headers", []):
            if name == b"content-length":
                try:
                    too_large = int(value) > self.max_body_bytes
                except ValueError:
                    too_large = True
                if too_large:
                    return await self._reject(send_with_headers)

        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body_bytes:
                    # FastAPI chuyển tiếp HTTPException phát sinh khi đọc thân yêu cầu
                    raise _error(413, "payload_too_large", "Yêu cầu quá lớn.")
            return message

        await self.app(scope, limited_receive, send_with_headers)

    async def _reject(self, send):
        body = json.dumps({"detail": {"code": "payload_too_large", "message": "Yêu cầu quá lớn."}},
                          ensure_ascii=False).encode()
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})


def create_app(settings: Settings | None = None, *,
               model_loader: Callable[[Settings], ModelService] | None = None,
               repository: HistoryRepository | None = None) -> FastAPI:
    """model_loader, repository: chỉ truyền khi kiểm thử (thay mô hình / CSDL thật)."""
    settings = settings or Settings.from_env()
    if not logging.getLogger().handlers:
        logging.basicConfig(level=settings.log_level,
                            format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = None
        try:
            t0 = time.perf_counter()
            if model_loader is not None:
                service = model_loader(settings)
            else:
                service = ModelService.load(settings.model_dir, settings.model_kind)
            load_ms = (time.perf_counter() - t0) * 1000
            warm_ms = service.warmup()
            app.state.model = service
            log.info("Đã nạp mô hình %s (%s, hai ngưỡng %.4f / %.4f) từ %s trong %.0f ms; chạy thử %.0f ms",
                     service.version, service.kind, service.t_low, service.t_high, settings.model_dir,
                     load_ms, warm_ms)
        except Exception as e:  # không để lỗi mô hình làm sập cả ứng dụng
            log.error("KHÔNG nạp được mô hình, /predict sẽ trả 503: %s", e)

        repo = repository or HistoryRepository(make_engine(settings.database_url))
        try:
            repo.init_schema()
            log.info("Đã kết nối cơ sở dữ liệu %s", repo.engine.url.render_as_string(hide_password=True))
        except DatabaseUnavailable as e:
            log.warning("Chưa kết nối được cơ sở dữ liệu (sẽ thử lại ở mỗi yêu cầu): %s", e)
        app.state.repo = repo
        yield
        repo.dispose()

    app = FastAPI(
        title="Hệ thống phát hiện URL phishing",
        description="Đánh giá URL theo ba mức (an toàn / nghi ngờ / phishing) bằng CNN mức ký tự kết "
                    "hợp TF-IDF + Logistic Regression và hai ngưỡng chọn trên tập kiểm định. Hệ thống "
                    "chỉ phân tích chuỗi URL, không truy cập URL.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.exception_handler(RequestValidationError)
    async def _invalid_request(request: Request, exc: RequestValidationError):
        errors = [{"loc": list(e.get("loc", ())), "msg": e.get("msg"), "type": e.get("type")}
                  for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": {
            "code": "invalid_request",
            "message": 'Yêu cầu phải là JSON dạng {"url": "<chuỗi>"}; tham số truy vấn phải đúng kiểu và giới hạn.',
            "errors": errors}})

    err = {422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}}

    @app.post("/predict", response_model=PredictResponse, responses={**err, 413: {"model": ErrorResponse}},
              summary="Đánh giá một URL (an toàn / nghi ngờ / phishing) và lưu kết quả")
    def predict(body: PredictRequest, request: Request) -> PredictResponse:
        service: ModelService | None = request.app.state.model
        if service is None:
            raise _error(503, "model_unavailable", "Mô hình chưa được nạp; xem log khởi động của backend.")
        t0 = time.perf_counter()
        try:
            prepared = prepare_url(body.url)
        except InvalidURL as e:
            raise _error(422, e.code, e.message) from None
        try:
            pred = service.predict(prepared.model_input)
        except Exception:
            log.exception("Lỗi khi chạy mô hình")
            raise _error(500, "inference_error", "Lỗi khi chạy mô hình.") from None
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        checked_at, rec_id = datetime.now(timezone.utc), None
        try:
            rec = request.app.state.repo.add(
                url=prepared.url, label=pred.label, probability=pred.probability,
                threshold_low=pred.t_low, threshold_high=pred.t_high, latency_ms=latency_ms,
                model_version=service.version, checked_at=checked_at)
            rec_id, checked_at = rec.id, rec.checked_at
        except DatabaseUnavailable as e:
            log.warning("Không lưu được lịch sử, vẫn trả kết quả dự đoán: %s", e)
        # Không ghi URL vào log (URL có thể chứa mã thông báo, thông tin cá nhân)
        log.info("predict id=%s label=%s p=%.4f latency=%.1fms", rec_id, pred.label, pred.probability, latency_ms)
        return PredictResponse(
            id=rec_id, url=prepared.url, host=prepared.host,
            registered_domain=registered_domain(prepared.host),
            label=pred.label, probability=pred.probability,
            thresholds=Thresholds(low=pred.t_low, high=pred.t_high), latency_ms=latency_ms,
            checked_at=checked_at,
            model_version=service.version, components=pred.components or None)

    @app.get("/history", response_model=HistoryResponse, responses={**err},
             summary="Danh sách các lần kiểm tra đã lưu, mới nhất trước")
    def history(request: Request,
                limit: int = Query(settings.history_default_limit, ge=1, le=settings.history_max_limit,
                                   description="Số bản ghi tối đa"),
                offset: int = Query(0, ge=0, le=1_000_000_000, description="Vị trí bắt đầu (phân trang)"),
                label: Literal["benign", "suspicious", "phishing"] | None = Query(
                    None, description="Chỉ lấy một mức kết luận"),
                ) -> HistoryResponse:
        try:
            total, items = request.app.state.repo.list(limit=limit, offset=offset, label=label)
        except DatabaseUnavailable as e:
            log.warning("Không đọc được lịch sử: %s", e)
            raise _error(503, "database_unavailable", "Không kết nối được cơ sở dữ liệu.") from None
        return HistoryResponse(
            total=total, limit=limit, offset=offset,
            items=[HistoryItem(**vars(r), registered_domain=registered_domain(extract_host(r.url)))
                   for r in items])

    @app.get("/model-info", response_model=ModelInfo, responses={503: {"model": ErrorResponse}},
             summary="Thông tin và số liệu đã đo của mô hình đang phục vụ")
    def model_info(request: Request) -> ModelInfo:
        service: ModelService | None = request.app.state.model
        if service is None:
            raise _error(503, "model_unavailable", "Mô hình chưa được nạp; xem log khởi động của backend.")
        return ModelInfo(model_version=service.version, model_kind=service.kind,
                         thresholds=Thresholds(low=service.t_low, high=service.t_high),
                         threshold_rule=service.threshold_rule, w=service.w, card=service.card)

    @app.get("/health", response_model=HealthResponse, responses={503: {"model": HealthResponse}},
             summary="Trạng thái mô hình và cơ sở dữ liệu")
    def health(request: Request, response: Response) -> HealthResponse:
        service: ModelService | None = request.app.state.model
        db_ok = request.app.state.repo.ping()
        if service is None:
            response.status_code = 503
        return HealthResponse(
            status="ok" if service is not None and db_ok else "degraded",
            model_loaded=service is not None,
            model_kind=service.kind if service else None,
            model_version=service.version if service else None,
            database="ok" if db_ok else "unavailable")

    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins),
                           allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
    app.add_middleware(LimitsAndHeadersMiddleware, max_body_bytes=settings.max_body_bytes)

    fe = settings.frontend_dir
    if fe is not None and (fe / "index.html").is_file():
        app.mount("/", StaticFiles(directory=fe, html=True), name="frontend")  # khai báo SAU các API
    else:
        @app.get("/", include_in_schema=False)
        def root():
            return {"service": app.title, "docs": "/docs", "health": "/health"}

    return app


app = create_app()
