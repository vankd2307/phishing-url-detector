"""Lưu và đọc lịch sử kiểm tra URL (bảng url_history, mục 3.3 của báo cáo).

Dùng SQLAlchemy Core (không dùng ORM) với trình điều khiển psycopg 3 cho PostgreSQL. Cùng mã
chạy được với SQLite (dùng trong kiểm thử). Câu lệnh đều tham số hóa qua SQLAlchemy, không ghép
chuỗi SQL, nên URL chứa ký tự đặc biệt (', ;, --) không gây SQL injection.

Bảng tương ứng với backend/sql/init.sql (tệp này được docker-compose chạy khi tạo CSDL lần đầu);
tests/test_backend_db.py kiểm tra hai định nghĩa khớp nhau.

Nếu CSDL không kết nối được, các hàm ném DatabaseUnavailable; backend vẫn trả kết quả dự đoán
nhưng không lưu được (id = null), còn /history trả 503. Bảng được tạo lại tự động (nếu chưa có)
ở lần kết nối thành công tiếp theo, nên có thể bật PostgreSQL sau backend.

Di trú bảng cũ (bản một ngưỡng, có cột threshold và nhãn chỉ gồm phishing/benign): trên
PostgreSQL, lần kết nối đầu tiên tự thêm hai cột threshold_low, threshold_high, chép giá trị
threshold cũ sang cả hai cột (bản ghi cũ được kết luận bằng một ngưỡng, tức hai ngưỡng bằng nhau),
xóa cột threshold và nới ràng buộc nhãn sang ba giá trị. Dữ liệu lịch sử cũ được giữ nguyên.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy import (
    BigInteger, CheckConstraint, Column, DateTime, Double, Float, Index, Integer, MetaData,
    String, Table, Text, create_engine, func, inspect, select, text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.pool import StaticPool

log = logging.getLogger("phishing.db")

metadata = MetaData()
LABEL_CHECK = "label IN ('benign', 'suspicious', 'phishing')"

url_history = Table(
    "url_history",
    metadata,
    # BIGSERIAL trên PostgreSQL; SQLite chỉ tự tăng với kiểu INTEGER PRIMARY KEY
    Column("id", BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True),
    Column("url", Text, nullable=False),
    Column("label", String(10), nullable=False),
    Column("probability", Double, nullable=False),
    Column("threshold_low", Double, nullable=True),
    Column("threshold_high", Double, nullable=True),
    Column("latency_ms", Float(precision=24), nullable=True),  # REAL
    Column("model_version", String(100), nullable=True),
    Column("checked_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint(LABEL_CHECK, name="ck_url_history_label"),
    CheckConstraint("probability >= 0 AND probability <= 1", name="ck_url_history_probability"),
)
Index("ix_url_history_checked_at", url_history.c.checked_at.desc(), url_history.c.id.desc())


class DatabaseUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class HistoryRecord:
    id: int
    url: str
    label: str
    probability: float
    threshold_low: float | None
    threshold_high: float | None
    latency_ms: float | None
    model_version: str | None
    checked_at: datetime


def _as_utc(dt: datetime) -> datetime:
    # SQLite không lưu múi giờ: giá trị ghi vào luôn là UTC nên gắn lại UTC khi đọc
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def make_engine(database_url: str) -> Engine:
    if database_url.startswith("sqlite"):
        kwargs = {"connect_args": {"check_same_thread": False}}
        if ":memory:" in database_url or database_url in ("sqlite://", "sqlite:///"):
            kwargs["poolclass"] = StaticPool  # mọi luồng dùng chung 1 CSDL trong bộ nhớ
        return create_engine(database_url, **kwargs)
    connect_args = {"connect_timeout": 3} if database_url.startswith("postgresql") else {}
    return create_engine(database_url, pool_pre_ping=True, pool_size=5, max_overflow=5,
                         pool_timeout=5, connect_args=connect_args)


class HistoryRepository:
    def __init__(self, engine: Engine):
        self.engine = engine
        self._schema_ready = False
        self._schema_lock = threading.Lock()

    def _ensure_schema(self) -> None:
        if self._schema_ready:
            return
        with self._schema_lock:
            if not self._schema_ready:
                metadata.create_all(self.engine, checkfirst=True)  # không xóa/sửa bảng đã có
                if self.engine.dialect.name == "postgresql":
                    self._migrate_single_threshold_table()
                self._schema_ready = True

    def _migrate_single_threshold_table(self) -> None:
        """Nâng bảng url_history của bản một ngưỡng lên lược đồ hai ngưỡng (xem đầu tệp)."""
        with self.engine.begin() as conn:
            insp = inspect(conn)
            cols = {c["name"] for c in insp.get_columns("url_history")}
            checks = {c["name"]: c.get("sqltext", "") for c in insp.get_check_constraints("url_history")}
            steps = []
            for col in ("threshold_low", "threshold_high"):
                if col not in cols:
                    steps.append(f"ALTER TABLE url_history ADD COLUMN {col} DOUBLE PRECISION NULL")
            if "threshold" in cols:
                steps.append("UPDATE url_history SET threshold_low = threshold, threshold_high = threshold "
                             "WHERE threshold_low IS NULL AND threshold_high IS NULL")
                steps.append("ALTER TABLE url_history DROP COLUMN threshold")
            if "suspicious" not in str(checks.get("ck_url_history_label", "suspicious")):
                steps.append("ALTER TABLE url_history DROP CONSTRAINT ck_url_history_label")
                steps.append(f"ALTER TABLE url_history ADD CONSTRAINT ck_url_history_label CHECK ({LABEL_CHECK})")
            for sql in steps:
                conn.execute(text(sql))
        if steps:
            log.warning("Đã nâng bảng url_history lên lược đồ hai ngưỡng (%d bước); lịch sử cũ được giữ.",
                        len(steps))

    def init_schema(self) -> None:
        try:
            self._ensure_schema()
        except SQLAlchemyError as e:
            raise DatabaseUnavailable(_short(e)) from e

    def ping(self) -> bool:
        try:
            with self.engine.connect() as conn:
                conn.execute(select(1))
            return True
        except SQLAlchemyError:
            return False

    def add(self, *, url: str, label: str, probability: float, threshold_low: float | None,
            threshold_high: float | None, latency_ms: float | None, model_version: str | None,
            checked_at: datetime | None = None) -> HistoryRecord:
        checked_at = _as_utc(checked_at or datetime.now(timezone.utc))
        values = dict(url=url, label=label, probability=probability, threshold_low=threshold_low,
                      threshold_high=threshold_high, latency_ms=latency_ms, model_version=model_version,
                      checked_at=checked_at)
        try:
            self._ensure_schema()
            with self.engine.begin() as conn:
                new_id = conn.execute(url_history.insert().values(**values)
                                      .returning(url_history.c.id)).scalar_one()
        except SQLAlchemyError as e:
            raise DatabaseUnavailable(_short(e)) from e
        return HistoryRecord(id=int(new_id), **values)

    def list(self, limit: int, offset: int, label: str | None = None) -> tuple[int, list[HistoryRecord]]:
        """Tổng số bản ghi (theo bộ lọc) và một trang bản ghi, mới nhất trước."""
        q = select(url_history)
        count_q = select(func.count()).select_from(url_history)
        if label is not None:
            q = q.where(url_history.c.label == label)
            count_q = count_q.where(url_history.c.label == label)
        q = (q.order_by(url_history.c.checked_at.desc(), url_history.c.id.desc())
             .limit(limit).offset(offset))
        try:
            self._ensure_schema()
            with self.engine.connect() as conn:
                total = conn.execute(count_q).scalar_one()
                rows = conn.execute(q).mappings().all()
        except SQLAlchemyError as e:
            raise DatabaseUnavailable(_short(e)) from e
        items = [HistoryRecord(**{**dict(r), "checked_at": _as_utc(r["checked_at"])}) for r in rows]
        return int(total), items

    def dispose(self) -> None:
        self.engine.dispose()


def _short(e: Exception) -> str:
    # Thông báo ngắn cho log, không kèm câu SQL hay tham số (có thể chứa URL người dùng)
    msg = str(getattr(e, "orig", None) or e).strip().splitlines()
    return f"{type(e).__name__}: {msg[0] if msg else ''}"[:300]
