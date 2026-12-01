"""Kiểm thử kho lịch sử. Mặc định chạy trên SQLite trong bộ nhớ.

Để chạy thêm phần PostgreSQL thật (ví dụ CSDL của docker-compose), đặt biến môi trường:
    PHISH_TEST_DATABASE_URL=postgresql+psycopg://phishing:phishing_dev@127.0.0.1:5432/phishing
CẢNH BÁO: phần này XÓA và tạo lại bảng url_history trong CSDL đó.
"""
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sqlalchemy = pytest.importorskip("sqlalchemy")

from sqlalchemy import inspect, text  # noqa: E402

from backend.app.db import DatabaseUnavailable, HistoryRepository, make_engine, metadata  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PG_URL = os.environ.get("PHISH_TEST_DATABASE_URL")


def _add(repo, i, **kw):
    base = dict(url=f"example{i}.com/", label="benign", probability=0.1, threshold_low=0.1736,
                threshold_high=0.8918, latency_ms=1.5, model_version="t")
    base.update(kw)
    return repo.add(**base)


def _exercise(repo):
    t0 = datetime(2026, 11, 11, 3, 0, tzinfo=timezone.utc)
    a = _add(repo, 1, checked_at=t0)
    b = _add(repo, 2, checked_at=t0 + timedelta(seconds=5), label="phishing", probability=0.97)
    c = _add(repo, 3, checked_at=t0 + timedelta(seconds=5))  # cùng thời điểm với b -> xếp theo id
    total, items = repo.list(limit=10, offset=0)
    assert total == 3 and [r.id for r in items] == [c.id, b.id, a.id]
    assert items[1].label == "phishing" and items[1].probability == pytest.approx(0.97)
    assert items[0].threshold_low == pytest.approx(0.1736) and items[0].threshold_high == pytest.approx(0.8918)
    assert all(r.checked_at.tzinfo is not None for r in items)
    assert items[-1].checked_at == t0
    total, page = repo.list(limit=1, offset=1)
    assert total == 3 and [r.id for r in page] == [b.id]
    # URL chứa ký tự SQL được lưu nguyên văn (câu lệnh tham số hóa)
    evil = "example.com/'; DROP TABLE url_history; --"
    _add(repo, 4, url=evil)
    total, items = repo.list(limit=1, offset=0)
    assert total == 4 and items[0].url == evil
    # Mức "nghi ngờ" lưu và lọc được
    _add(repo, 7, label="suspicious", probability=0.5)
    total, items = repo.list(limit=10, offset=0, label="suspicious")
    assert total == 1 and items[0].label == "suspicious"
    # Ràng buộc CHECK của bảng chặn giá trị sai
    with pytest.raises(DatabaseUnavailable):
        _add(repo, 5, label="malware")
    with pytest.raises(DatabaseUnavailable):
        _add(repo, 6, probability=1.5)
    assert repo.list(limit=10, offset=0)[0] == 5


def test_sqlite_repository():
    repo = HistoryRepository(make_engine("sqlite://"))
    repo.init_schema()
    assert repo.ping()
    _exercise(repo)


def test_unreachable_database_raises_database_unavailable(tmp_path):
    repo = HistoryRepository(make_engine(f"sqlite:///{tmp_path}/khong/ton/tai/x.db"))
    assert not repo.ping()
    with pytest.raises(DatabaseUnavailable):
        repo.init_schema()
    with pytest.raises(DatabaseUnavailable):
        _add(repo, 1)
    with pytest.raises(DatabaseUnavailable):
        repo.list(limit=1, offset=0)


def test_schema_created_lazily_when_database_comes_back(tmp_path):
    missing = tmp_path / "sau"
    repo = HistoryRepository(make_engine(f"sqlite:///{missing}/x.db"))
    with pytest.raises(DatabaseUnavailable):
        _add(repo, 1)
    missing.mkdir()  # "CSDL đã bật"
    assert _add(repo, 1).id == 1


def _columns(engine):
    insp = inspect(engine)
    return {c["name"]: (type(c["type"]).__name__, c["nullable"]) for c in insp.get_columns("url_history")}


@pytest.mark.skipif(not PG_URL, reason="đặt PHISH_TEST_DATABASE_URL để kiểm thử với PostgreSQL thật")
def test_postgres_init_sql_matches_metadata_and_repository_works():
    engine = make_engine(PG_URL)
    init_sql = (ROOT / "backend/sql/init.sql").read_text(encoding="utf-8")
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS url_history"))
        conn.exec_driver_sql(init_sql)
    from_sql = _columns(engine)
    idx_sql = {i["name"] for i in inspect(engine).get_indexes("url_history")}
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE url_history"))
    metadata.create_all(engine)
    from_code = _columns(engine)
    idx_code = {i["name"] for i in inspect(engine).get_indexes("url_history")}
    assert from_sql == from_code
    assert idx_sql == idx_code == {"ix_url_history_checked_at"}
    assert from_code["id"][0] == "BIGINT" and from_code["checked_at"][0] == "TIMESTAMP"
    assert from_code["probability"][0] == "DOUBLE_PRECISION" and from_code["latency_ms"][0] == "REAL"

    # Kho lịch sử chạy được trên bảng tạo bởi init.sql
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE url_history"))
        conn.exec_driver_sql(init_sql)
    repo = HistoryRepository(engine)
    repo.init_schema()  # bảng đã có: không đổi gì
    _exercise(repo)
    with engine.connect() as conn:
        tz = conn.execute(text(
            "SELECT data_type FROM information_schema.columns "
            "WHERE table_name = 'url_history' AND column_name = 'checked_at'")).scalar_one()
    assert tz == "timestamp with time zone"
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE url_history RESTART IDENTITY"))
    engine.dispose()


OLD_SCHEMA_SQL = """
CREATE TABLE url_history (
    id BIGSERIAL PRIMARY KEY, url TEXT NOT NULL, label VARCHAR(10) NOT NULL,
    probability DOUBLE PRECISION NOT NULL, threshold DOUBLE PRECISION NULL, latency_ms REAL NULL,
    model_version VARCHAR(100) NULL, checked_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT ck_url_history_label CHECK (label IN ('phishing', 'benign')),
    CONSTRAINT ck_url_history_probability CHECK (probability >= 0 AND probability <= 1));
CREATE INDEX ix_url_history_checked_at ON url_history (checked_at DESC, id DESC);
INSERT INTO url_history (url, label, probability, threshold, latency_ms, model_version)
VALUES ('old.example.com/', 'phishing', 0.9, 0.5215, 12.0, 'ensemble_canon_aug_w0.5');
"""


@pytest.mark.skipif(not PG_URL, reason="đặt PHISH_TEST_DATABASE_URL để kiểm thử với PostgreSQL thật")
def test_postgres_migrates_single_threshold_table():
    """Bảng của bản một ngưỡng (đang có trong Docker của nhóm) được nâng cấp tự động, giữ lịch sử cũ."""
    engine = make_engine(PG_URL)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS url_history"))
        conn.exec_driver_sql(OLD_SCHEMA_SQL)
    repo = HistoryRepository(engine)
    repo.init_schema()
    cols = _columns(engine)
    assert "threshold" not in cols and {"threshold_low", "threshold_high"} <= set(cols)
    total, items = repo.list(limit=10, offset=0)
    assert total == 1 and items[0].label == "phishing"
    assert items[0].threshold_low == items[0].threshold_high == pytest.approx(0.5215)
    _add(repo, 2, label="suspicious", probability=0.5)
    with pytest.raises(DatabaseUnavailable):
        _add(repo, 3, label="malware")
    # Chạy lại lần nữa (backend khởi động lại) không đổi gì thêm
    HistoryRepository(engine).init_schema()
    assert repo.list(limit=10, offset=0)[0] == 2
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE url_history"))
    engine.dispose()

