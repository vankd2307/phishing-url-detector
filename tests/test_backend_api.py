"""Kiểm thử API bằng TestClient của FastAPI, với mô hình giả và SQLite trong bộ nhớ.

Đặt PHISH_TEST_DATABASE_URL (xem tests/test_backend_db.py) để chạy thêm một lượt với PostgreSQL thật.
"""
import os
from datetime import datetime

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import text  # noqa: E402

from backend.app.config import Settings  # noqa: E402
from backend.app.db import HistoryRepository, make_engine  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from backend.app.model_service import ModelLoadError, ModelService  # noqa: E402

PG_URL = os.environ.get("PHISH_TEST_DATABASE_URL")
T_LOW, T_HIGH = 0.1736, 0.8918


class Recorder:
    """Mô hình giả: trả xác suất cố định và ghi lại chuỗi được đưa vào."""

    def __init__(self, value):
        self.value, self.inputs = value, []

    def predict_proba(self, urls):
        self.inputs.extend(urls)
        return np.full(len(urls), self.value)


def _client(service=None, repo=None, loader=None, **settings_kw):
    settings = Settings(frontend_dir=None, database_url="sqlite://", **settings_kw)
    if loader is None:
        svc = service or ModelService("ensemble", T_LOW, T_HIGH, "ensemble_canon_aug_w0.5",
                                      Recorder(0.9), Recorder(0.3), 0.5)
        loader = lambda s: svc  # noqa: E731
    repo = repo or HistoryRepository(make_engine("sqlite://"))
    return TestClient(create_app(settings, model_loader=loader, repository=repo))


@pytest.fixture(params=["sqlite"] + (["postgres"] if PG_URL else []))
def repo(request):
    if request.param == "sqlite":
        yield HistoryRepository(make_engine("sqlite://"))
        return
    engine = make_engine(PG_URL)
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS url_history"))
    r = HistoryRepository(engine)
    yield r
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS url_history"))
    engine.dispose()


def test_predict_returns_result_and_saves(repo):
    cnn, tfidf = Recorder(0.9), Recorder(0.3)
    svc = ModelService("ensemble", T_LOW, T_HIGH, "ensemble_canon_aug_w0.5", cnn, tfidf, 0.5)
    with _client(svc, repo) as c:
        r = c.post("/predict", json={"url": "  HTTPS://WWW.Example.COM/Login\n"})
        assert r.status_code == 200
        d = r.json()
        assert d["url"] == "HTTPS://WWW.Example.COM/Login"          # URL sau chuẩn hóa, giữ hoa/thường
        assert cnn.inputs[-1] == tfidf.inputs[-1] == "Example.COM/Login"  # đầu vào mô hình (canon_aug)
        assert d["probability"] == pytest.approx(0.6) and d["label"] == "suspicious"   # 0,1736 ≤ 0,6 < 0,8918
        assert d["thresholds"] == {"low": T_LOW, "high": T_HIGH} and d["model_version"] == "ensemble_canon_aug_w0.5"
        assert d["components"] == {"cnn": 0.9, "tfidf": 0.3}
        assert d["latency_ms"] >= 0 and isinstance(d["id"], int)
        assert datetime.fromisoformat(d["checked_at"].replace("Z", "+00:00")).tzinfo is not None

        h = c.get("/history").json()
        assert h["total"] == 1 and h["items"][0]["id"] == d["id"]
        assert h["items"][0]["url"] == d["url"] and h["items"][0]["probability"] == pytest.approx(0.6)
        assert h["items"][0]["label"] == "suspicious"
        assert (h["items"][0]["threshold_low"], h["items"][0]["threshold_high"]) == (T_LOW, T_HIGH)


@pytest.mark.parametrize("p, label", [
    (0.0, "benign"), (0.17359, "benign"), (0.1736, "suspicious"), (0.5, "suspicious"),
    (0.89179, "suspicious"), (0.8918, "phishing"), (1.0, "phishing"),
])
def test_three_state_boundaries(p, label):
    svc = ModelService("ensemble", T_LOW, T_HIGH, "t", Recorder(p), Recorder(p), 0.5)
    with _client(svc) as c:
        d = c.post("/predict", json={"url": "a.com"}).json()
    assert d["label"] == label


def test_cnn_only_single_threshold_has_no_gray_zone():
    svc = ModelService("cnn", 0.5, 0.5, "t", Recorder(0.5))
    with _client(svc) as c:
        d = c.post("/predict", json={"url": "a.com"}).json()
    assert d["label"] == "phishing" and d["components"] is None and d["thresholds"] == {"low": 0.5, "high": 0.5}


@pytest.mark.parametrize("url, code", [
    ("", "empty"), ("   ", "empty"), ("javascript:alert(1)", "unsupported_scheme"),
    ("http://www.", "invalid_host"), ("x" * 3000 + ".com", "too_long"),
])
def test_invalid_url_is_rejected_and_not_saved(url, code):
    with _client() as c:
        r = c.post("/predict", json={"url": url})
        assert r.status_code == 422 and r.json()["detail"]["code"] == code
        assert c.get("/history").json()["total"] == 0


@pytest.mark.parametrize("body", [{}, {"url": 123}, {"url": None}, {"url": "a.com", "x": 1}, [1, 2]])
def test_malformed_request(body):
    with _client() as c:
        r = c.post("/predict", json=body)
    assert r.status_code == 422 and r.json()["detail"]["code"] == "invalid_request"


def test_non_json_body():
    with _client() as c:
        r = c.post("/predict", content=b"url=a.com", headers={"content-type": "application/x-www-form-urlencoded"})
    assert r.status_code == 422


def test_model_not_loaded_returns_503_but_history_works():
    def broken(settings):
        raise ModelLoadError("thiếu model.keras")
    with _client(loader=broken) as c:
        r = c.post("/predict", json={"url": "a.com"})
        assert r.status_code == 503 and r.json()["detail"]["code"] == "model_unavailable"
        h = c.get("/health")
        assert h.status_code == 503 and h.json()["model_loaded"] is False
        assert c.get("/history").status_code == 200


def test_database_down_still_predicts(tmp_path):
    repo = HistoryRepository(make_engine(f"sqlite:///{tmp_path}/khong/co/x.db"))
    with _client(repo=repo) as c:
        r = c.post("/predict", json={"url": "a.com"})
        assert r.status_code == 200 and r.json()["id"] is None and r.json()["label"] == "suspicious"
        r = c.get("/history")
        assert r.status_code == 503 and r.json()["detail"]["code"] == "database_unavailable"
        h = c.get("/health")
        assert h.status_code == 200 and h.json() == {
            "status": "degraded", "model_loaded": True, "model_kind": "ensemble",
            "model_version": "ensemble_canon_aug_w0.5", "database": "unavailable"}


def test_history_pagination_and_limits(repo):
    with _client(repo=repo, history_default_limit=3, history_max_limit=4) as c:
        ids = [c.post("/predict", json={"url": f"site{i}.com/"}).json()["id"] for i in range(5)]
        h = c.get("/history").json()
        assert h["total"] == 5 and h["limit"] == 3 and [x["id"] for x in h["items"]] == ids[::-1][:3]
        h = c.get("/history", params={"limit": 2, "offset": 4}).json()
        assert [x["id"] for x in h["items"]] == [ids[0]]
        assert c.get("/history", params={"offset": 99}).json()["items"] == []
        for bad in ({"limit": 0}, {"limit": 5}, {"offset": -1}, {"limit": "abc"}):
            r = c.get("/history", params=bad)
            assert r.status_code == 422 and r.json()["detail"]["code"] == "invalid_request"


def test_sql_injection_text_is_stored_verbatim(repo):
    evil = "example.com/login?id=1';DROP TABLE url_history;--"
    with _client(repo=repo) as c:
        assert c.post("/predict", json={"url": evil}).status_code == 200
        h = c.get("/history").json()
    assert h["total"] == 1 and h["items"][0]["url"] == evil


def test_body_size_limit():
    with _client(max_body_bytes=2048) as c:
        big = b'{"url": "' + b"a" * 5000 + b'.com"}'
        r = c.post("/predict", content=big, headers={"content-type": "application/json"})
        assert r.status_code == 413 and r.json()["detail"]["code"] == "payload_too_large"

        def chunks():  # gửi kiểu chunked, không có Content-Length
            yield b'{"url": "'
            for _ in range(10):
                yield b"a" * 500
            yield b'.com"}'
        r = c.post("/predict", content=chunks(), headers={"content-type": "application/json"})
        assert r.status_code == 413
        assert c.get("/history").json()["total"] == 0


def test_inference_error_returns_500():
    calls = {"n": 0}

    class FailAfterWarmup(Recorder):
        def predict_proba(self, urls):
            calls["n"] += 1
            if calls["n"] > 1:
                raise ValueError("lỗi")
            return super().predict_proba(urls)
    svc = ModelService("cnn", 0.5, 0.5, "t", FailAfterWarmup(0.1))
    with _client(svc) as c:
        r = c.post("/predict", json={"url": "a.com"})
    assert r.status_code == 500 and r.json()["detail"]["code"] == "inference_error"


def test_security_headers_and_cors_off_by_default():
    with _client() as c:
        r = c.post("/predict", json={"url": "a.com"}, headers={"Origin": "http://evil.example"})
    assert r.headers["x-content-type-options"] == "nosniff" and r.headers["x-frame-options"] == "DENY"
    assert "access-control-allow-origin" not in r.headers


def test_cors_when_configured():
    with _client(cors_origins=("http://localhost:5500",)) as c:
        ok = c.options("/predict", headers={"Origin": "http://localhost:5500",
                                            "Access-Control-Request-Method": "POST"})
        bad = c.options("/predict", headers={"Origin": "http://evil.example",
                                             "Access-Control-Request-Method": "POST"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5500"
    assert "access-control-allow-origin" not in bad.headers


def test_openapi_lists_endpoints():
    with _client() as c:
        paths = c.get("/openapi.json").json()["paths"]
    assert {"/predict", "/history", "/health", "/model-info"} <= set(paths)
    assert "/explain" not in paths   # chức năng giải thích đã bỏ (2026-11-28)


class ByKeyword:
    """Mô hình giả: 0,95 nếu chuỗi chứa 'bad', 0,5 nếu chứa 'odd', ngược lại 0,1."""

    def predict_proba(self, urls):
        return np.array([0.95 if "bad" in u else 0.5 if "odd" in u else 0.1 for u in urls])


def test_predict_returns_host_and_registered_domain():
    with _client() as c:
        d = c.post("/predict", json={"url": "HTTPS://WWW.PayPal.com.secure-login.xyz/a"}).json()
    assert d["host"] == "www.paypal.com.secure-login.xyz" and d["registered_domain"] == "secure-login.xyz"


def test_history_label_filter_and_domain(repo):
    svc = ModelService("ensemble", T_LOW, T_HIGH, "t", ByKeyword(), ByKeyword(), 0.5)
    with _client(svc, repo) as c:
        for u in ("good1.com/", "bad1.com/", "good2.co.uk/x", "bad2.com/", "odd.com/"):
            c.post("/predict", json={"url": u})
        allh = c.get("/history").json()
        ph = c.get("/history", params={"label": "phishing"}).json()
        bn = c.get("/history", params={"label": "benign"}).json()
        su = c.get("/history", params={"label": "suspicious"}).json()
        assert c.get("/history", params={"label": "malware"}).status_code == 422
    assert allh["total"] == 5 and ph["total"] == 2 and bn["total"] == 2 and su["total"] == 1
    assert su["items"][0]["url"] == "odd.com/"
    assert [x["url"] for x in ph["items"]] == ["bad2.com/", "bad1.com/"]
    assert {x["registered_domain"] for x in bn["items"]} == {"good1.com", "good2.co.uk"}


def test_model_info():
    card = {"model_version": "ensemble_canon_aug_w0.5", "test": {"f1": 0.7268}}
    svc = ModelService("ensemble", T_LOW, T_HIGH, "ensemble_canon_aug_w0.5", Recorder(0.9), Recorder(0.3), 0.5,
                       card=card)
    with _client(svc) as c:
        d = c.get("/model-info").json()
    assert d == {"model_version": "ensemble_canon_aug_w0.5", "model_kind": "ensemble",
                 "thresholds": {"low": T_LOW, "high": T_HIGH}, "threshold_rule": None, "w": 0.5, "card": card}

    def broken(settings):
        raise ModelLoadError("x")
    with _client(loader=broken) as c:
        assert c.get("/model-info").status_code == 503


def test_frontend_served_with_csp(tmp_path):
    (tmp_path / "index.html").write_text("<!doctype html><title>t</title>", encoding="utf-8")
    settings = Settings(frontend_dir=tmp_path, database_url="sqlite://")
    svc = ModelService("cnn", 0.5, 0.5, "t", Recorder(0.1))
    app = create_app(settings, model_loader=lambda s: svc, repository=HistoryRepository(make_engine("sqlite://")))
    with TestClient(app) as c:
        r = c.get("/")
        assert r.status_code == 200 and "<title>t</title>" in r.text
        assert "script-src 'self'" in r.headers["content-security-policy"]
        assert "content-security-policy" not in c.get("/docs").headers
        # API vẫn hoạt động khi giao diện được gắn tại "/"
        assert c.post("/predict", json={"url": "a.com"}).status_code == 200
        assert c.get("/health").status_code == 200
