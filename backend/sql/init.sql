-- Bảng lưu lịch sử kiểm tra URL. Nhãn ba mức: benign (an toàn), suspicious (nghi ngờ), phishing.
-- threshold_low, threshold_high: hai ngưỡng đã dùng để kết luận bản ghi.
-- docker-compose.yml chạy tệp này một lần khi tạo CSDL lần đầu (thư mục dữ liệu còn trống).
-- Backend cũng tự tạo bảng nếu chưa có (backend/app/db.py); tests/test_backend_db.py kiểm tra
-- hai định nghĩa khớp nhau.

CREATE TABLE IF NOT EXISTS url_history (
    id             BIGSERIAL        PRIMARY KEY,
    url            TEXT             NOT NULL,
    label          VARCHAR(10)      NOT NULL,
    probability    DOUBLE PRECISION NOT NULL,
    threshold_low  DOUBLE PRECISION NULL,
    threshold_high DOUBLE PRECISION NULL,
    latency_ms     REAL             NULL,
    model_version  VARCHAR(100)     NULL,
    checked_at     TIMESTAMPTZ      NOT NULL DEFAULT now(),
    CONSTRAINT ck_url_history_label       CHECK (label IN ('benign', 'suspicious', 'phishing')),
    CONSTRAINT ck_url_history_probability CHECK (probability >= 0 AND probability <= 1)
);

-- GET /history sắp xếp theo thời gian giảm dần
CREATE INDEX IF NOT EXISTS ix_url_history_checked_at ON url_history (checked_at DESC, id DESC);
