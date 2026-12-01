# Backend FastAPI – cấu trúc và cách chạy

## 1. Cấu trúc

```
backend/
  app/
    config.py         đọc cấu hình từ biến môi trường (PHISH_*)
    url_check.py      kiểm tra và chuẩn bị URL (mục 3.2.4)
    model_service.py  nạp mô hình một lần, dự đoán, khóa đa luồng (mục 3.2.5)
    db.py             bảng url_history, ghi/đọc lịch sử bằng SQLAlchemy Core (mục 3.3)
    schemas.py        định dạng JSON vào/ra (Pydantic)
    main.py           ứng dụng FastAPI: /predict, /history, /model-info, /health
  sql/init.sql        câu lệnh tạo bảng url_history
frontend/             giao diện web (HTML, CSS, JavaScript thuần), backend phục vụ tại "/"
  index.html, app.css, app.js, favicon.svg, fonts/ (Be Vietnam Pro, JetBrains Mono; giấy phép OFL)
docker-compose.yml    PostgreSQL 16 chạy bằng Docker
scripts/check_backend_validator.py  tỉ lệ URL trong bộ dữ liệu bị bộ kiểm tra từ chối
scripts/bench_backend.py            đo thời gian phản hồi của backend đang chạy
scripts/select_thresholds.py        chọn hai ngưỡng trên tập Validation, --apply ghi vào ensemble.json
scripts/eval_backend_path.py        chỉ số ba mức trên Test theo đường backend + phép thử trang chủ
scripts/make_model_card.py          tạo models/canon_aug/model_card.json (số liệu đã đo, hiển thị trên giao diện)
src/inference/decision.py           quy tắc ba mức, cách chọn hai ngưỡng, chỉ số ba mức (dùng chung)
tests/test_backend_*.py             kiểm thử backend
```

Luồng xử lý một yêu cầu POST /predict:

1. FastAPI kiểm tra thân yêu cầu có đúng dạng `{"url": "<chuỗi>"}` (sai thì 422, mã `invalid_request`). Middleware từ chối thân yêu cầu lớn hơn 16 KB (413).
2. `prepare_url`: chuẩn hóa (dùng chung `src/data/normalize.py` với lúc huấn luyện), kiểm tra rỗng, độ dài ≤ 2048, giao thức (chỉ http/https), host hợp lệ; sau đó `canonicalize_for_model` bỏ `http(s)://` và `www.` như cấu hình canon_aug. Sai thì 422 với mã `empty`, `too_long`, `unsupported_scheme` hoặc `invalid_host`. Backend không truy cập URL.
3. `ModelService.predict`: CNN và TF-IDF cùng nhận chuỗi đã chuẩn bị; p = 0,5 × p_CNN + 0,5 × p_TFIDF; kết luận ba mức theo hai ngưỡng trong `models/canon_aug/ensemble.json` (khóa `thresholds`): p < t_low thì `benign` (an toàn), t_low ≤ p < t_high thì `suspicious` (nghi ngờ), p ≥ t_high thì `phishing`. Hiện t_low = 0,35, t_high = 0,85.
4. Ghi một dòng vào `url_history`. Nếu CSDL lỗi, vẫn trả kết quả với `id = null` (ghi cảnh báo vào log).
5. Trả JSON: `id, url, host, registered_domain, label, probability, thresholds {low, high}, latency_ms, checked_at, model_version, components`.

Mô hình được nạp một lần trong `lifespan` khi ứng dụng khởi động. Nếu nạp lỗi (thiếu tệp, cấu hình không khớp, `ensemble.json` chưa có hai ngưỡng), ứng dụng vẫn chạy, log ghi rõ lỗi, `/predict` và `/health` trả 503.

Các endpoint: `POST /predict`, `GET /history?limit=&offset=&label=benign|suspicious|phishing`, `GET /model-info`, `GET /health`. Chức năng giải thích (`POST /explain`) đã bỏ từ 2026-11-28.

### Cơ chế hai ngưỡng

Hai ngưỡng được chọn bằng `python -m scripts.select_thresholds` chỉ trên tập Validation, theo hai ràng buộc đặt trước: mức đỏ (phishing) báo nhầm không quá 2% URL benign, mức xanh (an toàn) bỏ sót không quá 15% URL phishing; trong các cặp thỏa hai ràng buộc, chọn cặp có vùng nghi ngờ nhỏ nhất (t_high nhỏ nhất và t_low lớn nhất), được 0,346 và 0,846. Ngưỡng vận hành là cặp này làm tròn gần nhất tới 2 chữ số: 0,35 và 0,85 (nhóm chốt 2026-11-29). Làm tròn t_low lên 0,35 làm tỉ lệ bỏ sót của mức xanh trên Validation thành 15,22%, vượt ràng buộc 15% một chút; script in cảnh báo này và ghi trong `two_thresholds.json`. Đổi cấu hình bằng `--max-fpr`, `--max-fnr`, `--round-to` (4 = giữ ngưỡng tối ưu); `--apply` ghi kết quả vào `ensemble.json`, rồi khởi động lại backend. Khóa `threshold` (0,5215, ngưỡng F1 lớn nhất) vẫn còn trong `ensemble.json` chỉ để đối chiếu.

Bảng `url_history` lưu `label` ba giá trị và hai cột `threshold_low`, `threshold_high`. Bảng cũ của bản một ngưỡng được backend tự nâng cấp ở lần khởi động đầu tiên (thêm hai cột, chép giá trị `threshold` cũ sang cả hai, xóa cột cũ, nới ràng buộc nhãn); lịch sử cũ được giữ.

Phản hồi `/predict` có `host` và `registered_domain` (tên miền đăng ký, quy tắc gần đúng giống lúc chia dữ liệu) để giao diện tô sáng tên miền chính.

## 1b. Giao diện web

Mở http://127.0.0.1:8000/ sau khi chạy backend. Ba màn hình (điều hướng bằng `#/`, `#/lich-su`, `#/cach-hoat-dong`):

- **Kiểm tra**: ô nhập URL, kết luận ba mức (An toàn / Nghi ngờ / Rất có thể là lừa đảo), thanh điểm chia ba vùng theo hai ngưỡng có kim chỉ điểm của URL, phần "Link này thực chất dẫn tới đâu" tách URL thành giao thức, phần trước @, tên miền phụ, tên miền chính (tô vàng), cổng, đường dẫn. Kèm gợi ý theo quy tắc cố định (không phải kết quả mô hình): phần trước @, tên miền có ký tự ngoài ASCII (hiện dạng punycode), host là địa chỉ IP, dịch vụ cho phép ai cũng tạo trang con (danh sách tham khảo trong app.js).
- **Lịch sử**: lọc theo ba mức kết luận, phân trang 20 dòng, sao chép URL. Trên điện thoại bảng chuyển thành danh sách thẻ.
- **Cách hoạt động**: các bước xử lý, cách chọn hai ngưỡng, số liệu ba mức đã đo lấy từ `/model-info` (tệp `model_card.json`, định dạng 2), giới hạn của hệ thống.

An toàn: dữ liệu luôn gắn bằng `textContent` (không dùng innerHTML), URL không bao giờ thành liên kết bấm được, phông chữ đơn cách tắt chữ ghép để hiện đúng từng ký tự, trang có Content-Security-Policy chỉ cho nạp mã từ chính máy chủ. Phông chữ lưu ngay trong dự án nên chạy được khi không có Internet.

Tên "Soi URL" chỉ là tên hiển thị, đổi trong `frontend/index.html` (thẻ `title`, `.brand-name`) và mảng `ROUTES` trong `app.js`.

## 2. Biến môi trường

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| PHISH_MODEL_DIR | models/canon_aug | thư mục mô hình |
| PHISH_MODEL_KIND | ensemble | `ensemble` (CNN + TF-IDF) hoặc `cnn` (chỉ CNN, ngưỡng trong config.json) |
| PHISH_DATABASE_URL | postgresql+psycopg://phishing:phishing_dev@127.0.0.1:5432/phishing | chuỗi kết nối CSDL |
| PHISH_CORS_ORIGINS | (rỗng) | origin được phép gọi API từ trang web khác, cách nhau bằng dấu phẩy |
| PHISH_HISTORY_DEFAULT_LIMIT / PHISH_HISTORY_MAX_LIMIT | 50 / 200 | số bản ghi mặc định / tối đa của /history |
| PHISH_MAX_BODY_BYTES | 16384 | kích thước tối đa thân yêu cầu |
| PHISH_FRONTEND_DIR | frontend | nếu có index.html thì backend phục vụ giao diện tại `/` |

## 3. Chạy trên máy nhóm (WSL2 Ubuntu)

Mọi lệnh chạy trong `~/phishing-url-detector` với venv đã kích hoạt (`source ~/venv-tf/bin/activate`).

### 3.1 Cài thư viện
```bash
pip install -r requirements.txt
```

### 3.2 Docker
Kiểm tra `docker --version` và `docker compose version`. Nếu chưa có, chọn một trong hai cách:
- Docker Desktop cho Windows (backend WSL2), rồi bật Settings → Resources → WSL integration cho Ubuntu.
- Hoặc cài trong Ubuntu: `sudo apt install docker.io docker-compose-v2`, `sudo usermod -aG docker $USER`, đóng mở lại terminal.

### 3.3 Bật PostgreSQL
```bash
docker compose up -d db
docker compose ps          # chờ cột STATUS có (healthy)
```

### 3.4 Chạy backend
```bash
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```
Log khởi động đúng phải có hai dòng:
`Đã nạp mô hình ensemble_canon_aug_w0.5 (ensemble, hai ngưỡng 0.3500 / 0.8500) ...` và `Đã kết nối cơ sở dữ liệu ...`.

Thử từ terminal khác (hoặc mở http://127.0.0.1:8000/docs trên trình duyệt Windows):
```bash
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' \
     -d '{"url": "http://paypal.com.account-verify.example.xyz/login"}'
curl -s "http://127.0.0.1:8000/history?limit=5"
```

## 4. Bảo mật đã xử lý

- Không truy cập URL người dùng nhập (không SSRF, không tải nội dung độc hại).
- Câu lệnh SQL tham số hóa qua SQLAlchemy (test với chuỗi `'; DROP TABLE ...`).
- Giới hạn kích thước yêu cầu (413) và độ dài URL (422); giới hạn limit/offset của /history.
- CORS tắt mặc định; chỉ bật cho origin khai báo trong PHISH_CORS_ORIGINS.
- Header `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `X-Frame-Options: DENY`; trang web có thêm `Content-Security-Policy` (trừ /docs, /redoc vì Swagger UI nạp tệp từ CDN).
- Log không ghi URL (URL có thể chứa mã thông báo, thông tin cá nhân); chuỗi kết nối CSDL in ra đã che mật khẩu.
- PostgreSQL chỉ mở cổng trên 127.0.0.1; mật khẩu mặc định chỉ dùng cho phát triển.

Hạn chế: API chưa có xác thực và giới hạn tần suất gọi (rate limiting); bảng url_history lưu nguyên URL người dùng kiểm tra.
