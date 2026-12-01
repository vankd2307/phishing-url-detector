# Phát hiện URL lừa đảo (Phishing URL Detector)

Hệ thống kiểm tra một đường link có phải trang lừa đảo (phishing) hay không, **chỉ dựa vào chuỗi URL**: không truy cập vào trang, nên không có nguy cơ tải nội dung độc hại.

Mô hình kết hợp hai thành phần:

- **CNN mức ký tự** (TensorFlow/Keras), học trực tiếp từ chuỗi URL;
- **TF-IDF + Logistic Regression** (scikit-learn).

Hai mô hình cho xác suất rồi lấy trung bình: `p = 0,5 × p_CNN + 0,5 × p_TFIDF`. Kết luận chia **ba mức** theo hai ngưỡng (chọn trên tập Validation):

| Xác suất p | Kết luận |
|---|---|
| p < 0,35 | 🟢 An toàn (`benign`) |
| 0,35 ≤ p < 0,85 | 🟡 Nghi ngờ (`suspicious`) |
| p ≥ 0,85 | 🔴 Rất có thể là lừa đảo (`phishing`) |

Backend viết bằng **FastAPI**, lưu lịch sử kiểm tra vào **PostgreSQL**. Giao diện web viết bằng HTML/CSS/JavaScript thuần, do chính backend phục vụ.

## Giao diện

Kết quả kiểm tra một URL lừa đảo: kết luận, thanh điểm chia ba vùng, tách URL để thấy tên miền chính thực sự.

![Kết quả kiểm tra: rất có thể là lừa đảo](docs/images/kiem-tra-lua-dao.png)

<details>
<summary>Xem thêm: kết quả "Nghi ngờ", trang Lịch sử, trang Cách hoạt động</summary>

![Kết quả kiểm tra: nghi ngờ](docs/images/kiem-tra-nghi-ngo.png)

![Lịch sử kiểm tra](docs/images/lich-su.png)

![Cách hệ thống đánh giá một URL](docs/images/cach-hoat-dong.png)

</details>

## Kết quả trên tập Test

Dữ liệu: [Malicious URLs Dataset](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset) (Kaggle, tệp `malicious_phish.csv`). Chỉ giữ nhãn `benign` và `phishing`, còn 522.157 URL sau khi làm sạch. Dữ liệu chia 80/10/10 **theo tên miền đăng ký**: không tên miền nào có mặt ở hai tập, nên mô hình không thể học thuộc tên miền.

| Chỉ số (Test, 52.007 URL) | Giá trị |
|---|---|
| ROC-AUC / PR-AUC | 0,948 / 0,821 |
| Mức đỏ: tỉ lệ URL an toàn bị báo nhầm là lừa đảo | 1,2% |
| Mức đỏ: độ chính xác (precision) | 89,4% |
| Mức xanh: tỉ lệ URL lừa đảo bị bỏ sót | 11,8% |
| URL lừa đảo được cảnh báo (đỏ hoặc vàng) | 88,2% |
| Tỉ lệ URL rơi vào vùng nghi ngờ | 17,6% |
| Thời gian phản hồi trung vị (RTX 2050, WSL2) | ~19 ms |

Số liệu đầy đủ nằm trong [models/canon_aug/model_card.json](models/canon_aug/model_card.json). So sánh với các mô hình baseline và các lần huấn luyện khác có trong [experiments/runs_summary.md](experiments/runs_summary.md).

## Cấu trúc thư mục

```
backend/        API FastAPI (/predict, /history, /model-info, /health) và câu lệnh tạo bảng
frontend/       Giao diện web: Kiểm tra, Lịch sử, Cách hoạt động
src/            Mã dùng chung: tiền xử lý, tokenizer, đặc trưng, huấn luyện, suy luận
scripts/        Script chạy từng bước: kiểm tra dữ liệu, tiền xử lý, baseline, huấn luyện, đánh giá
models/canon_aug/  Mô hình đang dùng (CNN + TF-IDF, cấu hình, ngưỡng, model card)
experiments/    Kết quả đo (JSON) và bảng tổng hợp các lần chạy
tests/          Kiểm thử (pytest)
docs/           Tài liệu chi tiết bằng tiếng Việt
```

## Chạy nhanh (dùng mô hình có sẵn)

Yêu cầu: **Python 3.12**, **Docker** (để chạy PostgreSQL).

```bash
git clone https://github.com/vankd2307/phishing-url-detector.git
cd phishing-url-detector

# 1. Tạo môi trường ảo và cài thư viện
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate
pip install -r requirements.txt

# 2. Bật PostgreSQL
docker compose up -d db
docker compose ps            # chờ trạng thái (healthy)

# 3. Chạy backend
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Sau đó mở:

- Giao diện web: http://127.0.0.1:8000/
- Tài liệu API (Swagger): http://127.0.0.1:8000/docs

Gọi API thử:

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"url": "http://paypal.com.account-verify.example.xyz/login"}'
```

> Không có PostgreSQL thì backend vẫn chạy và vẫn trả kết quả dự đoán, chỉ không lưu được lịch sử.
>
> Trên Windows gốc, TensorFlow chỉ chạy bằng CPU. Như vậy vẫn đủ để chạy backend và suy luận.

### Biến môi trường chính

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `PHISH_MODEL_DIR` | `models/canon_aug` | Thư mục mô hình |
| `PHISH_DATABASE_URL` | `postgresql+psycopg://phishing:phishing_dev@127.0.0.1:5432/phishing` | Chuỗi kết nối CSDL |
| `PHISH_CORS_ORIGINS` | (rỗng) | Các origin được phép gọi API, cách nhau bằng dấu phẩy |
| `POSTGRES_PASSWORD` | `phishing_dev` | Mật khẩu PostgreSQL cho Docker (đặt trong tệp `.env`) |

Mật khẩu mặc định chỉ dùng khi phát triển trên máy, cổng DB chỉ mở ở `127.0.0.1`. Nếu triển khai ở nơi khác thì phải đổi mật khẩu này.

## Tải mô hình đã huấn luyện

Repo đã có sẵn mô hình đang dùng (`models/canon_aug/`). Các mô hình khác quá lớn để đưa vào git nên được đặt ở trang [Releases](https://github.com/vankd2307/phishing-url-detector/releases/tag/v1.0):

| Tệp | Nội dung |
|---|---|
| `models-canon_aug.zip` | Mô hình đang dùng (CNN + TF-IDF), giống bản trong repo |
| `models-raw.zip` | CNN đối chứng, cấu hình `raw` |
| `cnn_canon_aug-previous.zip` | CNN canon_aug bản trước |

Giải nén ở thư mục gốc của project, các tệp sẽ vào đúng thư mục `models/...`.

Backend chỉ phục vụ mô hình cấu hình `canon_aug`. Mô hình `raw` và bản `previous` dùng để đối chiếu và đánh giá, không chạy được bằng backend. Lý do: mô hình `raw` học theo dạng URL gốc nên báo nhầm rất nhiều khi người dùng thêm hoặc bớt `https://` (xem [experiments/runs_summary.md](experiments/runs_summary.md)).

Các biến môi trường ở phần trên có thể đặt như sau:

```bash
# Linux / macOS / WSL
PHISH_MODEL_KIND=cnn uvicorn backend.app.main:app --port 8000
```

```powershell
# Windows PowerShell
$env:PHISH_MODEL_KIND="cnn"; uvicorn backend.app.main:app --port 8000
```

(`PHISH_MODEL_KIND=cnn`: chỉ dùng CNN, không kết hợp TF-IDF.)

## Huấn luyện lại từ đầu

Repo **không kèm dữ liệu** và các lần chạy thử nghiệm (`experiments/runs/`) vì dung lượng quá lớn. Muốn huấn luyện lại thì làm như sau:

1. Tải `malicious_phish.csv` từ Kaggle (link ở trên) và đặt vào `data/raw/malicious_phish.csv`.
2. Chạy lần lượt:

```bash
python -m pytest -q
python -m scripts.inspect_dataset data/raw/malicious_phish.csv
python -m scripts.preprocess data/raw/malicious_phish.csv
python -m scripts.build_tokenizer canon_aug
python -m scripts.run_baselines --canon_aug
python -m scripts.train_cnn --variant canon_aug --smoke   # chạy thử vài phút
python -m scripts.train_cnn --variant canon_aug           # huấn luyện chính
python -m scripts.promote_run <tên_lần_chạy>              # đưa mô hình vào models/
python -m scripts.select_thresholds --apply               # chọn hai ngưỡng trên Validation
python -m scripts.make_model_card
```

Huấn luyện CNN bằng GPU trên Windows phải chạy trong **WSL2**, vì TensorFlow ≥ 2.11 không còn hỗ trợ GPU trên Windows gốc. Hướng dẫn chi tiết có trong [docs/cai_dat_moi_truong.md](docs/cai_dat_moi_truong.md).

## Bảo mật

- Backend **không truy cập** URL người dùng nhập, nên không có SSRF và không tải nội dung độc hại.
- Câu lệnh SQL dùng tham số hóa (SQLAlchemy).
- Có giới hạn kích thước yêu cầu và độ dài URL.
- CORS tắt mặc định.
- Trang web có Content-Security-Policy; giao diện chỉ gắn dữ liệu bằng `textContent`.
- Log không ghi lại URL người dùng kiểm tra.

**Hạn chế:** API chưa có xác thực và giới hạn tần suất gọi. Bảng lịch sử lưu nguyên URL đã kiểm tra.

## Tài liệu thêm

- [docs/backend.md](docs/backend.md): luồng xử lý, API, cơ chế hai ngưỡng, giao diện
- [docs/cai_dat_moi_truong.md](docs/cai_dat_moi_truong.md): cài môi trường Windows, WSL2, Colab

## Ghi chú

Đây là đồ án tốt nghiệp. Hệ thống chỉ là công cụ hỗ trợ cảnh báo, không đảm bảo phát hiện đúng 100%. Mọi URL nằm ở mức "Nghi ngờ" nên được người dùng kiểm tra thêm.

Mã nguồn phát hành theo giấy phép [MIT](LICENSE). Phông chữ Be Vietnam Pro và JetBrains Mono dùng theo giấy phép SIL Open Font License (xem `frontend/fonts/`).
