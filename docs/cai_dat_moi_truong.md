# Cài môi trường (Windows, Python 3.12)

TensorFlow từ bản 2.11 trở đi chỉ chạy CPU trên Windows gốc; bản cuối cùng dùng
được GPU trên Windows gốc là 2.10, và bản này không hỗ trợ Python 3.12. Muốn dùng
RTX 2050 để huấn luyện thì phải chạy trong WSL2 (Linux bên trong Windows).

## A. Windows gốc, Python 3.12 (tiền xử lý, baseline, backend, giao diện, suy luận)
```
cd phishing-url-detector
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pytest -q
python -m scripts.inspect_dataset data\raw\malicious_phish.csv
python -m scripts.preprocess data\raw\malicious_phish.csv
python scripts\check_gpu.py          # sẽ báo chạy CPU và ước tính thời gian 1 epoch
```

## B. WSL2 (chỉ dùng cho bước huấn luyện CNN bằng GPU)
1. Cập nhật driver NVIDIA trên Windows. KHÔNG cài driver NVIDIA bên trong Ubuntu.
2. PowerShell (Administrator): `wsl --install -d Ubuntu-24.04`, khởi động lại máy.
3. Trong Ubuntu: `nvidia-smi` phải hiện RTX 2050.
4. Ubuntu 24.04 có sẵn Python 3.12:
   ```
   sudo apt update && sudo apt install -y python3-venv
   python3 -m venv ~/venv-phish && source ~/venv-phish/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt "tensorflow[and-cuda]"
   python scripts/check_gpu.py
   ```
   Nên để mã nguồn trong ổ Linux (`~/phishing-url-detector`), không để trong `/mnt/c/...`
   hay `/mnt/d/...`: `cp -r /mnt/d/phishing-url-detector ~/`.
5. Nếu hết bộ nhớ GPU với batch 256: `BATCH=128 python scripts/check_gpu.py`.
   XLA (jit_compile) mặc định tắt vì trên RTX 2050 nó đòi cấp quá 4 GB; muốn thử bật: `JIT=1 python scripts/check_gpu.py`.

Hai môi trường phải dùng cùng phiên bản TensorFlow để tệp `model.keras` huấn luyện
trong WSL2 nạp được ở Windows. Phiên bản cụ thể sẽ được ghi vào nhật ký sau khi cài.

### Khi WSL2 không nhận GPU
Chạy `bash scripts/diagnose_wsl_gpu.sh` trong Ubuntu rồi đối chiếu:
- Mục 1 báo không có `nvidia-smi` hoặc mục 2 không thấy `libcuda`: Windows chưa cấp GPU
  cho WSL2. Trong PowerShell: `wsl --update`, rồi `wsl --shutdown`, mở lại Ubuntu.
- Mục 4 không có gói `nvidia-*`: TensorFlow được cài bản không kèm CUDA. Chạy
  `pip install "tensorflow[and-cuda]==2.21.0"` (cùng phiên bản với Windows).
- Mục 1, 2, 4 đều ổn mà vẫn lỗi: thử `export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH`
  rồi chạy lại `python scripts/check_gpu.py`.

## C. Dự phòng: Google Colab (Runtime > Change runtime type > T4 GPU)

## D. Thứ tự chạy đến bước huấn luyện CNN
```
python -m pytest -q
python -m scripts.preprocess data/raw/malicious_phish.csv
python -m scripts.build_tokenizer canon_aug
python -m scripts.build_tokenizer raw
python -m scripts.run_baselines --canon_aug        # baseline cho cấu hình chính
python -m scripts.run_baselines                    # baseline đối chứng (raw)
python -m scripts.train_cnn --variant canon_aug --smoke   # chạy thử vài phút
python -m scripts.train_cnn --variant canon_aug           # cấu hình chính
python -m scripts.train_cnn --variant raw                 # đối chứng
```
