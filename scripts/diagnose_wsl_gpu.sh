#!/usr/bin/env bash
# Chẩn đoán vì sao TensorFlow trong WSL2 không nhận GPU.
# Chạy trong Ubuntu (WSL2), đã kích hoạt venv:   bash scripts/diagnose_wsl_gpu.sh
# Gửi lại toàn bộ đầu ra.

echo "== 1. GPU có hiện trong WSL2 không? (nvidia-smi chạy BÊN TRONG Ubuntu)"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
else
  echo "KHÔNG có lệnh nvidia-smi trong WSL2"
fi

echo; echo "== 2. Thư viện driver mà Windows cấp cho WSL2 (/usr/lib/wsl/lib)"
ls -l /usr/lib/wsl/lib/ 2>/dev/null | grep -E "libcuda|nvidia-smi" || echo "KHÔNG thấy libcuda trong /usr/lib/wsl/lib"

echo; echo "== 3. Phiên bản WSL kernel"
uname -r

echo; echo "== 4. Python và các gói CUDA cài qua pip (cần có khi cài tensorflow[and-cuda])"
which python; python --version
pip list 2>/dev/null | grep -iE "^tensorflow|^keras|nvidia-" || echo "KHÔNG có gói nvidia-* nào"

echo; echo "== 5. TensorFlow thấy gì"
python - <<'EOF'
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "0"
import tensorflow as tf
print("TF", tf.__version__, "| build:", {k: v for k, v in tf.sysconfig.get_build_info().items() if "cud" in k})
print("GPU:", tf.config.list_physical_devices("GPU"))
EOF

echo; echo "== 6. Thư mục làm việc"
pwd
case "$(pwd)" in /mnt/*) echo "Lưu ý: đang chạy trên ổ Windows (/mnt/...), đọc file chậm hơn ổ Linux (~).";; esac
