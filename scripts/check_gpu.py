"""Kiểm tra TensorFlow có nhận GPU không và đo tốc độ một khối CNN cỡ thật (GPU hoặc CPU).

Chạy (đã kích hoạt venv, ở Windows hoặc WSL2):   python scripts/check_gpu.py
Gửi lại toàn bộ đầu ra để ghi vào nhật ký thực nghiệm.
"""
import os
import platform
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

print("Python      :", sys.version.split()[0], "|", platform.platform())
print("TensorFlow  :", tf.__version__)
info = tf.sysconfig.get_build_info()
print("Build CUDA  :", info.get("cuda_version"), "| cuDNN:", info.get("cudnn_version"))
gpus = tf.config.list_physical_devices("GPU")
print("GPU tìm thấy:", gpus)
if not gpus:
    print("\nKHÔNG nhận GPU -> đo tốc độ trên CPU.")
    if platform.system() == "Windows":
        print("Lưu ý: từ TensorFlow 2.11, Windows gốc chỉ chạy CPU; muốn dùng GPU phải chạy trong WSL2.")
    else:
        print("Kiểm tra: (1) `nvidia-smi` trong WSL2, (2) cài `pip install \"tensorflow[and-cuda]\"`, "
              "(3) không cài driver NVIDIA bên trong WSL2.")
    print(f"Số luồng CPU: {os.cpu_count()}")
else:
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)  # không chiếm hết 4 GB VRAM ngay từ đầu
        print("Chi tiết GPU:", tf.config.experimental.get_device_details(g))
    with tf.device("/GPU:0"):
        a = tf.random.normal((2048, 2048))
        t = time.time(); _ = tf.linalg.matmul(a, a).numpy(); dt = time.time() - t
    print(f"matmul 2048x2048 trên GPU: {dt*1000:.1f} ms (lần đầu có thời gian khởi tạo)")
DEVICE = "GPU" if gpus else "CPU"

# Khối CNN gần giống Bảng 6, chỉ để đo bộ nhớ và tốc độ với batch 256
MAX_LEN, VOCAB, BATCH = 200, 300, int(os.environ.get("BATCH", 256))
# XLA (jit_compile) mặc định TẮT: lần chạy 2026-11-06 trên RTX 2050, XLA đòi cấp 48,42 / 16,27 / 4,14 GiB
# và báo hết bộ nhớ. Bật lại để so sánh:  JIT=1 python scripts/check_gpu.py
JIT = os.environ.get("JIT", "0") == "1"
print("XLA jit_compile:", JIT)
m = tf.keras.Sequential([
    tf.keras.Input((MAX_LEN,)),
    tf.keras.layers.Embedding(VOCAB, 128),
    tf.keras.layers.Conv1D(256, 5, activation="relu"),
    tf.keras.layers.MaxPooling1D(2),
    tf.keras.layers.Conv1D(256, 3, activation="relu"),
    tf.keras.layers.MaxPooling1D(2),
    tf.keras.layers.Conv1D(256, 3, activation="relu"),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(1024, activation="relu"),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])
m.compile("adam", "binary_crossentropy", jit_compile=JIT)
print("Số tham số mô hình thử:", m.count_params())
x = np.random.randint(1, VOCAB, size=(BATCH * 20, MAX_LEN))
y = np.random.randint(0, 2, size=(BATCH * 20, 1))
m.fit(x, y, batch_size=BATCH, epochs=1, verbose=0)  # khởi động
t = time.time(); m.fit(x, y, batch_size=BATCH, epochs=1, verbose=0); dt = time.time() - t
step = dt / 20
print(f"[{DEVICE}] Batch {BATCH}: {step*1000:.1f} ms/bước huấn luyện")
print(f"[{DEVICE}] Ước tính 1 epoch với 417.725 URL train: {step*417725/BATCH/60:.1f} phút")
if gpus:
    try:
        mem = tf.config.experimental.get_memory_info("GPU:0")
        print(f"VRAM đỉnh: {mem['peak']/2**20:.0f} MB")
    except Exception as e:  # không phải bản TF nào cũng hỗ trợ
        print("Không đọc được VRAM:", e)
print(f"\nKẾT LUẬN: huấn luyện được trên {DEVICE}.")
