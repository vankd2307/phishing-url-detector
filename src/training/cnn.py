"""Mô hình CNN mức ký tự (Bảng 6 trong báo cáo, bản đã chỉnh).

Input (MAX_LEN token ID)
 -> Embedding(vocab_size, 128)
 -> Conv1D(256, 5, ReLU) -> MaxPooling1D(2)
 -> Conv1D(256, 3, ReLU) -> MaxPooling1D(2)
 -> Conv1D(256, 3, ReLU)
 -> Flatten -> Dense(1024, ReLU) -> Dropout(0.5)
 -> Dense(1, Sigmoid)      # xác suất URL là phishing

Số bộ lọc 256 và chiều Embedding 128 theo bài báo gốc; kernel lớp Conv1D thứ ba (= 3),
optimizer Adam, learning rate 0,001 do nhóm chọn. Hàm mất mát: binary cross-entropy.
"""
from __future__ import annotations

DEFAULTS = {
    "emb_dim": 128,
    "filters": 256,
    "kernels": (5, 3, 3),
    "pool_after": (True, True, False),
    "pool_size": 2,
    "dense_units": 1024,
    "dropout": 0.5,
    "learning_rate": 1e-3,
    # Khối nối giữa Conv1D và Dense: "flatten" (Bảng 6) hoặc "gmp" = GlobalMaxPooling1D (phương án B, 2026-11-09).
    "head": "flatten",
    # Điều chuẩn L2 cho các lớp Conv1D và Dense ẩn (0 = tắt). Thêm 2026-11-09 cho vòng cải tiến A.
    "l2": 0.0,
    # Tắt XLA: trên RTX 2050 (4 GB), XLA đòi cấp tới 48,42 GiB khi biên dịch và báo hết bộ nhớ (2026-11-06).
    "jit_compile": False,
}


def expected_param_count(vocab_size: int, max_len: int, cfg: dict = DEFAULTS) -> int:
    """Tính tay số tham số, dùng để đối chiếu với model.count_params() và Bảng 6."""
    total = vocab_size * cfg["emb_dim"]
    length, channels = max_len, cfg["emb_dim"]
    for k, pool in zip(cfg["kernels"], cfg["pool_after"]):
        total += (k * channels + 1) * cfg["filters"]
        length, channels = length - k + 1, cfg["filters"]
        if pool:
            length //= cfg["pool_size"]
    flat = length * channels if cfg.get("head", "flatten") == "flatten" else channels
    total += flat * cfg["dense_units"] + cfg["dense_units"]
    total += cfg["dense_units"] + 1
    return total


def build_cnn(vocab_size: int, max_len: int, cfg: dict | None = None):
    import keras  # Keras 3 (đi kèm TensorFlow >= 2.16); nhập muộn để phần còn lại của dự án chạy được khi chưa cài TensorFlow

    cfg = {**DEFAULTS, **(cfg or {})}
    reg = keras.regularizers.l2(cfg["l2"]) if cfg["l2"] > 0 else None
    inp = keras.Input(shape=(max_len,), dtype="int32", name="token_ids")
    x = keras.layers.Embedding(vocab_size, cfg["emb_dim"], name="embedding")(inp)
    for i, (k, pool) in enumerate(zip(cfg["kernels"], cfg["pool_after"]), start=1):
        x = keras.layers.Conv1D(cfg["filters"], k, activation="relu", kernel_regularizer=reg,
                                name=f"conv{i}")(x)
        if pool:
            x = keras.layers.MaxPooling1D(cfg["pool_size"], name=f"pool{i}")(x)
    if cfg["head"] == "flatten":
        x = keras.layers.Flatten(name="flatten")(x)
    elif cfg["head"] == "gmp":
        # Lấy giá trị lớn nhất của mỗi bộ lọc trên toàn chuỗi -> vector 256 chiều, không phụ thuộc vị trí
        x = keras.layers.GlobalMaxPooling1D(name="global_max_pool")(x)
    else:
        raise ValueError(cfg["head"])
    x = keras.layers.Dense(cfg["dense_units"], activation="relu", kernel_regularizer=reg, name="dense")(x)
    x = keras.layers.Dropout(cfg["dropout"], name="dropout")(x)
    out = keras.layers.Dense(1, activation="sigmoid", name="phishing_prob")(x)
    model = keras.Model(inp, out, name="char_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=cfg["learning_rate"]),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.AUC(curve="PR", name="pr_auc"),
            keras.metrics.AUC(curve="ROC", name="roc_auc"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
        jit_compile=cfg["jit_compile"],
    )
    return model
