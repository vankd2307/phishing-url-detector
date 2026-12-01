"""Nạp CNN đã huấn luyện + tokenizer và dự đoán xác suất phishing. Dùng chung cho đánh giá và backend."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.data.tokenizer import CharTokenizer


class CNNPredictor:
    def __init__(self, model_path: str | Path, tokenizer_path: str | Path, batch_size: int = 512):
        import keras  # nhập muộn: phần còn lại của dự án không cần TensorFlow

        self.model = keras.models.load_model(str(model_path))
        self.tokenizer = CharTokenizer.from_json(tokenizer_path)
        self.batch_size = batch_size
        expected = (None, self.tokenizer.max_len)
        if tuple(self.model.input_shape) != expected:
            raise ValueError(f"Mô hình nhận đầu vào {self.model.input_shape}, tokenizer cho {expected}")

    def predict_proba(self, urls) -> np.ndarray:
        """urls: chuỗi URL đã chuẩn hóa theo cấu hình của mô hình."""
        urls = list(urls)
        if not urls:
            return np.zeros(0)
        x = self.tokenizer.encode(urls)
        if len(urls) <= 32:  # đường nhanh cho backend (1 URL mỗi yêu cầu)
            return np.asarray(self.model(x, training=False)).ravel().astype(np.float64)
        return self.model.predict(x, batch_size=self.batch_size, verbose=0).ravel().astype(np.float64)
