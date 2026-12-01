"""Nạp mô hình một lần khi khởi động và dự đoán cho từng URL (mục 3.2.5 của báo cáo).

Thư mục mô hình (mặc định models/canon_aug, do scripts/promote_run.py và
scripts/eval_ensemble.py --promote tạo ra):
  config.json      : ngưỡng của CNN, max_len, cấu hình đầu vào, lần chạy nguồn
  tokenizer.json   : từ điển ký tự
  model.keras      : CNN mức ký tự
  ensemble.json    : w, hai ngưỡng (khóa "thresholds", do scripts/select_thresholds.py --apply ghi),
                     lần chạy nguồn                                    (chỉ cần khi kind = ensemble)
  tfidf/           : tfidf_config.json + tfidf_arrays.npz             (chỉ cần khi kind = ensemble)
  model_card.json  : (tùy chọn) số liệu đã đo của mô hình, do scripts/make_model_card.py tạo,
                     chỉ dùng để hiển thị trên giao diện (GET /model-info)

Kết luận ba mức theo hai ngưỡng t_low ≤ t_high (src/inference/decision.decide, cùng hàm dùng khi
chọn ngưỡng và tính chỉ số):
    p < t_low -> "benign" (an toàn);  t_low ≤ p < t_high -> "suspicious" (nghi ngờ);
    p ≥ t_high -> "phishing".
Khóa "threshold" cũ trong ensemble.json (ngưỡng F1 lớn nhất) chỉ còn để đối chiếu, backend không dùng.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from src.inference.decision import check_thresholds, decide

log = logging.getLogger("phishing.model")

EXPECTED_VARIANT = "canon_aug"  # backend luôn đưa vào mô hình dạng canonicalize_for_model
MAX_CARD_BYTES = 256 * 1024


class ModelLoadError(RuntimeError):
    pass


@dataclass(frozen=True)
class Prediction:
    label: str            # "benign" | "suspicious" | "phishing"
    probability: float    # điểm phishing của mô hình hệ thống
    t_low: float
    t_high: float
    components: dict      # {"cnn": p, "tfidf": p} khi dùng mô hình kết hợp; {} khi chỉ CNN


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise ModelLoadError(f"Thiếu tệp {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ModelLoadError(f"Tệp {path} không phải JSON hợp lệ: {e}") from e


def _check_threshold(value, source: Path) -> float:
    try:
        thr = float(value)
    except (TypeError, ValueError):
        raise ModelLoadError(f"Ngưỡng trong {source} không hợp lệ: {value!r}") from None
    if not 0.0 < thr < 1.0:
        raise ModelLoadError(f"Ngưỡng trong {source} phải nằm trong (0, 1), nhận {thr}")
    return thr


def _threshold_rule(cfg: dict) -> dict | None:
    """Cách hai ngưỡng đã được chọn (chỉ để hiển thị), ví dụ {"max_fpr_red": 0.01, ...}."""
    th = cfg.get("thresholds")
    if not isinstance(th, dict):
        return None
    rule = {k: th[k] for k in ("max_fpr_red", "max_fnr_green", "selected_on", "optimal_low",
                               "optimal_high", "round_to") if k in th}
    return rule or None


def _read_thresholds(cfg: dict, source: Path) -> tuple[float, float]:
    th = cfg.get("thresholds")
    if not isinstance(th, dict):
        raise ModelLoadError(
            f"{source} chưa có hai ngưỡng (khóa \"thresholds\"): chạy "
            "python -m scripts.select_thresholds --apply")
    try:
        lo, hi = float(th["low"]), float(th["high"])
        check_thresholds(lo, hi)
    except (KeyError, TypeError, ValueError) as e:
        raise ModelLoadError(f"{source}: hai ngưỡng không hợp lệ ({e})") from None
    return lo, hi


def _check_variant(cfg: dict, source: Path) -> None:
    if cfg.get("variant") != EXPECTED_VARIANT or cfg.get("canonicalize_for_model") is not True:
        raise ModelLoadError(
            f"{source}: backend chỉ phục vụ mô hình cấu hình {EXPECTED_VARIANT} "
            f"(canonicalize_for_model = true), nhận variant={cfg.get('variant')!r}")


def _load_card(model_dir: Path, version: str) -> dict | None:
    """Đọc model_card.json nếu có. Thẻ hỏng hoặc thuộc mô hình khác thì bỏ qua (chỉ ghi cảnh báo):
    thẻ chỉ để hiển thị, không được làm hỏng việc nạp mô hình."""
    path = model_dir / "model_card.json"
    if not path.is_file():
        return None
    try:
        if path.stat().st_size > MAX_CARD_BYTES:
            raise ValueError("tệp quá lớn")
        card = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(card, dict):
            raise ValueError("không phải đối tượng JSON")
    except (OSError, ValueError) as e:
        log.warning("Bỏ qua %s: %s", path, e)
        return None
    if card.get("model_version") != version:
        log.warning("Bỏ qua %s: thẻ thuộc mô hình %r, mô hình đang nạp là %r (chạy lại "
                    "scripts/make_model_card.py)", path, card.get("model_version"), version)
        return None
    return card


def _default_cnn_factory(model_path: Path, tokenizer_path: Path):
    from src.inference.cnn_predictor import CNNPredictor  # nhập muộn: cần TensorFlow
    return CNNPredictor(model_path, tokenizer_path)


def _default_tfidf_factory(tfidf_dir: Path):
    from src.inference.tfidf_model import TfidfLRModel
    return TfidfLRModel.load(tfidf_dir)


class ModelService:
    """Giữ mô hình trong bộ nhớ; predict() an toàn khi nhiều luồng gọi cùng lúc (có khóa)."""

    def __init__(self, kind: str, t_low: float, t_high: float, version: str, cnn, tfidf=None,
                 w: float | None = None, card: dict | None = None, threshold_rule: dict | None = None):
        if kind == "ensemble" and (tfidf is None or w is None):
            raise ValueError("Mô hình kết hợp cần cả tfidf và w")
        if w is not None and not 0.0 <= w <= 1.0:
            raise ValueError(f"w phải nằm trong [0, 1], nhận {w}")
        check_thresholds(t_low, t_high)
        self.kind, self.t_low, self.t_high, self.version = kind, t_low, t_high, version
        self.cnn, self.tfidf, self.w = cnn, tfidf, w
        self.card = card
        self.threshold_rule = threshold_rule
        self._lock = threading.Lock()

    @classmethod
    def load(cls, model_dir: Path, kind: str = "ensemble",
             cnn_factory: Callable | None = None, tfidf_factory: Callable | None = None) -> "ModelService":
        """Nạp và kiểm tra thư mục mô hình. Lỗi bất kỳ -> ModelLoadError (backend trả 503)."""
        model_dir = Path(model_dir)
        cnn_factory = cnn_factory or _default_cnn_factory
        tfidf_factory = tfidf_factory or _default_tfidf_factory
        cfg_path = model_dir / "config.json"
        cfg = _read_json(cfg_path)
        _check_variant(cfg, cfg_path)
        for name in ("model.keras", "tokenizer.json"):
            if not (model_dir / name).is_file():
                raise ModelLoadError(f"Thiếu tệp {model_dir / name}")

        if kind == "cnn":
            # Chế độ chỉ CNN (dự phòng): dùng hai ngưỡng nếu config.json có; nếu không thì một ngưỡng
            # (t_low = t_high, không có vùng nghi ngờ)
            if "thresholds" in cfg:
                t_low, t_high = _read_thresholds(cfg, cfg_path)
            else:
                t_low = t_high = _check_threshold(cfg.get("threshold"), cfg_path)
            version = Path(str(cfg.get("source_run", "cnn"))).name
            w = None
            rule = _threshold_rule(cfg)
        elif kind == "ensemble":
            ens_path = model_dir / "ensemble.json"
            ens = _read_json(ens_path)
            _check_variant(ens, ens_path)
            if ens.get("type") != "weighted_average":
                raise ModelLoadError(f"{ens_path}: chỉ hỗ trợ type weighted_average")
            try:
                w = float(ens["w"])
            except (KeyError, TypeError, ValueError):
                raise ModelLoadError(f"{ens_path}: thiếu hoặc sai trọng số w") from None
            if not 0.0 <= w <= 1.0:
                raise ModelLoadError(f"{ens_path}: w phải nằm trong [0, 1], nhận {w}")
            t_low, t_high = _read_thresholds(ens, ens_path)
            rule = _threshold_rule(ens)
            if ens.get("cnn_run") and cfg.get("source_run") and \
                    Path(cfg["source_run"]).name != ens["cnn_run"]:
                raise ModelLoadError(
                    f"CNN trong config.json ({cfg['source_run']}) không phải CNN đã dùng để đánh giá "
                    f"mô hình kết hợp ({ens['cnn_run']}): cần chạy lại scripts/eval_ensemble.py --promote")
            tfidf_dir = model_dir / str(ens.get("tfidf_dir", "tfidf"))
            if not tfidf_dir.is_dir():
                raise ModelLoadError(f"Thiếu thư mục {tfidf_dir}")
            version = Path(str(ens.get("source_run", "ensemble"))).name
        else:
            raise ModelLoadError(f"Loại mô hình không hỗ trợ: {kind!r}")

        try:
            cnn = cnn_factory(model_dir / "model.keras", model_dir / "tokenizer.json")
            tfidf = tfidf_factory(tfidf_dir) if kind == "ensemble" else None
        except ModelLoadError:
            raise
        except Exception as e:  # lỗi của Keras / numpy khi đọc tệp
            raise ModelLoadError(f"Không nạp được mô hình từ {model_dir}: {type(e).__name__}: {e}") from e
        return cls(kind, t_low, t_high, version, cnn, tfidf, w, card=_load_card(model_dir, version),
                   threshold_rule=rule)

    def _probabilities(self, model_input: str) -> tuple[float, dict]:
        p_cnn = float(np.asarray(self.cnn.predict_proba([model_input])).ravel()[0])
        if self.kind == "cnn":
            return p_cnn, {}
        p_tfidf = float(np.asarray(self.tfidf.predict_proba([model_input])).ravel()[0])
        p = self.w * p_cnn + (1.0 - self.w) * p_tfidf  # cùng công thức với src/inference/ensemble.combine
        return p, {"cnn": p_cnn, "tfidf": p_tfidf}

    def predict(self, model_input: str) -> Prediction:
        """model_input: chuỗi đã qua prepare_url (normalize_url + canonicalize_for_model)."""
        with self._lock:
            p, comps = self._probabilities(model_input)
        if not np.isfinite(p) or not 0.0 <= p <= 1.0:
            raise RuntimeError(f"Mô hình trả về xác suất không hợp lệ: {p}")
        return Prediction(label=decide(p, self.t_low, self.t_high), probability=p,
                          t_low=self.t_low, t_high=self.t_high, components=comps)

    def predict_many(self, model_inputs: list[str], batch_size: int = 512) -> np.ndarray:
        """Điểm của nhiều chuỗi, chạy theo lô (chỉ dùng trong script đánh giá, không qua API)."""
        out = []
        for i in range(0, len(model_inputs), batch_size):
            chunk = list(model_inputs[i:i + batch_size])
            with self._lock:
                p = np.asarray(self.cnn.predict_proba(chunk), dtype=np.float64).ravel()
                if self.kind == "ensemble":
                    p = self.w * p + (1.0 - self.w) * np.asarray(
                        self.tfidf.predict_proba(chunk), dtype=np.float64).ravel()
            out.append(p)
        p = np.concatenate(out) if out else np.zeros(0)
        if p.shape != (len(model_inputs),) or not np.all(np.isfinite(p)) or (len(p) and (p.min() < 0 or p.max() > 1)):
            raise RuntimeError("Mô hình trả về xác suất không hợp lệ")
        return p

    def warmup(self) -> float:
        """Chạy thử một lần để lần gọi đầu tiên của người dùng không bị chậm. Trả về số ms."""
        t0 = time.perf_counter()
        self.predict("example.com/")
        return (time.perf_counter() - t0) * 1000.0
