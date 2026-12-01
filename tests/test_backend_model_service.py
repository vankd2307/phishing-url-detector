import json
import threading

import numpy as np
import pytest

from backend.app.model_service import ModelLoadError, ModelService
from src.inference.ensemble import combine


class FakeModel:
    def __init__(self, value):
        self.value, self.inputs = value, []

    def predict_proba(self, urls):
        self.inputs.extend(urls)
        return np.full(len(urls), self.value)


def _model_dir(tmp_path, *, ens=True, cfg_overrides=None, ens_overrides=None):
    d = tmp_path / "canon_aug"
    d.mkdir()
    (d / "model.keras").write_bytes(b"x")
    (d / "tokenizer.json").write_text("{}")
    cfg = {"variant": "canon_aug", "canonicalize_for_model": True, "threshold": 0.5362,
           "source_run": "experiments/runs/cnn_canon_aug_B1"}
    cfg.update(cfg_overrides or {})
    (d / "config.json").write_text(json.dumps(cfg))
    if ens:
        (d / "tfidf").mkdir()
        e = {"type": "weighted_average", "w": 0.5, "threshold": 0.5215, "variant": "canon_aug",
             "canonicalize_for_model": True, "tfidf_dir": "tfidf", "cnn_run": "cnn_canon_aug_B1",
             "source_run": "experiments/runs/ensemble_canon_aug_w0.5",
             "thresholds": {"low": 0.1736, "high": 0.8918, "selected_on": "validation"}}
        e.update(ens_overrides or {})
        (d / "ensemble.json").write_text(json.dumps(e))
    return d


def _load(d, kind="ensemble", cnn=0.8, tfidf=0.2):
    return ModelService.load(d, kind, cnn_factory=lambda m, t: FakeModel(cnn),
                             tfidf_factory=lambda p: FakeModel(tfidf))


def test_load_ensemble_reads_thresholds_w_and_version(tmp_path):
    d = _model_dir(tmp_path)
    s = _load(d)
    assert (s.kind, s.t_low, s.t_high, s.w, s.version) == ("ensemble", 0.1736, 0.8918, 0.5,
                                                            "ensemble_canon_aug_w0.5")
    p = s.predict("example.com/")
    assert p.probability == pytest.approx(float(combine([0.8], [0.2], 0.5)[0]))
    assert p.components == {"cnn": 0.8, "tfidf": 0.2} and p.label == "suspicious"
    assert (p.t_low, p.t_high) == (0.1736, 0.8918)
    assert s.threshold_rule == {"selected_on": "validation"}
    assert _load(d, cnn=0.05, tfidf=0.05).predict("a.com").label == "benign"
    assert _load(d, cnn=0.95, tfidf=0.9).predict("a.com").label == "phishing"


def test_ensemble_without_thresholds_is_refused(tmp_path):
    d = _model_dir(tmp_path)
    e = json.loads((d / "ensemble.json").read_text())
    del e["thresholds"]
    (d / "ensemble.json").write_text(json.dumps(e))
    with pytest.raises(ModelLoadError, match="select_thresholds"):
        _load(d)


def test_load_cnn_only_uses_config_threshold(tmp_path):
    s = _load(_model_dir(tmp_path, ens=False), kind="cnn", cnn=0.5362)
    assert (s.t_low, s.t_high, s.version, s.w) == (0.5362, 0.5362, "cnn_canon_aug_B1", None)
    p = s.predict("a.com/")
    assert p.label == "phishing" and p.components == {}  # xác suất = ngưỡng -> phishing (giống compute_metrics)


def test_label_boundaries():
    s = ModelService("cnn", 0.2, 0.8, "t", FakeModel(0.8))
    assert s.predict("a.com").label == "phishing"
    s = ModelService("cnn", 0.2, 0.8, "t", FakeModel(0.7999999))
    assert s.predict("a.com").label == "suspicious"
    s = ModelService("cnn", 0.2, 0.8, "t", FakeModel(0.2))
    assert s.predict("a.com").label == "suspicious"
    s = ModelService("cnn", 0.2, 0.8, "t", FakeModel(0.1999999))
    assert s.predict("a.com").label == "benign"


def test_predict_many_matches_predict():
    s = ModelService("ensemble", 0.2, 0.8, "t", FakeModel(0.9), FakeModel(0.3), 0.5)
    got = s.predict_many([f"a{i}.com" for i in range(1100)], batch_size=512)
    assert got.shape == (1100,) and np.allclose(got, s.predict("a.com").probability)


@pytest.mark.parametrize("kw", [
    {"ens_overrides": {"variant": "raw"}},
    {"ens_overrides": {"canonicalize_for_model": False}},
    {"cfg_overrides": {"variant": "raw"}},
    {"ens_overrides": {"w": 1.5}},
    {"ens_overrides": {"w": "abc"}},
    {"ens_overrides": {"thresholds": {"low": 0.9, "high": 0.2}}},     # low > high
    {"ens_overrides": {"thresholds": {"low": 0.0, "high": 0.5}}},
    {"ens_overrides": {"thresholds": {"low": 0.2, "high": 1.0}}},
    {"ens_overrides": {"thresholds": {"low": "a", "high": 0.5}}},
    {"ens_overrides": {"thresholds": {"high": 0.5}}},
    {"ens_overrides": {"thresholds": 0.5}},
    {"ens_overrides": {"type": "stacking"}},
    {"ens_overrides": {"cnn_run": "cnn_canon_aug"}},  # CNN trong thư mục khác CNN đã đánh giá
    {"ens_overrides": {"tfidf_dir": "khong_co"}},
])
def test_load_rejects_inconsistent_model_dir(tmp_path, kw):
    with pytest.raises(ModelLoadError):
        _load(_model_dir(tmp_path, **kw))


def test_load_rejects_missing_files(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    d = _model_dir(tmp_path / "a")
    (d / "model.keras").unlink()
    with pytest.raises(ModelLoadError):
        _load(d)
    d2 = _model_dir(tmp_path / "b")
    (d2 / "ensemble.json").unlink()
    with pytest.raises(ModelLoadError):
        _load(d2)
    with pytest.raises(ModelLoadError):
        _load(tmp_path / "khong_ton_tai")


def test_factory_error_becomes_model_load_error(tmp_path):
    def broken(m, t):
        raise OSError("tệp hỏng")
    with pytest.raises(ModelLoadError, match="tệp hỏng"):
        ModelService.load(_model_dir(tmp_path), "ensemble", cnn_factory=broken,
                          tfidf_factory=lambda p: FakeModel(0.1))


def test_invalid_probability_raises():
    with pytest.raises(RuntimeError):
        ModelService("cnn", 0.5, 0.5, "t", FakeModel(float("nan"))).predict("a.com")


def test_predict_is_serialized_by_lock():
    """Chỉ một luồng chạy mô hình tại một thời điểm (Keras không đảm bảo an toàn đa luồng)."""
    active, peak = [0], [0]
    guard = threading.Lock()

    class Slow(FakeModel):
        def predict_proba(self, urls):
            with guard:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            threading.Event().wait(0.01)
            with guard:
                active[0] -= 1
            return np.full(len(urls), 0.3)

    s = ModelService("ensemble", 0.5, 0.5, "t", Slow(0), FakeModel(0.3), 0.5)
    ts = [threading.Thread(target=s.predict, args=("a.com",)) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert peak[0] == 1


def test_model_card_loaded_only_when_matching(tmp_path, caplog):
    d = _model_dir(tmp_path)
    (d / "model_card.json").write_text(json.dumps({"model_version": "ensemble_canon_aug_w0.5", "x": 1}))
    assert _load(d).card == {"model_version": "ensemble_canon_aug_w0.5", "x": 1}
    (d / "model_card.json").write_text(json.dumps({"model_version": "mo_hinh_cu"}))
    assert _load(d).card is None  # thẻ của mô hình khác: bỏ qua
    (d / "model_card.json").write_text("{hỏng", encoding="utf-8")
    assert _load(d).card is None  # thẻ hỏng không làm hỏng việc nạp mô hình
    (d / "model_card.json").unlink()
    assert _load(d).card is None
