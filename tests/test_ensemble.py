import json

import numpy as np
import pytest

from scripts.eval_ensemble import promote_ensemble
from src.inference.ensemble import EnsemblePredictor, combine


class Fake:
    def __init__(self, value):
        self.value = value

    def predict_proba(self, urls):
        return np.full(len(list(urls)), self.value)


def test_combine_formula():
    assert np.allclose(combine([0.2, 1.0], [0.6, 0.0], 0.5), [0.4, 0.5])
    assert np.allclose(combine([0.2], [0.6], 1.0), [0.2])   # w = 1: chỉ CNN
    assert np.allclose(combine([0.2], [0.6], 0.0), [0.6])   # w = 0: chỉ TF-IDF


def test_combine_rejects_bad_input():
    with pytest.raises(ValueError):
        combine([0.1], [0.1], 1.5)
    with pytest.raises(ValueError):
        combine([0.1, 0.2], [0.1], 0.5)


def test_ensemble_predictor_components():
    e = EnsemblePredictor(Fake(0.8), Fake(0.2), 0.25)
    out = e.predict_components(["a.com", "b.com"])
    assert np.allclose(out["ensemble"], 0.25 * 0.8 + 0.75 * 0.2)
    assert out["cnn"].shape == (2,)
    with pytest.raises(ValueError):
        EnsemblePredictor(Fake(0), Fake(0), -0.1)


def _setup(tmp_path, promoted_run):
    runs, models = tmp_path / "runs", tmp_path / "models"
    (runs / "baseline_tfidf_lr_canon_aug" / "tfidf_model").mkdir(parents=True)
    (runs / "baseline_tfidf_lr_canon_aug" / "tfidf_model" / "tfidf_config.json").write_text("{}")
    (models / "canon_aug").mkdir(parents=True)
    (models / "canon_aug" / "config.json").write_text(json.dumps({"source_run": f"experiments/runs/{promoted_run}"}))
    res = {"config": {"w": 0.5}, "threshold_selected_on_val": 0.42, "val@thr": {"pr_auc": 0.75}}
    return runs, models, res


def test_promote_ensemble_writes_config(tmp_path):
    runs, models, res = _setup(tmp_path, "cnn_canon_aug_B1")
    dst = promote_ensemble(tmp_path / "out", res, "canon_aug", "cnn_canon_aug_B1",
                           "baseline_tfidf_lr_canon_aug", runs, models)
    cfg = json.loads((dst / "ensemble.json").read_text())
    assert cfg["w"] == 0.5 and cfg["threshold"] == 0.42 and cfg["canonicalize_for_model"] is True
    assert (dst / "tfidf" / "tfidf_config.json").exists()


def test_promote_ensemble_requires_cnn_promoted(tmp_path):
    runs, models, res = _setup(tmp_path, "cnn_canon_aug")  # CNN cũ (Bảng 6) vẫn đang được dùng
    with pytest.raises(SystemExit):
        promote_ensemble(tmp_path / "out", res, "canon_aug", "cnn_canon_aug_B1",
                         "baseline_tfidf_lr_canon_aug", runs, models)
