import numpy as np
import pytest

from src.training.cnn import expected_param_count


tf = pytest.importorskip("tensorflow")  # test bị bỏ qua nếu máy chưa cài TensorFlow


def test_param_count_matches_formula():
    from src.training.cnn import build_cnn

    m = build_cnn(229, 256)
    assert m.count_params() == expected_param_count(229, 256) == 16_317_825


def test_gmp_param_count_matches_formula():
    from src.training.cnn import DEFAULTS, build_cnn

    m = build_cnn(229, 256, {"head": "gmp"})
    assert m.count_params() == expected_param_count(229, 256, {**DEFAULTS, "head": "gmp"}) == 851_329


def test_output_is_probability():
    from src.training.cnn import build_cnn

    m = build_cnn(20, 32, {"filters": 8, "dense_units": 16, "emb_dim": 4})
    x = np.random.randint(0, 20, size=(5, 32)).astype("int32")
    p = m.predict(x, verbose=0)
    assert p.shape == (5, 1) and ((p >= 0) & (p <= 1)).all()
