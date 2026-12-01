from src.training.cnn import DEFAULTS, expected_param_count


def test_param_formula_flatten():
    # Bảng 6: Embedding 29.312 + Conv 164.096 + 196.864 + 196.864 + Dense(15.360->1024) 15.729.664 + đầu ra 1.025
    assert expected_param_count(229, 256) == 16_317_825


def test_param_formula_gmp():
    # Phương án B: Dense nhận vector 256 chiều -> 256 x 1024 + 1024 = 263.168
    assert expected_param_count(229, 256, {**DEFAULTS, "head": "gmp"}) == 851_329
