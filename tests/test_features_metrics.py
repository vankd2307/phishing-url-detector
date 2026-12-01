import numpy as np
import pytest

from src.features.handcrafted import FEATURE_NAMES, extract_features
from src.training.metrics import best_f1_threshold, compute_metrics


def test_features_values():
    f = extract_features(["https://www.PayPal.com:8443/login/x?a=1&b=2#f", "192.168.0.1/a"])
    assert list(f.columns) == FEATURE_NAMES
    r = f.iloc[0]
    assert r.url_len == len("https://www.PayPal.com:8443/login/x?a=1&b=2#f")
    assert r.host_len == len("www.paypal.com")
    assert r.path_len == len("/login/x") and r.query_len == len("a=1&b=2")
    assert r.has_scheme == 1 and r.is_https == 1 and r.has_www == 1 and r.has_port == 1
    assert r.n_upper == 2 and r.n_suspicious_words == 2  # login, paypal
    assert r.tld_len == 3
    r2 = f.iloc[1]
    assert r2.has_ip == 1 and r2.has_scheme == 0 and r2.tld_len == 0


def test_entropy_bounds():
    f = extract_features(["aaaa", "abcd"])
    assert f.entropy[0] == 0 and f.entropy[1] == pytest.approx(2.0)


def test_metrics_and_threshold():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.6, 0.4, 0.9])
    m = compute_metrics(y, p, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["fpr"] == 0.5
    assert m["roc_auc"] == 0.75
    t = best_f1_threshold(y, p)
    assert compute_metrics(y, p, t)["f1"] >= m["f1"]
