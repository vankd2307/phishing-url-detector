import random

import numpy as np
import pytest
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.inference.tfidf_model import TfidfLRModel


def _pipeline():
    # Cùng tham số với scripts/run_baselines.py, nhưng ít chiều hơn cho test nhanh
    return make_pipeline(
        HashingVectorizer(analyzer="char", ngram_range=(1, 5), lowercase=False, n_features=2 ** 12,
                          alternate_sign=False, norm=None, dtype=np.float32),
        TfidfTransformer(sublinear_tf=True),
        LogisticRegression(C=1.0, solver="liblinear", class_weight="balanced", max_iter=1000, random_state=42),
    )


def _data(n=400, seed=0):
    rng = random.Random(seed)
    words = ["login", "secure", "paypal", "news", "wiki", "shop", "verify", "home", "Docs", "a1b2"]
    urls, y = [], []
    for i in range(n):
        lab = i % 4 == 0
        w = rng.sample(words[:3] if lab else words[3:], 2)
        urls.append(f"{w[0]}-{rng.randint(0, 999)}.com/{w[1]}?id={rng.randint(0, 99)}")
        y.append(int(lab))
    return urls, np.array(y)


def test_same_probabilities_as_sklearn(tmp_path):
    urls, y = _data()
    pipe = _pipeline().fit(urls, y)
    test_urls, _ = _data(150, seed=1)
    test_urls += ["", "việt.vn/ABC", "x" * 300]
    expected = pipe.predict_proba(test_urls)[:, 1]

    m = TfidfLRModel.from_pipeline(pipe)
    assert np.allclose(m.predict_proba(test_urls), expected, rtol=0, atol=1e-12)

    m.save(tmp_path / "tfidf")
    m2 = TfidfLRModel.load(tmp_path / "tfidf")
    assert np.allclose(m2.predict_proba(test_urls), expected, rtol=0, atol=1e-12)


def test_load_rejects_wrong_shape(tmp_path):
    urls, y = _data()
    m = TfidfLRModel.from_pipeline(_pipeline().fit(urls, y))
    m.save(tmp_path / "t")
    np.savez_compressed(tmp_path / "t" / "tfidf_arrays.npz", idf=m.idf[:10], coef=m.coef[:10])
    with pytest.raises(ValueError):
        TfidfLRModel.load(tmp_path / "t")
