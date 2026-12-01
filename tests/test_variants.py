from pathlib import Path

import pandas as pd
import pytest

from src.data.normalize import canonicalize_for_model
from src.data.variants import add_https, benign_homepages, canon, homepage_forms, train_frame

CASES = [
    ("https://www.PayPal.com/login", "PayPal.com/login"),
    ("HTTP://WWW.google.com", "google.com"),
    ("www2.example.org/a", "example.org/a"),
    ("wwwexample.com", "wwwexample.com"),          # không phải tiền tố www.
    ("ftp://files.x.com/www.y", "files.x.com/www.y"),
    ("google.com", "google.com"),
    ("http://www.", ""),
]


@pytest.mark.parametrize("url,expected", CASES)
def test_canonicalize_examples(url, expected):
    assert canonicalize_for_model(url) == expected


def test_vectorized_matches_per_url():
    s = pd.Series([u for u, _ in CASES])
    assert canon(s).tolist() == [canonicalize_for_model(u) for u in s]


def test_vectorized_matches_per_url_on_real_test_split():
    p = Path("data/processed/test.csv")
    if not p.exists():
        pytest.skip("chưa có dữ liệu đã tiền xử lý")
    s = pd.read_csv(p, dtype={"url": str}, keep_default_na=False)["url"]
    assert canon(s).tolist() == [canonicalize_for_model(u) for u in s]


def test_add_https():
    s = pd.Series(["a.com", "http://b.com"])
    assert add_https(s).tolist() == ["https://a.com", "http://b.com"]


def test_augmentation_only_benign_only_domains():
    tr = pd.DataFrame({
        "url": ["a.com/x", "a.com/y", "b.com/z", "b.com/w", "1.2.3.4/p", "__nohost__:///"],
        "label": [0, 0, 0, 1, 0, 0],
        "domain": ["a.com", "a.com", "b.com", "b.com", "1.2.3.4", "__nohost__:///"],
    })
    aug = benign_homepages(tr)
    assert aug["url"].tolist() == ["a.com"] and (aug["label"] == 0).all()
    assert len(train_frame(tr, "canon_aug")) == len(tr) + 1
    assert len(train_frame(tr, "raw")) == len(tr)


def test_homepage_forms():
    te = pd.DataFrame({"url": ["a.com/x", "b.com/y"], "label": [0, 1], "domain": ["a.com", "b.com"]})
    f = homepage_forms(te)
    assert f["https://www.domain/"].tolist() == ["https://www.a.com/"]
