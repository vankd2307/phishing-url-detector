import numpy as np

from src.data.tokenizer import PAD_ID, UNK_ID, CharTokenizer, choose_max_len


def test_fit_order_and_ids():
    tok = CharTokenizer.fit(["aab", "ab", "zzzz"], max_len=5, min_freq=2)
    # tần suất: a=3, b=2, z=4 -> z, a, b
    assert tok.char_to_id == {"z": 2, "a": 3, "b": 4}
    assert tok.vocab_size == 5


def test_encode_pad_truncate_unk():
    tok = CharTokenizer.fit(["abc"] * 5, max_len=4, min_freq=1)
    x = tok.encode(["ab", "abcab", "aX"])
    assert x.shape == (3, 4) and x.dtype == np.int32
    a, b, c = tok.char_to_id["a"], tok.char_to_id["b"], tok.char_to_id["c"]
    assert x[0].tolist() == [a, b, PAD_ID, PAD_ID]
    assert x[1].tolist() == [a, b, c, a]          # cắt đuôi, giữ phần đầu
    assert x[2].tolist() == [a, UNK_ID, PAD_ID, PAD_ID]


def test_case_sensitive():
    tok = CharTokenizer.fit(["aA"] * 5, max_len=2, min_freq=1)
    assert tok.char_to_id["a"] != tok.char_to_id["A"]


def test_json_roundtrip(tmp_path):
    tok = CharTokenizer.fit(["http://việt.vn/x"] * 3, max_len=8, min_freq=1)
    p = tmp_path / "tok.json"
    tok.to_json(p)
    tok2 = CharTokenizer.from_json(p)
    assert tok2.char_to_id == tok.char_to_id and tok2.max_len == 8
    assert (tok2.encode(["việt"]) == tok.encode(["việt"])).all()


def test_choose_max_len():
    lens = np.array([10] * 98 + [150, 250])
    assert choose_max_len(lens, coverage=0.98) == 128
    assert choose_max_len(lens, coverage=0.99) == 200
