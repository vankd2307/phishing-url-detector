import json

import pytest

from scripts.promote_run import promote


def _make_run(runs, name, thr, smoke=False):
    d = runs / name
    d.mkdir(parents=True)
    (d / "model.keras").write_bytes(name.encode())
    (d / "metrics.json").write_text(json.dumps({
        "smoke_test": smoke, "threshold_selected_on_val": thr, "params": 1, "seed": 42,
        "env": {"tensorflow": "2.21.0"}, "val@thr": {"pr_auc": 0.7},
        "config": {"input_variant": "canon_aug", "max_len": 256, "head": "gmp"},
    }))


def test_promote_moves_old_and_writes_config(tmp_path):
    runs, models = tmp_path / "runs", tmp_path / "models"
    (models / "canon_aug").mkdir(parents=True)
    (models / "canon_aug" / "tokenizer.json").write_text("{}")
    (models / "canon_aug" / "model.keras").write_bytes(b"old")
    (models / "canon_aug" / "config.json").write_text(json.dumps({"source_run": "experiments/runs/cnn_canon_aug"}))
    _make_run(runs, "cnn_canon_aug_B1", 0.5362)

    dst = promote("cnn_canon_aug_B1", runs, models)
    assert (dst / "model.keras").read_bytes() == b"cnn_canon_aug_B1"
    cfg = json.loads((dst / "config.json").read_text())
    assert cfg["threshold"] == 0.5362 and cfg["head"] == "gmp" and cfg["canonicalize_for_model"] is True
    assert (dst / "previous" / "cnn_canon_aug.keras").read_bytes() == b"old"
    assert (dst / "previous" / "cnn_canon_aug.config.json").exists()


def test_promote_rejects_smoke(tmp_path):
    runs, models = tmp_path / "runs", tmp_path / "models"
    (models / "canon_aug").mkdir(parents=True)
    (models / "canon_aug" / "tokenizer.json").write_text("{}")
    _make_run(runs, "smoke_cnn_canon_aug", 0.5, smoke=True)
    with pytest.raises(SystemExit):
        promote("smoke_cnn_canon_aug", runs, models)
