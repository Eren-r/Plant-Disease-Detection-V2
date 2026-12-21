from pathlib import Path
import csv
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from v3.mango.prepare import CLASSES, label_for, prepare
from v3.mango.train import build_model, run


def test_mango_labels_are_explicit():
    assert len(CLASSES) == 8
    for name in CLASSES:
        assert label_for(Path(name) / "image.jpg") == name
    assert label_for(Path("Sooty Mold/image.jpg")) == "Mango_Sooty_Mould"
    assert label_for(Path("Grapes_Black_rot/image.jpg")) is None
    assert label_for(Path("Healthy/Anthracnose/image.jpg")) is None


def test_grouped_audit(tmp_path):
    raw = tmp_path / "raw"
    rng = np.random.default_rng(123)
    for label in CLASSES:
        folder = raw / label
        folder.mkdir(parents=True)
        for i in range(30):
            pixels = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(folder / f"{i}.png")
    output = tmp_path / "manifest"
    audit = prepare(raw, output)
    assert audit["images"] == 240
    assert audit["doi"] == "10.17632/6dvpywm2m2.1"
    with (output / "manifest.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len({row["sha256"] for row in rows}) == 240
    groups = {}
    for row in rows:
        assert groups.setdefault(row["group_id"], row["split"]) == row["split"]
    for split in ("train", "val", "test"):
        assert {r["label"] for r in rows if r["split"] == split} == set(CLASSES)
    with pytest.raises(FileExistsError):
        prepare(raw, output)


def test_model_has_eight_outputs():
    assert build_model(pretrained=False).classifier[1].out_features == 8


def test_mango_cannot_overwrite_grapes(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="inside models/mango"):
        run(SimpleNamespace(checkpoint=Path("models/grapes/efficientnet_b0_grapes_best.pth")))
