from dataclasses import replace
from io import BytesIO
import csv
import json

import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient

from v3.expansion.specs import SPECS, BY_KEY
from v3.expansion.prepare import label_for, prepare
from v3.expansion.train import build_model
from v3.expansion.service import activation_present, check_activation
from v3.grapes.reliability import sha256_file
import app.api as api_module


@pytest.mark.parametrize("spec", list(SPECS.values()))
def test_expansion_schema_and_model(spec):
    for name in spec.classes:
        assert label_for(__import__("pathlib").Path(name) / "photo.jpg", spec) == name
    assert build_model(spec.classes, pretrained=False).classifier[1].out_features == len(spec.classes)


def test_pomegranate_is_explicitly_fruit_only():
    assert SPECS["Pomegranate (fruit)"].organ == "fruit"
    assert "Pomegranate" not in SPECS


def test_papaya_audit_is_group_disjoint(tmp_path):
    spec = BY_KEY["papaya"]
    raw = tmp_path / "raw"
    rng = np.random.default_rng(5)
    for label in spec.classes:
        folder = raw / label
        folder.mkdir(parents=True)
        for i in range(30):
            Image.fromarray(rng.integers(0, 256, (64,64,3), dtype=np.uint8)).save(folder / f"{i}.png")
    out = tmp_path / "audit"
    result = prepare(raw, out, spec=spec)
    assert result["images"] == 240
    assert result["organ"] == "leaf"
    with (out / "manifest.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    groups = {}
    for row in rows:
        assert groups.setdefault(row["group_id"], row["split"]) == row["split"]
    assert {r["split"] for r in rows} == {"train","val","test"}


def test_activation_hash_gate(tmp_path, monkeypatch):
    import v3.expansion.specs as registry
    monkeypatch.setattr(registry, "ROOT", tmp_path)
    spec = BY_KEY["mango"]
    assert not activation_present(spec)
    spec.folder.mkdir(parents=True)
    files = {"checkpoint": spec.checkpoint,
             "calibration": spec.folder / "calibration.json",
             "ood": spec.folder / "ood_advisory.json"}
    for file in files.values():
        file.write_bytes(b"test only")
    marker = spec.folder / "experimental_activation.json"
    marker.write_text(json.dumps({"crop": spec.name, "organ": spec.organ,
         "experimental_only": True, "hashes": {key: sha256_file(file) for key, file in files.items()}}))
    assert activation_present(spec)
    check_activation(spec)
    files["ood"].write_bytes(b"changed")
    with pytest.raises(ValueError, match="no longer matches"):
        check_activation(spec)


def test_new_crop_routes_without_v2(monkeypatch):
    monkeypatch.setattr(api_module, "activation_present", lambda spec: spec.key == "papaya")
    calls = []

    class Stub:
        def predict(self, image, top_k):
            calls.append((image.size, top_k))
            return {"disease": {"crop": "Papaya"}, "experimental": True}
        def explain(self, image):
            return b"stub", {"predicted_class": "Papaya_Curl",
                             "uncalibrated_score": .9, "visualized_view": "model_center_crop_224"}

    monkeypatch.setattr(api_module, "get_expansion_service", lambda crop: Stub())
    client = TestClient(api_module.app)
    assert client.get("/supported-crops").json()["crops"] == ["Potato","Tomato","Grapes","Papaya"]
    buf = BytesIO()
    Image.new("RGB",(224,224),"green").save(buf,format="JPEG")
    files = {"file": ("papaya.jpg", buf.getvalue(), "image/jpeg")}
    response = client.post("/predict-crop", files=files, data={"crop":"Papaya"})
    assert response.status_code == 200
    assert calls == [((224,224),5)]
    response = client.post("/explain-crop", files=files, data={"crop":"Papaya"})
    assert response.status_code == 200
    assert response.headers["x-predicted-class"] == "Papaya_Curl"
    assert client.post("/predict-crop", files=files, data={"crop":"Mango"}).status_code == 422
