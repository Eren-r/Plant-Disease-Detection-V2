"""Guardrails for Grapes model-specific Grad-CAM and validation-only artifacts."""
from io import BytesIO
import json
import threading

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from v3.grapes.explain import generate_grapes_gradcam
from v3.grapes.fit_reliability import read_manifest
from v3.grapes.reliability import (
    ece, fit_ood_advisory, fit_temperature, nll,
    read_bound_artifact, sha256_file
)
from v3.grapes.service import EXPECTED_CLASSES


class TinyConvolutionalGrapeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU())
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Identity(), nn.Linear(8, 4))

    def forward(self, tensor):
        return self.classifier(torch.flatten(self.avgpool(self.features(tensor)), 1))


def test_grapes_gradcam_is_png_for_model_center_crop_and_cleans_hooks():
    torch.manual_seed(1)
    model = TinyConvolutionalGrapeNet().eval()
    service = type("Service", (), {
        "model": model, "device": torch.device("cpu"),
        "classes": EXPECTED_CLASSES, "lock": threading.RLock(),
        "transform": transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()
        ]),
    })()
    assert len(model.features[-1]._forward_hooks) == 0
    img = Image.new("RGB", (320, 240), (80, 170, 60))
    overlay, info = generate_grapes_gradcam(service, img)
    assert info["predicted_class"] in EXPECTED_CLASSES
    assert 0 <= info["uncalibrated_score"] <= 1
    assert info["visualized_view"] == "model_center_crop_224"
    assert overlay.startswith(b"\\x89PNG".decode("unicode_escape").encode("latin-1"))
    with Image.open(BytesIO(overlay)) as result:
        assert result.size == (224, 224)
        assert result.mode == "RGB"
    assert len(model.features[-1]._forward_hooks) == 0


def test_temperature_fitter_reduces_validation_negative_log_likelihood():
    rng = np.random.default_rng(3)
    labels = rng.integers(0, 4, size=100)
    logits = np.eye(4)[labels] * 6 + rng.normal(size=(100, 4))
    # Force a handful of confident mistakes, making uncalibrated logits too sharp.
    logits[:14] = 9 * np.eye(4)[(labels[:14] + 1) % 4]
    fit = fit_temperature(logits, labels)
    assert 0.05 <= fit["temperature"] <= 20
    assert fit["nll_after"] <= fit["nll_before"] + 1e-9
    assert fit["accuracy"] == pytest.approx((logits.argmax(1) == labels).mean())
    assert 0 <= ece(logits, labels) <= 1
    assert nll(logits, labels, 1.0) == pytest.approx(fit["nll_before"])


def test_ood_advisory_has_no_automatic_rejection():
    rng = np.random.default_rng(5)
    labels = np.repeat(np.arange(4), 30)
    train = np.eye(4)[labels] + .1 * rng.normal(size=(len(labels), 4))
    val = np.eye(4)[np.repeat(np.arange(4), 12)] + .15 * rng.normal(size=(48, 4))
    fit = fit_ood_advisory(train, labels, val, EXPECTED_CLASSES)
    assert len(fit["centroids"]) == 4
    assert len(fit["centroids"][0]) == 4
    assert fit["automatic_rejection_enabled"] is False
    assert fit["externally_validated_unknown_detection"] is False
    assert 0 <= fit["validation_fraction_below_threshold"] <= .1


def test_checkpoint_binding_rejects_old_calibration(tmp_path):
    checkpoint = tmp_path / "model.pth"
    checkpoint.write_bytes(b"fake checkpoint bytes")
    digest = sha256_file(checkpoint)
    artifact = tmp_path / "grapes_calibration.json"
    artifact.write_text(json.dumps({
        "schema_version": 1, "artifact_type": "grapes_temperature_v1",
        "checkpoint_sha256": digest, "classes": list(EXPECTED_CLASSES),
        "provisional": True, "temperature": 1.2,
    }), encoding="utf-8")
    good = read_bound_artifact(
        artifact, checkpoint_sha256=digest, classes=EXPECTED_CLASSES,
        artifact_type="grapes_temperature_v1"
    )
    assert good["temperature"] == 1.2
    with pytest.raises(ValueError, match="different checkpoint"):
        read_bound_artifact(
            artifact, checkpoint_sha256="0" * 64, classes=EXPECTED_CLASSES,
            artifact_type="grapes_temperature_v1"
        )


def test_manifest_reader_rejects_cross_split_group_leakage(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = []
    for split in ("train", "val"):
        for i, label in enumerate(EXPECTED_CLASSES):
            name = f"{split}{i}.png"
            Image.new("RGB", (80, 80), "green").save(raw / name)
            rows.append({
                "relative_path": name, "label": label, "split": split,
                "group_id": f"{split}_{i}"
            })
    import csv
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    assert len(read_manifest(manifest, raw)["val"]) == 4
    rows[-1]["group_id"] = rows[0]["group_id"]
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="leakage"):
        read_manifest(manifest, raw)


def test_grape_service_applies_only_checkpoint_bound_optional_artifacts(monkeypatch, tmp_path):
    from v3.grapes import service as grape_module

    monkeypatch.setattr(grape_module.models, "efficientnet_b0",
                        lambda weights=None: TinyConvolutionalGrapeNet())
    monkeypatch.setattr(grape_module.torch.cuda, "is_available", lambda: False)
    ckpt = tmp_path / "grapes.pth"
    net = TinyConvolutionalGrapeNet()
    torch.save({
        "classes": list(EXPECTED_CLASSES),
        "model_name": "efficientnet_b0_grapes",
        "model_state_dict": net.state_dict(),
        "mean": [.485, .456, .406],
        "std": [.229, .224, .225],
    }, ckpt)
    digest = sha256_file(ckpt)
    kb = tmp_path / "grapes.json"
    kb.write_text(json.dumps({
        name: {"crop": "Grapes", "disease": name} for name in EXPECTED_CLASSES
    }), encoding="utf-8")
    (tmp_path / "grapes_calibration.json").write_text(json.dumps({
        "schema_version": 1, "artifact_type": "grapes_temperature_v1",
        "checkpoint_sha256": digest, "classes": list(EXPECTED_CLASSES),
        "provisional": True, "temperature": 1.5
    }), encoding="utf-8")
    (tmp_path / "grapes_ood_advisory.json").write_text(json.dumps({
        "schema_version": 1, "artifact_type": "grapes_similarity_advisory_v1",
        "checkpoint_sha256": digest, "classes": list(EXPECTED_CLASSES),
        "provisional": True,
        "fit": {
            "automatic_rejection_enabled": False,
            "similarity_threshold": .9,
            "centroids": np.eye(8, dtype=float)[:4].tolist()
        }
    }), encoding="utf-8")
    grape = grape_module.GrapesPredictionService(
        checkpoint_path=ckpt, knowledge_base_path=kb
    )
    response = grape.predict(Image.new("RGB", (256, 256), "green"))
    assert response["experimental"] is True
    assert response["calibrated"] is True
    assert response["temperature"] == 1.5
    assert response["calibration"] == "internal_validation_temperature_scaling"
    assert response["ood"]["validated_unknown_detection"] is False
    assert response["ood"]["status"] in {"low_similarity_advisory", "within_internal_range"}
    assert sum(v["confidence"] for v in response["prediction"]["top_k"]) == pytest.approx(1.0)
    assert response["gradcam_available"] is True
