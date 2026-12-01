"""Lazy Grapes inference service for the unified FastAPI dashboard.

The standalone Grapes EfficientNet-B0 has its own weights, preprocessing,
Grad-CAM, optional validation-fit temperature and *provisional* embedding
similarity advisory. None is borrowed from the V2 Potato/Tomato model.
"""
from __future__ import annotations

import json
import math
import os
import threading
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

from src.utils.config import PROJECT_ROOT
from v3.grapes.reliability import read_bound_artifact, sha256_file

EXPECTED_CLASSES = (
    "Grapes_Black_rot",
    "Grapes_Esca",
    "Grapes_healthy",
    "Grapes_Leaf_blight",
)


def grape_checkpoint_path() -> Path:
    """Local default; GRAPES_MODEL_PATH can override it at API startup."""
    return Path(os.environ.get(
        "GRAPES_MODEL_PATH",
        str(PROJECT_ROOT / "models" / "grapes" / "efficientnet_b0_grapes_best.pth"),
    ))


class GrapesPredictionService:
    def __init__(self, checkpoint_path=None, knowledge_base_path=None,
                 calibration_path=None, ood_path=None):
        self.checkpoint_path = Path(checkpoint_path or grape_checkpoint_path())
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Grapes checkpoint missing: {self.checkpoint_path}. "
                "Train it first or set GRAPES_MODEL_PATH."
            )

        kb_path = Path(knowledge_base_path or PROJECT_ROOT / "knowledge_base" / "grapes.json")
        self.knowledge_base = json.loads(kb_path.read_text(encoding="utf-8"))
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        self.classes = tuple(checkpoint["classes"])
        if self.classes != EXPECTED_CLASSES:
            raise ValueError("Grapes checkpoint class order differs from the V3 training schema")
        missing = set(self.classes) - set(self.knowledge_base)
        if missing:
            raise ValueError(f"Grapes knowledge base missing classes: {sorted(missing)}")

        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(self.classes))
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.transform = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=checkpoint["mean"], std=checkpoint["std"]),
        ])
        self.lock = threading.RLock()

        # A fresh checkpoint cannot silently load stale JSON from an old run.
        checksum = sha256_file(self.checkpoint_path)
        cal_path = Path(calibration_path or os.environ.get(
            "GRAPES_CALIBRATION_PATH",
            str(self.checkpoint_path.parent / "grapes_calibration.json")
        ))
        ood_artifact_path = Path(ood_path or os.environ.get(
            "GRAPES_OOD_PATH",
            str(self.checkpoint_path.parent / "grapes_ood_advisory.json")
        ))
        calibration = read_bound_artifact(
            cal_path, checkpoint_sha256=checksum, classes=self.classes,
            artifact_type="grapes_temperature_v1"
        )
        self.calibrated = calibration is not None
        self.temperature = float(calibration["temperature"]) if calibration else 1.0
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Grapes calibration temperature must be finite and positive")

        advisory = read_bound_artifact(
            ood_artifact_path, checkpoint_sha256=checksum, classes=self.classes,
            artifact_type="grapes_similarity_advisory_v1"
        )
        self.ood_threshold = None
        self.ood_centroids = None
        if advisory:
            if advisory.get("fit", {}).get("automatic_rejection_enabled") is not False:
                raise ValueError("Grapes OOD artifact must disable automatic rejection")
            threshold = float(advisory["fit"]["similarity_threshold"])
            centroids = torch.as_tensor(advisory["fit"]["centroids"], dtype=torch.float32)
            expected_dims = getattr(self.model.classifier[1], "in_features", None)
            if (not math.isfinite(threshold)
                    or centroids.ndim != 2
                    or tuple(centroids.shape) != (len(self.classes), expected_dims)
                    or not torch.isfinite(centroids).all()
                    or torch.any(centroids.norm(dim=1) <= 1e-8)):
                raise ValueError("Invalid Grapes OOD centroids or similarity threshold")
            self.ood_threshold = threshold
            self.ood_centroids = F.normalize(centroids, dim=1).to(self.device)

    def predict(self, image: Image.Image, top_k=4) -> dict:
        if not isinstance(image, Image.Image):
            raise TypeError("image must be a PIL image")
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with self.lock, torch.inference_mode():
            embedding = None
            if self.ood_centroids is not None:
                features = self.model.features(tensor)
                pooled = self.model.avgpool(features)
                embedding = torch.flatten(pooled, 1)
                logits = self.model.classifier(embedding)
            else:
                logits = self.model(tensor)
            scores = torch.softmax(logits / self.temperature, dim=1)[0]
            values, indices = scores.topk(min(top_k, len(self.classes)))
            rankings = [
                {"class": self.classes[int(index)], "confidence": float(score)}
                for score, index in zip(values.cpu().tolist(), indices.cpu().tolist())
            ]
            ood = None
            if embedding is not None:
                similarity = F.normalize(embedding, dim=1) @ self.ood_centroids.T
                nearest_similarity, nearest_idx = similarity[0].max(dim=0)
                value = float(nearest_similarity.item())
                flagged = value < self.ood_threshold
                ood = {
                    "status": "low_similarity_advisory" if flagged else "within_internal_range",
                    "is_ood": bool(flagged),
                    "similarity": value,
                    "threshold": self.ood_threshold,
                    "nearest_class": self.classes[int(nearest_idx.item())],
                    "validated_unknown_detection": False,
                    "warning": (
                        "Experimental similarity comparison against internal GVLiD class centroids. "
                        "Not a validated unknown-crop detector or automatic rejection decision."
                    ),
                }

        winner = rankings[0]
        runner_up = rankings[1]["confidence"] if len(rankings) > 1 else 0.0
        return {
            "model": "EfficientNet-B0 (Grapes V3 experimental)",
            "device": str(self.device),
            "experimental": True,
            "calibration": "internal_validation_temperature_scaling" if self.calibrated else "none",
            "calibrated": self.calibrated,
            "temperature": self.temperature if self.calibrated else None,
            "ood": ood,
            "gradcam_available": True,
            "crop_selection": "Grapes (user-selected, not automatically verified)",
            "warning": (
                "Provisional Grapes model. Validation-fit calibration and/or similarity "
                "advisory are not substitutes for independent field and expert review."
                if self.calibrated or ood is not None else
                "Provisional four-class Grapes model. Scores are uncalibrated; "
                "crop identification, unknown-input rejection, vineyard-level "
                "validation and agronomist review are pending."
            ),
            "prediction": {
                "class": winner["class"],
                "confidence": winner["confidence"],
                "second_best_confidence": runner_up,
                "margin": winner["confidence"] - runner_up,
                "top_k": rankings,
            },
            "disease": self.knowledge_base[winner["class"]],
        }

    def explain(self, image: Image.Image):
        from v3.grapes.explain import generate_grapes_gradcam
        return generate_grapes_gradcam(self, image)


@lru_cache(maxsize=1)
def get_grape_service() -> GrapesPredictionService:
    """Load weights once on first Grapes request; reuse model across requests."""
    return GrapesPredictionService()
