"""Lazy experimental inference for explicitly activated crop/organ models."""
from __future__ import annotations

import json
import math
import threading
from functools import lru_cache

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from v3.expansion.specs import SPECS
from v3.expansion.train import build_model
from v3.grapes.reliability import read_bound_artifact, sha256_file
from v3.grapes.explain import generate_grapes_gradcam


def artifact_paths(spec):
    return {name: spec.folder / filename for name, filename in {
        "checkpoint": spec.checkpoint.name,
        "calibration": "calibration.json", "ood": "ood_advisory.json",
        "activation": "experimental_activation.json",
    }.items()}


def activation_present(spec):
    paths = artifact_paths(spec)
    return all(path.is_file() for path in paths.values())


def check_activation(spec):
    if not activation_present(spec):
        raise FileNotFoundError("Experimental crop is not activated; complete training and reliability fitting first")
    paths = artifact_paths(spec)
    marker = json.loads(paths["activation"].read_text(encoding="utf-8"))
    if (marker.get("crop") != spec.name or marker.get("organ") != spec.organ
            or marker.get("experimental_only") is not True):
        raise ValueError("Invalid crop activation marker")
    for key in ("checkpoint", "calibration", "ood"):
        if marker.get("hashes", {}).get(key) != sha256_file(paths[key]):
            raise ValueError(f"Activation no longer matches {key}; review new artifacts")


class ExpansionService:
    def __init__(self, spec, *, require_activation=True, use_artifacts=True, device=None):
        self.spec = spec
        self.classes = spec.classes
        if require_activation:
            check_activation(spec)
        checkpoint = torch.load(spec.checkpoint, map_location="cpu", weights_only=True)
        if (tuple(checkpoint["classes"]) != self.classes
                or checkpoint.get("crop") != spec.name or checkpoint.get("organ") != spec.organ
                or checkpoint.get("smoke") is not False):
            raise ValueError("Wrong crop/organ, class order or smoke checkpoint")
        self.manifest_sha256 = checkpoint["manifest_sha256"]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = build_model(self.classes, pretrained=False)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model.to(self.device).eval()
        self.transform = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
            transforms.Normalize(checkpoint["mean"], checkpoint["std"]),
        ])
        self.lock = threading.RLock()
        self.temperature = 1.0
        self.calibrated = False
        self.centroids = None
        self.threshold = None
        if use_artifacts:
            paths = artifact_paths(spec)
            digest = sha256_file(spec.checkpoint)
            cal = read_bound_artifact(paths["calibration"], checkpoint_sha256=digest,
                classes=self.classes, artifact_type=f"{spec.key}_temperature_v1")
            ood = read_bound_artifact(paths["ood"], checkpoint_sha256=digest,
                classes=self.classes, artifact_type=f"{spec.key}_similarity_advisory_v1")
            for artifact in (cal, ood):
                if artifact and (artifact.get("manifest_sha256") != self.manifest_sha256
                                 or artifact.get("organ") != spec.organ):
                    raise ValueError("Reliability artifact provenance mismatch")
            if cal:
                self.temperature = float(cal["temperature"])
                if not math.isfinite(self.temperature) or self.temperature <= 0:
                    raise ValueError("Invalid temperature")
                self.calibrated = True
            if ood:
                fit = ood["fit"]
                if fit.get("automatic_rejection_enabled") is not False:
                    raise ValueError("Automatic rejection is prohibited")
                self.threshold = float(fit["similarity_threshold"])
                centroids = torch.as_tensor(fit["centroids"], dtype=torch.float32)
                dim = self.model.classifier[1].in_features
                if (centroids.shape != (len(self.classes), dim)
                        or not torch.isfinite(centroids).all()
                        or torch.any(centroids.norm(dim=1) < 1e-8)
                        or not math.isfinite(self.threshold) or not -1 <= self.threshold <= 1):
                    raise ValueError("Invalid similarity artifact")
                self.centroids = F.normalize(centroids, dim=1).to(self.device)

    def predict(self, image: Image.Image, top_k=5):
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with self.lock, torch.inference_mode():
            embedding = torch.flatten(self.model.avgpool(self.model.features(tensor)), 1)
            logits = self.model.classifier(embedding)
            probabilities = torch.softmax(logits / self.temperature, dim=1)[0]
            values, indices = probabilities.topk(min(top_k, len(self.classes)))
            rankings = [{"class": self.classes[i], "confidence": p}
                        for p, i in zip(values.tolist(), indices.tolist())]
            advisory = None
            if self.centroids is not None:
                sims = (F.normalize(embedding, dim=1) @ self.centroids.T)[0]
                score, idx = sims.max(0)
                score = float(score)
                flagged = score < self.threshold
                advisory = {
                    "status": "low_similarity_advisory" if flagged else "within_internal_range",
                    "is_ood": flagged, "similarity": score, "threshold": self.threshold,
                    "nearest_class": self.classes[int(idx)],
                    "validated_unknown_detection": False,
                    "warning": "Similarity is an internal advisory, not verified crop/organ identity or rejection.",
                }
        winner = rankings[0]
        name = winner["class"].split("_", 1)[1].replace("_", " ")
        healthy = name.lower() == "healthy"
        runner_up = rankings[1]["confidence"] if len(rankings) > 1 else 0.0
        return {
            "model": f"EfficientNet-B0 ({self.spec.name} experimental)",
            "device": str(self.device), "experimental": True,
            "crop_selection": f"{self.spec.name} (user-selected {self.spec.organ}, not verified)",
            "organ": self.spec.organ, "gradcam_available": True,
            "calibrated": self.calibrated,
            "calibration": "internal_validation_temperature_scaling" if self.calibrated else "none",
            "temperature": self.temperature if self.calibrated else None,
            "ood": advisory,
            "warning": "Research screening only; independent field evaluation and expert review pending.",
            "prediction": {"class": winner["class"], "confidence": winner["confidence"],
                           "second_best_confidence": runner_up,
                           "margin": winner["confidence"] - runner_up, "top_k": rankings},
            "disease": {"crop": self.spec.name, "disease": name,
                        "status": "healthy_prediction" if healthy else "target_condition_prediction",
                        "severity": "not_assessed",
                        "symptoms": ["Dataset class prediction only; symptoms require expert confirmation."],
                        "general_management": ["Obtain an expert assessment before choosing treatment."],
                        "advisory": "A photo cannot rule out other conditions or establish a treatment.",
                        "review_status": "pending_agronomist_review"},
        }

    def explain(self, image):
        # Existing helper uses only model, transform, lock, device and class list.
        return generate_grapes_gradcam(self, image)


@lru_cache(maxsize=1)
def get_expansion_service(crop):
    # Keep only one new crop cached. CPU serving avoids exhausting 4 GB GPU
    # with existing V2/Grapes models. Local fitting still uses CUDA.
    return ExpansionService(SPECS[crop], device="cpu")
