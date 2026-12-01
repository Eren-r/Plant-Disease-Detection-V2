"""Reusable, testable Grapes V3 calibration and novelty *advisory* utilities.

No thresholds are bundled with the application. All model-specific artifacts
must be fitted locally, tied to the exact checkpoint and reviewed before use.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=1, keepdims=True)


def nll(logits: np.ndarray, targets: np.ndarray, temperature=1.0) -> float:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    probs = softmax(np.asarray(logits, dtype=np.float64) / temperature)
    labels = np.asarray(targets, dtype=np.int64)
    return float(-np.log(np.maximum(probs[np.arange(len(labels)), labels], 1e-15)).mean())


def ece(logits: np.ndarray, targets: np.ndarray, temperature=1.0, bins=15) -> float:
    probs = softmax(np.asarray(logits, dtype=np.float64) / temperature)
    labels = np.asarray(targets, dtype=np.int64)
    confidence, pred = probs.max(axis=1), probs.argmax(axis=1)
    error = 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1],
                      np.linspace(0, 1, bins + 1)[1:]):
        inside = (confidence > lo) & (confidence <= hi)
        if inside.any():
            error += float(inside.mean()) * abs(
                float((pred[inside] == labels[inside]).mean()) - float(confidence[inside].mean())
            )
    return float(error)


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> dict:
    logits = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    if logits.ndim != 2 or len(targets) != len(logits) or len(targets) < 8:
        raise ValueError("Expected at least eight validation logits with aligned labels")
    if not np.isfinite(logits).all() or (targets < 0).any() or (targets >= logits.shape[1]).any():
        raise ValueError("Invalid logits or target class indices")
    # A bounded optimization avoids zero/negative temperatures and is deterministic.
    result = minimize_scalar(
        lambda log_t: nll(logits, targets, math.exp(log_t)),
        bounds=(math.log(.05), math.log(20.0)), method="bounded",
    )
    if not result.success:
        raise RuntimeError("Temperature optimizer did not converge")
    t_candidate = float(math.exp(result.x))
    temperature = t_candidate if nll(logits, targets, t_candidate) < nll(logits, targets) else 1.0
    return {
        "temperature": temperature,
        "samples": int(len(targets)),
        "accuracy": float((logits.argmax(axis=1) == targets).mean()),
        "nll_before": nll(logits, targets),
        "nll_after": nll(logits, targets, temperature),
        "ece_before": ece(logits, targets),
        "ece_after": ece(logits, targets, temperature),
        "optimization": "validation_minimum_nll_bounded_log_temperature",
    }


def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    x = np.asarray(embeddings, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite 2D embedding array")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if (norms <= 1e-12).any():
        raise ValueError("Zero-norm embeddings")
    return x / norms


def fit_ood_advisory(train_embeddings, train_labels, val_embeddings, classes, tail_fraction=.05) -> dict:
    """Train-only class prototypes; validation-ID lower-tail threshold.

    This CANNOT establish unknown-image detection without curated external
    negative/unknown examples. Never use as an automatic rejection criterion.
    """
    tr = normalize_embeddings(train_embeddings)
    va = normalize_embeddings(val_embeddings)
    y = np.asarray(train_labels, dtype=np.int64)
    n_classes = len(classes)
    if len(tr) != len(y) or tr.shape[1] != va.shape[1] or len(va) < 8:
        raise ValueError("Incompatible train/validation feature arrays")
    if not 0.0 < tail_fraction < .5:
        raise ValueError("tail_fraction must be between 0 and 0.5")
    centroids = []
    for label in range(n_classes):
        subset = tr[y == label]
        if len(subset) < 2:
            raise ValueError(f"Too few training embeddings for class {label}")
        centroid = subset.mean(axis=0, keepdims=True)
        centroids.append(normalize_embeddings(centroid)[0])
    means = np.stack(centroids)
    scores = (va @ means.T).max(axis=1)
    threshold = float(np.quantile(scores, tail_fraction))
    return {
        "centroids": means.tolist(),
        "similarity_threshold": threshold,
        "validation_images": len(va),
        "validation_fraction_below_threshold": float((scores < threshold).mean()),
        "train_images": len(tr),
        "tail_fraction": float(tail_fraction),
        "method": "class_centroids_cosine_max_on_train__id_val_lower_tail",
        "automatic_rejection_enabled": False,
        "externally_validated_unknown_detection": False,
    }


def read_bound_artifact(path, *, checkpoint_sha256: str, classes, artifact_type: str) -> dict | None:
    """Missing artifact is allowed; mismatched artifacts are rejected."""
    file = Path(path)
    if not file.is_file():
        return None
    data = json.loads(file.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or data.get("artifact_type") != artifact_type:
        raise ValueError(f"Invalid {artifact_type} artifact schema: {file}")
    if data.get("checkpoint_sha256") != checkpoint_sha256:
        raise ValueError(f"{artifact_type} artifact is for a different checkpoint: {file}")
    if data.get("classes") != list(classes):
        raise ValueError(f"{artifact_type} artifact class order mismatch: {file}")
    if data.get("provisional") is not True:
        raise ValueError(f"{artifact_type} must be explicitly marked provisional: {file}")
    return data
