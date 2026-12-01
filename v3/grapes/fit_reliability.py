"""Fit optional Grapes calibration and similarity *advisory* artifacts.

Run on LOCAL GVLiD training and validation files; never use the test split
to tune thresholds. Writes JSON alongside the local Grapes checkpoint, so
Docker's existing read-only models/grapes mount will see the artifacts.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from v3.grapes.reliability import (
    fit_ood_advisory, fit_temperature, normalize_embeddings, sha256_file
)
from v3.grapes.service import EXPECTED_CLASSES, GrapesPredictionService


class ImageRows(Dataset):
    def __init__(self, rows: list[dict], raw_root: Path, transform):
        self.rows = rows
        self.root = raw_root.resolve()
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = (self.root / row["relative_path"]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Manifest contains a path outside the raw data root")
        with Image.open(path) as img:
            tensor = self.transform(img.convert("RGB"))
        return tensor, EXPECTED_CLASSES.index(row["label"])


class UnknownImages(Dataset):
    EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    def __init__(self, root: Path, transform, limit: int):
        if not root.is_dir():
            raise FileNotFoundError(root)
        self.paths = sorted(p for p in root.rglob("*")
                            if p.is_file() and p.suffix.lower() in self.EXTENSIONS)[:limit]
        if not self.paths:
            raise ValueError("No usable unknown/negative images found")
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as img:
            return self.transform(img.convert("RGB")), -1


def read_manifest(path: Path, root: Path) -> dict[str, list]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    required = {"relative_path", "label", "split", "group_id"}
    if not rows or any(not required.issubset(row) for row in rows):
        raise ValueError("Manifest missing required fields")
    split_rows = {s: [] for s in ("train", "val", "test")}
    group_splits: dict[str, str] = {}
    for row in rows:
        split = row["split"]
        if split not in split_rows or row["label"] not in EXPECTED_CLASSES:
            raise ValueError("Invalid manifest split or Grapes label")
        group = row["group_id"]
        if not group:
            raise ValueError("Manifest group IDs cannot be empty")
        if group in group_splits and group_splits[group] != split:
            raise ValueError("Cross-split group leakage detected")
        group_splits[group] = split
        full_path = (root.resolve() / row["relative_path"]).resolve()
        if not full_path.is_relative_to(root.resolve()) or not full_path.is_file():
            raise FileNotFoundError(f"Invalid or missing manifest image: {row['relative_path']}")
        split_rows[split].append(row)
    if not split_rows["train"] or not split_rows["val"]:
        raise ValueError("Both training and validation data are required")
    if set(r["label"] for r in split_rows["val"]) != set(EXPECTED_CLASSES):
        raise ValueError("All four classes must be represented in validation")
    return split_rows


@torch.inference_mode()
def collect(service: GrapesPredictionService, data, batch_size: int):
    loader = DataLoader(
        data, batch_size=batch_size, shuffle=False, num_workers=0,
        pin_memory=(service.device.type == "cuda")
    )
    logits_list, embeddings_list, labels_list = [], [], []
    for images, labels in loader:
        images = images.to(service.device)
        features = service.model.features(images)
        # Match torchvision EfficientNet forward: features -> avgpool ->
        # flatten -> classifier, with dropout inactive in model.eval().
        pooled = service.model.avgpool(features)
        embeddings = torch.flatten(pooled, 1)
        logits = service.model.classifier(embeddings)
        logits_list.append(logits.float().cpu().numpy())
        embeddings_list.append(embeddings.float().cpu().numpy())
        labels_list.append(labels.numpy())
    return (
        np.concatenate(logits_list), np.concatenate(embeddings_list),
        np.concatenate(labels_list)
    )


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def run(args):
    if args.batch_size < 1 or args.max_negatives < 1:
        raise ValueError("batch-size and max-negatives must be positive")
    split_rows = read_manifest(args.manifest, args.raw_root)
    service = GrapesPredictionService(checkpoint_path=args.checkpoint)
    checkpoint_hash = sha256_file(args.checkpoint)
    base = {
        "schema_version": 1,
        "model": "efficientnet_b0_grapes",
        "checkpoint_sha256": checkpoint_hash,
        "classes": list(EXPECTED_CLASSES),
        "manifest_sha256": sha256_file(args.manifest),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "provisional": True,
        "field_validation_completed": False,
        "warning": ("Internal grouped GVLiD training/validation only. "
                    "Do not use as farm-independent clinical or agricultural diagnostic proof."),
    }
    print(f"Grapes reliability fitting on {service.device}: {args.mode}")
    val = ImageRows(split_rows["val"], args.raw_root, service.transform)
    val_logits, val_embeddings, val_labels = collect(service, val, args.batch_size)

    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    if args.mode in {"calibration", "both"}:
        fit = fit_temperature(val_logits, val_labels)
        cal = dict(base, artifact_type="grapes_temperature_v1",
                   fit_split="val", **fit)
        write_json(args.artifact_dir / "grapes_calibration.json", cal)
        print("Calibration:", {k: fit[k] for k in ("temperature", "ece_before", "ece_after", "nll_before", "nll_after")})
        print("Saved:", args.artifact_dir / "grapes_calibration.json")

    if args.mode in {"ood", "both"}:
        train = ImageRows(split_rows["train"], args.raw_root, service.transform)
        _, train_embeddings, train_labels = collect(service, train, args.batch_size)
        fit = fit_ood_advisory(
            train_embeddings, train_labels, val_embeddings,
            EXPECTED_CLASSES, tail_fraction=args.tail_fraction
        )
        details = dict(base, artifact_type="grapes_similarity_advisory_v1", fit=fit)
        if args.unknown_root is not None:
            unknown = UnknownImages(args.unknown_root, service.transform, args.max_negatives)
            _, negative_embeddings, _ = collect(service, unknown, args.batch_size)
            centroids = np.asarray(fit["centroids"], dtype=np.float64)
            known_scores = (normalize_embeddings(val_embeddings) @ centroids.T).max(axis=1)
            negative_scores = (normalize_embeddings(negative_embeddings) @ centroids.T).max(axis=1)
            details["unknown_image_exploratory_evaluation"] = {
                "unknown_images": len(negative_scores),
                "known_val_images": len(known_scores),
                "unknown_false_accept_fraction": float(
                    (negative_scores >= fit["similarity_threshold"]).mean()
                ),
                "known_val_low_similarity_fraction": float(
                    (known_scores < fit["similarity_threshold"]).mean()
                ),
                "roc_auc_known_vs_unknown": float(roc_auc_score(
                    np.r_[np.ones(len(known_scores)), np.zeros(len(negative_scores))],
                    np.r_[known_scores, negative_scores]
                )),
                "warning": ("Exploratory only; provenance, field diversity and crop coverage "
                            "must be reviewed. This evaluation did not optimize the threshold."),
            }
        write_json(args.artifact_dir / "grapes_ood_advisory.json", details)
        print("Similarity advisory:", {
            "threshold": fit["similarity_threshold"],
            "validation_fraction_below_threshold": fit["validation_fraction_below_threshold"],
            "externally_validated_unknown_detection": False,
        })
        print("Saved:", args.artifact_dir / "grapes_ood_advisory.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--artifact-dir", type=Path, default=Path("models/grapes"))
    parser.add_argument("--mode", choices=("calibration", "ood", "both"), default="both")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--tail-fraction", type=float, default=.05)
    parser.add_argument("--unknown-root", type=Path, default=None,
                        help="Optional external negative examples for exploratory evaluation ONLY")
    parser.add_argument("--max-negatives", type=int, default=500)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
