"""Fit and evaluate reliability without modifying the trained weights.

Train/val determine the temperature and similarity centroids. The held-out
test split is evaluated with frozen artifacts. External evaluations are
optional and do not tune thresholds. Activation is separate and explicit.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score, confusion_matrix, roc_auc_score

from v3.expansion.specs import BY_KEY, CropSpec
from v3.grapes.service import GrapesPredictionService, EXPECTED_CLASSES
from v3.expansion.service import ExpansionService, artifact_paths
from v3.expansion.train import ManifestImages
from v3.grapes.fit_reliability import collect, write_json, UnknownImages
from v3.grapes.reliability import (fit_temperature, fit_ood_advisory,
    normalize_embeddings, sha256_file, nll, ece)
from v3.expansion.prepare import EXTENSIONS, label_for


def checked_rows(spec, manifest, raw):
    root = raw.resolve()
    with manifest.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    group_splits, hashes, names = {}, {}, set()
    for row in rows:
        split = row["split"]
        path = (root / row["relative_path"]).resolve()
        if (split not in {"train", "val", "test"} or row["label"] not in spec.classes
                or not row["group_id"] or not path.is_relative_to(root)
                or not path.is_file() or path in names):
            raise ValueError("Invalid or repeated manifest row")
        names.add(path)
        digest = sha256_file(path)
        if digest != row["sha256"]:
            raise ValueError("Image changed since audit")
        for mapping, key in ((group_splits, row["group_id"]), (hashes, digest)):
            if mapping.setdefault(key, split) != split:
                raise ValueError("Cross-split leakage")
    for split in ("train", "val", "test"):
        if {r["label"] for r in rows if r["split"] == split} != set(spec.classes):
            raise ValueError(f"Missing classes in {split}")
    return rows


def score(embeddings, centroids):
    return (normalize_embeddings(embeddings) @ centroids.T).max(axis=1)


def fit(args):
    spec = BY_KEY[args.crop]
    svc = ExpansionService(spec, require_activation=False, use_artifacts=False)
    paths = artifact_paths(spec)
    if any(paths[key].exists() for key in ("calibration", "ood", "activation")):
        raise FileExistsError("Existing reliability artifacts; preserve and review before starting a new version")
    if args.batch_size < 1 or not 0 < args.tail_fraction < 1:
        raise ValueError("Invalid batch size or tail fraction")
    if sha256_file(args.manifest) != svc.manifest_sha256:
        raise ValueError("Manifest does not match the training checkpoint")
    rows = checked_rows(spec, args.manifest, args.raw_root)
    data = {}
    for split in ("train", "val", "test"):
        # Use deterministic validation preprocessing on all splits, including train.
        ds = ManifestImages(rows, args.raw_root, split, spec.classes)
        ds.transform = svc.transform
        data[split] = collect(svc, ds, args.batch_size)
        print(f"Collected {split}: {len(ds)}")
    val_logits, val_embeddings, val_labels = data["val"]
    _, train_embeddings, train_labels = data["train"]
    cal = fit_temperature(val_logits, val_labels)
    ood = fit_ood_advisory(train_embeddings, train_labels, val_embeddings,
                           spec.classes, tail_fraction=args.tail_fraction)
    base = {"schema_version": 1, "model": f"efficientnet_b0_{spec.key}",
            "crop": spec.name, "organ": spec.organ, "classes": list(spec.classes),
            "checkpoint_sha256": sha256_file(spec.checkpoint),
            "manifest_sha256": svc.manifest_sha256, "provisional": True,
            "field_validation_completed": False,
            "created_at_utc": datetime.now(timezone.utc).isoformat()}
    cal_art = dict(base, artifact_type=f"{spec.key}_temperature_v1", fit_split="val", **cal)
    ood_art = dict(base, artifact_type=f"{spec.key}_similarity_advisory_v1", fit=ood)
    logits, embeddings, labels = data["test"]
    scores = score(embeddings, np.asarray(ood["centroids"]))
    pred = logits.argmax(axis=1)
    metrics = dict(base, test_images=len(labels), test_accuracy=float(accuracy_score(labels, pred)),
                   test_macro_f1=float(f1_score(labels, pred, labels=list(range(len(spec.classes))),
                                              average="macro", zero_division=0)),
                   test_nll_before=nll(logits, labels, 1.0),
                   test_nll_after=nll(logits, labels, cal["temperature"]),
                   test_ece_before=ece(logits, labels, 1.0),
                   test_ece_after=ece(logits, labels, cal["temperature"]),
                   test_low_similarity_fraction=float((scores < ood["similarity_threshold"]).mean()),
                   confusion_matrix=confusion_matrix(labels, pred, labels=list(range(len(spec.classes)))).tolist(),
                   warning="Internal test only; does not establish field reliability.")
    out = args.out_dir
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a fresh report folder")
    write_json(paths["calibration"], cal_art)
    write_json(paths["ood"], ood_art)
    metrics["artifact_hashes"] = {key: sha256_file(paths[key]) for key in ("calibration", "ood")}
    write_json(out / "frozen_test_reliability.json", metrics)
    print(json.dumps(metrics, indent=2))


def external(args):
    if args.crop == "grapes":
        spec = CropSpec("grapes", "Grapes", "leaf", EXPECTED_CLASSES, "GVLiD v5", "10.17632/wkymf8bhcg.5")
        svc = GrapesPredictionService()
        centroids, threshold = svc.ood_centroids, svc.ood_threshold
    else:
        spec = BY_KEY[args.crop]
        svc = ExpansionService(spec, require_activation=False)
        centroids, threshold = svc.centroids, svc.threshold
    if not svc.calibrated or centroids is None:
        raise ValueError("Fit frozen reliability artifacts first")
    if args.batch_size < 1:
        raise ValueError("Invalid batch size")
    if not args.raw_root.is_dir():
        raise FileNotFoundError(args.raw_root)
    root = args.raw_root.resolve()
    raw_hashes = {sha256_file(p) for p in root.rglob("*")
                  if p.is_file() and p.suffix.lower() in EXTENSIONS}
    seen = set()
    results = []
    for kind, directory in (("known", args.known_root), ("unknown", args.unknown_root)):
        if directory is None:
            continue
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        paths = sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
        if not paths:
            raise ValueError(f"Empty {kind} collection")
        from PIL import Image
        for path in paths:
            digest = sha256_file(path)
            if digest in raw_hashes or digest in seen:
                raise ValueError(f"Duplicate or exact raw overlap: {path}")
            seen.add(digest)
            rel = path.relative_to(directory)
            label = label_for(rel, spec) if kind == "known" else None
            if kind == "known" and label is None:
                raise ValueError(f"Unrecognized known class: {path}")
            with Image.open(path) as image:
                result = svc.predict(image, top_k=len(spec.classes))
            true_probability = next((item['confidence'] for item in result['prediction']['top_k'] if item['class'] == label), None)
            results.append({"kind": kind, "category": rel.parts[0] if len(rel.parts)>1 else kind,
                            "relative_path": rel.as_posix(), "true_class": label or "",
                            "predicted_class": result["prediction"]["class"],
                            "confidence": result["prediction"]["confidence"], "true_class_probability": true_probability,
                            "similarity": result["ood"]["similarity"],
                            "flagged": result["ood"]["is_ood"]})
    if not results:
        raise ValueError("Supply --known-root and/or --unknown-root")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError("Use a fresh external evaluation report directory")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "all_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    known = [r for r in results if r["kind"] == "known"]
    unknown = [r for r in results if r["kind"] == "unknown"]
    metrics = {"crop": spec.name, "organ": spec.organ, "threshold": threshold,
               "known_images": len(known), "unknown_images": len(unknown),
               "warning": "Exploratory; exact dedup only. Provenance, near-duplicates and independent source groups must be verified."}
    if known:
        actual = [r["true_class"] for r in known]
        pred = [r["predicted_class"] for r in known]
        metrics.update(known_accuracy=float(accuracy_score(actual, pred)),
            known_macro_f1=float(f1_score(actual, pred, labels=list(spec.classes), average="macro", zero_division=0)),
            known_support=dict(Counter(actual)), known_low_similarity_fraction=sum(r["flagged"] for r in known)/len(known),
            known_confusion_matrix=confusion_matrix(actual, pred, labels=list(spec.classes)).tolist(),
            known_classification_report=classification_report(actual, pred, labels=list(spec.classes), output_dict=True, zero_division=0),
            known_nll=float(-np.log(np.maximum([r["true_class_probability"] for r in known],1e-15)).mean()))
        confidences = np.asarray([r["confidence"] for r in known])
        correct = np.asarray([a == p for a,p in zip(actual,pred)])
        metrics["known_top_label_ece"] = sum(
            float(mask.mean()) * abs(float(correct[mask].mean()) - float(confidences[mask].mean()))
            for lo, hi in zip(np.linspace(0,1,16)[:-1], np.linspace(0,1,16)[1:])
            for mask in [(confidences>lo)&(confidences<=hi)] if mask.any())
    if unknown:
        metrics["unknown_false_accept_fraction"] = sum(not r["flagged"] for r in unknown)/len(unknown)
        metrics["unknown_categories"] = {cat: {"images": len(group),
            "flagged": sum(r["flagged"] for r in group),
            "missed": sum(not r["flagged"] for r in group)}
            for cat in sorted({r["category"] for r in unknown})
            for group in [[r for r in unknown if r["category"] == cat]]}
    if known and unknown:
        metrics["roc_auc_known_vs_unknown"] = float(roc_auc_score(
            [1]*len(known)+[0]*len(unknown), [r["similarity"] for r in known+unknown]))
    write_json(args.out_dir / "summary.json", metrics)
    print(json.dumps(metrics, indent=2))


def activate(args):
    spec = BY_KEY[args.crop]
    svc = ExpansionService(spec, require_activation=False)
    paths = artifact_paths(spec)
    if not svc.calibrated or svc.centroids is None:
        raise ValueError("Missing matching fitted artifacts")
    report = json.loads(args.test_report.read_text(encoding="utf-8"))
    if (report.get("checkpoint_sha256") != sha256_file(spec.checkpoint)
            or report.get("manifest_sha256") != svc.manifest_sha256
            or report.get("organ") != spec.organ or report.get("crop") != spec.name
            or report.get("test_images", 0) <= 0
            or any(report.get("artifact_hashes", {}).get(key) != sha256_file(paths[key])
                   for key in ("calibration", "ood"))):
        raise ValueError("Frozen test report does not match model")
    if not args.reviewed_experimental:
        raise ValueError("Review test metrics, failures and limitations first, then explicitly acknowledge experimental deployment")
    if paths["activation"].exists():
        raise FileExistsError("An activation marker already exists; preserve it")
    marker = {"crop": spec.name, "organ": spec.organ, "experimental_only": True,
              "field_validation_completed": False,
              "test_report_sha256": sha256_file(args.test_report),
              "hashes": {key: sha256_file(paths[key]) for key in ("checkpoint", "calibration", "ood")}}
    write_json(paths["activation"], marker)
    print(f"Activated {spec.name} for experimental dashboard only")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crop", choices=(*BY_KEY, "grapes"), required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--raw-root", type=Path, required=True)
    f.add_argument("--manifest", type=Path, required=True)
    f.add_argument("--out-dir", type=Path, required=True)
    f.add_argument("--batch-size", type=int, default=8)
    f.add_argument("--tail-fraction", type=float, default=.05)
    e = sub.add_parser("external")
    e.add_argument("--raw-root", type=Path, required=True)
    e.add_argument("--known-root", type=Path)
    e.add_argument("--unknown-root", type=Path)
    e.add_argument("--out-dir", type=Path, required=True)
    e.add_argument("--batch-size", type=int, default=8)
    a = sub.add_parser("activate")
    a.add_argument("--test-report", type=Path, required=True)
    a.add_argument("--reviewed-experimental", action="store_true")
    args = parser.parse_args()
    if args.crop == "grapes" and args.command != "external":
        parser.error("Grapes baseline is frozen; use external only")
    {"fit": fit, "external": external, "activate": activate}[args.command](args)


if __name__ == "__main__":
    main()
