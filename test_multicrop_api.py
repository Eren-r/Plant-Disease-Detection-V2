import csv
import os
import json
from pathlib import Path
from collections import defaultdict

from fastapi.testclient import TestClient
from app.api import app

CROPS = {
    "Grapes": Path("data/grapes"),
    "Mango": Path("data/mango"),
    "Papaya": Path("data/papaya/raw_clean_v4"),
    "Pomegranate (fruit)": Path("data/pomegranate"),
}

MANIFESTS = {
    "Grapes": Path("data/grapes/manifests/gvlid_provisional_v1/manifest.csv"),
    "Mango": Path("data/mango/manifests/v1/manifest.csv"),
    "Papaya": Path("data/papaya/manifests/v5/manifest.csv"),
    "Pomegranate (fruit)": Path("data/pomegranate/manifests/v1/manifest.csv"),
}

SKIP = {
    "quarantine", "duplicate_backup", "external_unknown_images",
    "backup", "__pycache__", ".git"
}

def build_file_index(root):
    paths = []
    for current, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d.lower() not in SKIP]
        for filename in files:
            paths.append(Path(current) / filename)
    return paths

def resolve_image(root, relative_path, index):
    expected = root / relative_path
    if expected.is_file():
        return expected

    parts = Path(relative_path).parts
    matches = [
        p for p in index
        if len(p.parts) >= len(parts)
        and tuple(x.lower() for x in p.parts[-len(parts):])
            == tuple(x.lower() for x in parts)
    ]

    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:
        print("AMBIGUOUS:", relative_path, "matches:", len(matches))
    else:
        print("NOT FOUND:", relative_path)
    return None

print("\n========== BUILD DATASET INDEXES ==========")
indexes = {}
for crop, root in CROPS.items():
    indexes[crop] = build_file_index(root)
    print(crop, "indexed files:", len(indexes[crop]))

print("\n========== SELECT TEST SAMPLES ==========")
samples = {}
for crop, manifest_path in MANIFESTS.items():
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    selected = {}
    for row in rows:
        if row["split"] != "test":
            continue
        selected.setdefault(row["label"], row)

    samples[crop] = []
    for label, row in selected.items():
        image = resolve_image(CROPS[crop], row["relative_path"], indexes[crop])
        if image:
            samples[crop].append((label, image))

    print(f"{crop}: {len(samples[crop])}/{len(selected)} class samples resolved")
    for label, image in samples[crop]:
        print(" ", label, "->", image)

client = TestClient(app)

print("\n========== PREDICTION API TESTS ==========")
prediction_results = []

for crop, crop_samples in samples.items():
    for expected_label, image in crop_samples:
        try:
            with image.open("rb") as f:
                response = client.post(
                    "/predict-crop",
                    data={"crop": crop},
                    files={"file": (image.name, f, "image/jpeg")}
                )

            print(f"\n[{crop}] expected={expected_label}")
            print("HTTP:", response.status_code)
            print("Content-Type:", response.headers.get("content-type"))

            if response.status_code == 200:
                payload = response.json()
                result = payload.get("result", {})
                print("Top-level keys:", list(payload.keys()))
                print("Result keys:", list(result.keys()))
                print("Disease:", json.dumps(result.get("disease"), ensure_ascii=False))
                print("Prediction:", json.dumps(result.get("prediction"), ensure_ascii=False))
                prediction_results.append((crop, expected_label, "PASS"))
            else:
                print("Error:", response.text[:1000])
                prediction_results.append((crop, expected_label, "FAIL"))

        except Exception as exc:
            print("EXCEPTION:", type(exc).__name__, str(exc)[:500])
            prediction_results.append((crop, expected_label, "ERROR"))

print("\n========== GRAD-CAM API TESTS ==========")
explanation_results = []

for crop, crop_samples in samples.items():
    if not crop_samples:
        print(crop, "SKIPPED: no resolved image")
        explanation_results.append((crop, "SKIPPED"))
        continue

    expected_label, image = crop_samples[0]
    try:
        with image.open("rb") as f:
            response = client.post(
                "/explain-crop",
                data={"crop": crop},
                files={"file": (image.name, f, "image/jpeg")}
            )

        content_type = response.headers.get("content-type", "")
        is_png = response.content.startswith(b"\x89PNG\r\n\x1a\n")

        print(f"\n[{crop}] sample={expected_label}")
        print("HTTP:", response.status_code)
        print("Content-Type:", content_type)
        print("Bytes:", len(response.content))
        print("PNG signature valid:", is_png)
        print("Predicted class header:", response.headers.get("X-Predicted-Class"))
        print("Explanation status:", response.headers.get("X-Explanation-Status"))
        print("Visualized view:", response.headers.get("X-Visualized-View"))

        passed = response.status_code == 200 and "image/png" in content_type and is_png
        explanation_results.append((crop, "PASS" if passed else "FAIL"))

        if not passed:
            print("Response:", response.text[:1000] if not is_png else "Invalid PNG response")

    except Exception as exc:
        print("EXCEPTION:", type(exc).__name__, str(exc)[:500])
        explanation_results.append((crop, "ERROR"))

print("\n========== FINAL SUMMARY ==========")
print("Prediction tests:", len(prediction_results))
for crop, label, status in prediction_results:
    print(status, "|", crop, "|", label)

print("\nGrad-CAM tests:")
for crop, status in explanation_results:
    print(status, "|", crop)

print("\nPrediction status counts:")
for status in ("PASS", "FAIL", "ERROR"):
    print(status, sum(1 for _, _, s in prediction_results if s == status))

print("\n========== TEST COMPLETE ==========")
