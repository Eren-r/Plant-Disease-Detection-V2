import inspect
import csv
from pathlib import Path

from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from app.api import app

print("\n========== ENDPOINT SOURCE ==========")

for route in app.routes:
    if isinstance(route, APIRoute) and route.path in ("/predict-crop", "/explain-crop"):
        print("\nROUTE:", route.path)
        print(inspect.getsource(route.endpoint))

print("\n========== GRAPES PREDICTION RESPONSE ==========")

manifest = Path("data/grapes/manifests/gvlid_provisional_v1/manifest.csv")

with manifest.open("r", encoding="utf-8-sig", newline="") as f:
    row = next(r for r in csv.DictReader(f) if r["split"] == "test")

image = Path("data/grapes") / row["relative_path"]

with image.open("rb") as f:
    response = TestClient(app).post(
        "/predict-crop",
        data={"crop": "Grapes"},
        files={"file": (image.name, f, "image/jpeg")}
    )

print("HTTP:", response.status_code)
print("Content-Type:", response.headers.get("content-type"))
print("Response:", response.text[:3000])

