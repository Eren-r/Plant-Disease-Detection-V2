import csv
from pathlib import Path

root = Path("data/papaya/raw_clean_v4")
manifest = Path("data/papaya/manifests/v5/manifest.csv")

print("Raw clean v4 exists:", root.exists())

with manifest.open("r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

selected = {}
for row in rows:
    if row["split"] == "test":
        selected.setdefault(row["label"], row)

print("\n========== PAPAYA TEST PATHS ==========")
resolved = 0

for label, row in selected.items():
    image = root / row["relative_path"]
    exists = image.is_file()

    print(
        "FOUND" if exists else "MISSING",
        "|", label,
        "|", image
    )

    if exists:
        resolved += 1

print("\nResolved:", resolved, "/", len(selected))
