import csv
import os
from pathlib import Path
from collections import Counter

root = Path("data/grapes")
manifest = root / "manifests/gvlid_provisional_v1/manifest.csv"

print("\n========== GRAPES DATA FOLDERS ==========")
for p in sorted(root.iterdir()):
    if p.is_dir() and p.name not in {"manifests", "duplicate_backup", "quarantine", "external_unknown_images"}:
        print(p, "directories:", sum(1 for x in p.iterdir() if x.is_dir()))

print("\n========== MANIFEST PATH CHECK ==========")
with manifest.open("r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

test_rows = [r for r in rows if r["split"] == "test"]
print("Test rows:", len(test_rows))
print("Manifest labels:", dict(Counter(r["label"] for r in test_rows)))

for row in test_rows[:12]:
    rel = Path(row["relative_path"])
    expected = root / rel
    print(
        "FOUND" if expected.is_file() else "MISSING",
        "|", row["label"],
        "|", row["relative_path"]
    )

print("\n========== SEARCH MISSING TEST FILENAMES ==========")
skip = {"duplicate_backup", "quarantine", "external_unknown_images", "backup", "__pycache__"}
search_rows = [r for r in test_rows if not (root / r["relative_path"]).is_file()][:12]

for row in search_rows:
    filename = Path(row["relative_path"]).name
    matches = []
    for current, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d.lower() not in skip]
        if filename in files:
            matches.append(str(Path(current) / filename))
    print("\n", filename)
    for match in matches[:5]:
        print("  ", match)
    if not matches:
        print("   NO MATCH FOUND")

print("\n========== COMPLETE ==========")
