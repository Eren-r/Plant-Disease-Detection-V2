import csv
import re
from pathlib import Path
from collections import defaultdict
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(".")
SOURCE = ROOT / "data/papaya/raw_clean_v3"
CSV_PATH = ROOT / "data/papaya/manifests/v4/near_label_conflicts.csv"
OUT = ROOT / "reports/papaya_near_review_v1"

if OUT.exists():
    raise FileExistsError(f"{OUT} already exists. Choose a new output folder.")

if not SOURCE.exists() or not CSV_PATH.exists():
    raise FileNotFoundError("Source images or candidate CSV not found.")

def source_group(path):
    p = Path(path.replace("\\", "/"))
    match = re.match(r"^(image_\d+)_aug_\d+$", p.stem)
    if not match:
        raise ValueError(f"Unexpected filename: {path}")
    return f"{p.parent.as_posix()}/{match.group(1)}"

with CSV_PATH.open("r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

pairs = defaultdict(list)

for row in rows:
    ga = source_group(row["image_a"])
    gb = source_group(row["image_b"])
    key = tuple(sorted((ga, gb)))
    pairs[key].append(row)

representatives = []

for key, candidates in pairs.items():
    best = min(
        candidates,
        key=lambda r: (
            float(r["rgb_mae"]),
            int(r["dhash_distance"]),
            int(r["phash_distance"])
        )
    )
    representatives.append((key, best, len(candidates)))

representatives.sort(
    key=lambda item: (
        float(item[1]["rgb_mae"]),
        int(item[1]["dhash_distance"]),
        int(item[1]["phash_distance"])
    )
)

OUT.mkdir(parents=True)

with (OUT / "selected_pairs.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "source_a", "source_b", "image_a", "image_b",
            "label_a", "label_b", "dhash_distance",
            "phash_distance", "rgb_mae", "candidate_rows"
        ]
    )
    writer.writeheader()
    for (ga, gb), row, count in representatives:
        writer.writerow({
            "source_a": ga,
            "source_b": gb,
            "image_a": row["image_a"],
            "image_b": row["image_b"],
            "label_a": row["label_a"],
            "label_b": row["label_b"],
            "dhash_distance": row["dhash_distance"],
            "phash_distance": row["phash_distance"],
            "rgb_mae": row["rgb_mae"],
            "candidate_rows": count
        })

PAGE_SIZE = 8
CARD_W, CARD_H = 560, 250
PAGE_W, PAGE_H = CARD_W * 2, CARD_H * 4
THUMB_W, THUMB_H = 260, 175

def load_thumbnail(relative_path):
    path = SOURCE / Path(relative_path.replace("\\", "/"))
    if not path.exists():
        raise FileNotFoundError(path)
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return ImageOps.contain(im, (THUMB_W, THUMB_H))

for page_no in range((len(representatives) + PAGE_SIZE - 1) // PAGE_SIZE):
    page = Image.new("RGB", (PAGE_W, PAGE_H), "white")
    draw = ImageDraw.Draw(page)

    start = page_no * PAGE_SIZE
    batch = representatives[start:start + PAGE_SIZE]

    for i, ((ga, gb), row, count) in enumerate(batch):
        x = (i % 2) * CARD_W
        y = (i // 2) * CARD_H

        draw.rectangle(
            (x + 4, y + 4, x + CARD_W - 5, y + CARD_H - 5),
            outline="black", width=2
        )

        title = (
            f"Pair {start + i + 1}: "
            f"{row['label_a']} vs {row['label_b']}"
        )
        draw.text((x + 10, y + 10), title, fill="black")

        draw.text(
            (x + 10, y + 30),
            f"{ga}  |  {gb}",
            fill="black"
        )

        left = load_thumbnail(row["image_a"])
        right = load_thumbnail(row["image_b"])

        page.paste(left, (x + 10, y + 55))
        page.paste(right, (x + 285, y + 55))

        metrics = (
            f"dHash={row['dhash_distance']}  "
            f"pHash={row['phash_distance']}  "
            f"RGB MAE={row['rgb_mae']}  "
            f"rows={count}"
        )
        draw.text((x + 10, y + 232), metrics, fill="black")

    output = OUT / f"contact_sheet_{page_no + 1:02d}.jpg"
    page.save(output, quality=92)

print("Original candidate rows:", len(rows))
print("Distinct source-group pairs:", len(representatives))
print("Contact sheets:", (len(representatives) + PAGE_SIZE - 1) // PAGE_SIZE)
print("Output folder:", OUT)
print("Selected pair report:", OUT / "selected_pairs.csv")
