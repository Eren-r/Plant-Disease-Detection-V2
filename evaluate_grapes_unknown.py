"""Evaluate frozen Grapes similarity advisory on local unknown images.
Place in the repository root and run with the existing .venv.
No training, threshold fitting, file deletion, or model modification.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
from v3.grapes.service import GrapesPredictionService

CATEGORIES = ('non_leaf', 'other_crop', 'potato', 'tomato', 'unsupported_grape_conditions')
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def images(root):
    return sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--unknown-root', type=Path, default=Path('data/grapes/external_unknown_images'))
    p.add_argument('--raw-root', type=Path, default=Path('data/grapes/raw'))
    p.add_argument('--checkpoint', type=Path, default=Path('models/grapes/efficientnet_b0_grapes_best.pth'))
    p.add_argument('--out-dir', type=Path, default=Path('reports/grapes/unknown_category_eval_v1'))
    args = p.parse_args()
    if not args.raw_root.is_dir() or not args.unknown_root.is_dir():
        raise SystemExit('Raw and unknown image directories must both exist.')
    paths = images(args.unknown_root)
    if not paths:
        raise SystemExit('No unknown images found.')
    categories = {path: path.relative_to(args.unknown_root).parts[0] for path in paths}
    if set(categories.values()) != set(CATEGORIES):
        raise SystemExit(f'Expected folders {CATEGORIES}; found {sorted(set(categories.values()))}')
    counts = Counter(categories.values())
    print('Image counts:', dict(counts))
    if any(counts[category] != 50 for category in CATEGORIES):
        raise SystemExit('Expected 50 images per category. Correct counts before evaluating.')
    hashes = defaultdict(list)
    for path in paths:
        hashes[digest(path)].append(path)
    duplicates = [items for items in hashes.values() if len(items) > 1]
    if duplicates:
        for items in duplicates:
            print('Exact duplicate group:', *items, sep='\n  ')
        raise SystemExit('Resolve duplicate groups and replace copies with distinct images. No files changed.')
    print('Checking exact overlap with all original Grapes images (including quarantined files)...')
    raw_paths = images(args.raw_root)
    if not raw_paths:
        raise SystemExit('No raw Grapes images found; cannot check overlap.')
    overlap = []
    for path in raw_paths:
        value = digest(path)
        if value in hashes:
            overlap.append((str(path), str(hashes[value][0])))
    if overlap:
        for a, b in overlap:
            print('Raw/unknown exact overlap:', a, '<->', b)
        raise SystemExit('Remove overlap from evaluation collection and replace with distinct images. No files changed.')
    model = GrapesPredictionService(checkpoint_path=args.checkpoint,
        calibration_path=args.checkpoint.parent / 'grapes_calibration.json',
        ood_path=args.checkpoint.parent / 'grapes_ood_advisory.json')
    if model.ood_threshold is None:
        raise SystemExit('Frozen grapes_ood_advisory.json is missing. Do not fit on unknown images.')
    print('Device:', model.device, '| Frozen threshold:', model.ood_threshold)
    rows = []
    for i, path in enumerate(paths, 1):
        with Image.open(path) as image:
            result = model.predict(image.convert('RGB'), top_k=4)
        advisory = result['ood']
        rows.append({'category': categories[path], 'relative_path': path.relative_to(args.unknown_root).as_posix(),
            'similarity': advisory['similarity'], 'threshold': advisory['threshold'],
            'flagged': advisory['is_ood'], 'nearest_class': advisory['nearest_class'],
            'predicted_class': result['prediction']['class'], 'model_score': result['prediction']['confidence'],
            'calibrated': result.get('calibrated', False)})
        if i % 25 == 0:
            print(f'Evaluated {i}/{len(paths)}')
    summary = []
    for category in CATEGORIES:
        subset = [r for r in rows if r['category'] == category]
        flagged = sum(r['flagged'] for r in subset)
        missed = len(subset) - flagged
        summary.append({'category': category, 'images': len(subset), 'flagged': flagged,
                        'missed': missed, 'false_accept_fraction': missed / len(subset)})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for filename, records, fields in [('category_summary.csv', summary, list(summary[0])),
          ('all_predictions.csv', rows, list(rows[0])),
          ('missed_unknown_images.csv', sorted([r for r in rows if not r['flagged']], key=lambda r:r['similarity'], reverse=True), list(rows[0]))]:
        with (args.out_dir / filename).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    missed = sum(r['missed'] for r in summary)
    report = {'unknown_images': len(rows), 'flagged': len(rows) - missed, 'missed': missed,
              'unknown_false_accept_fraction': missed / len(rows), 'frozen_threshold': model.ood_threshold,
              'checkpoint_sha256': digest(args.checkpoint), 'ood_artifact_sha256': digest(args.checkpoint.parent / 'grapes_ood_advisory.json'),
              'exact_duplicates': 0, 'exact_raw_overlap': 0, 'categories': summary,
              'limitation': 'Exploratory sample already examined; exact hashing is not a near-duplicate or provenance audit. No known-image evaluation or AUROC is computed here.'}
    (args.out_dir / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    for row in summary:
        print(f"{row['category']:30} {row['flagged']:2}/{row['images']} flagged | {row['missed']:2} missed")
    print(f'Total: {len(rows)-missed}/{len(rows)} flagged; {missed} missed.')
    print('Reports:', args.out_dir)


if __name__ == '__main__':
    main()
