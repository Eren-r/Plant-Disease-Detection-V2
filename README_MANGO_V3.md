# V3 Mango — offline training phase

The three-crop Docker dashboard is unchanged. Grapes experimental closeout is
documented in GRAPES_V3_BASELINE.md. Mango is not advertised in the API/UI yet.

## Dataset: MLD24, Mendeley Data v1
https://data.mendeley.com/datasets/6dvpywm2m2/1
DOI: 10.17632/6dvpywm2m2.1. Published description: 6,400 JPEG leaf images
(240 x 240), eight classes with 800 per class. These are published counts,
not a verified local audit. Retain the archive, citation, original labels
and original licence evidence. Verify reuse permission before distributing
images or models. If the archive has source-leaf/tree/orchard/session IDs,
supply them as relative_path,source_group in a separate CSV. Do not invent IDs.

Use MLD24 only. Do not mix MangoLeafBD or other datasets yet.
Pomegranate is deferred until an appropriate leaf-specific dataset is selected;
the widely cited 5,099-image pomegranate dataset (10.17632/b6s2rkpmvh.1)
is fruit imagery, not a verified leaf classifier dataset.

## Windows workflow
From your existing clean feature/v3-grapes-synced branch:
```powershell
git fetch origin
git pull --ff-only origin feature/v3-grapes
git switch -c feature/v3-mango-local --track origin/feature/v3-mango
.\.venv\Scripts\Activate.ps1
python -m pytest tests/test_mango_v3.py -q
New-Item -ItemType Directory -Force -Path "data\mango\raw"
```
Extract the original MLD24 archive under data/mango/raw. Nested folders are
fine provided each photograph has exactly one recognized class folder:
Anthracnose, Bacterial Canker, Cutting Weevil, Die Back, Gall Midge, Healthy,
Powdery Mildew, Sooty Mould (Mold spelling also accepted).

```powershell
python -m v3.mango.prepare `
  --raw-root "data\mango\raw" `
  --out-dir "data\mango\manifests\mld24_v1"
```

The audit groups exact matches and detected same-label near matches, checks
cross-label duplicates, and produces a grouped approximate 70/15/15 split.
Review audit.json, exact_label_conflicts.csv, near_label_conflicts.csv,
weak_dhash_candidates.csv and quarantined.csv. The strict audit blocks on
unresolved cross-label conflicts. Preserve the raw files; use a fresh audit
directory after review. If reliable source identifiers exist, rerun with
--groups-csv. Hash grouping alone cannot establish independent orchard data
or reliably detect all rotated/zoomed duplicates. No bypass without review.

After the audit is reviewed, run the smoke test. It skips test inference:
```powershell
python -m v3.mango.train `
  --raw-root "data\mango\raw" `
  --manifest "data\mango\manifests\mld24_v1\manifest.csv" `
  --checkpoint "models\mango\efficientnet_b0_mango_smoke.pth" `
  --out-dir "reports\mango\smoke_v1" `
  --epochs 1 --batch-size 8 --workers 0 --smoke
```
Then full training with a new checkpoint and report path:
```powershell
python -m v3.mango.train `
  --raw-root "data\mango\raw" `
  --manifest "data\mango\manifests\mld24_v1\manifest.csv" `
  --checkpoint "models\mango\efficientnet_b0_mango_best.pth" `
  --out-dir "reports\mango\mld24_v1" `
  --epochs 15 --batch-size 8 --workers 0 --patience 4
```
The model selects the best epoch on validation macro F1 and evaluates the
held-out test split once in a full run. Reports include per-class metrics and
confusion matrix. Training paths are restricted to Mango-only directories
and existing checkpoints/reports are not overwritten. Pretrained ImageNet
weights need network access on first use.

No Mango metrics yet. Do not integrate an untrained model into Docker.
Next gate: review local audit and training metrics, then add Mango routing,
explanation, calibration and a separate unknown-input evaluation. Keep
original datasets and all existing V2/Grapes weights unchanged.
