# V3 all-crop implementation — local Windows runbook

## Scope and status

The existing calibrated V2 Potato/Tomato model and experimental four-class
Grapes model are preserved. The unified app supports new experimental Mango
(leaf, 8 classes), Papaya (leaf, 8 classes), and Pomegranate (**fruit only**, 5
classes) when their local model artifacts are activated. Total target: six crop
choices, 31 known dataset classes. This is not 31 expert-confirmed diseases.
Mango/Papaya/Pomegranate model weights and metrics do not exist until the local
runs complete. No automatic crop identification or unknown-input rejection is
claimed. The Pomegranate leaf-specific goal is still open; never use a fruit
model for leaves. The verified original Pomegranate fruit dataset provides a
separate explicitly labeled fruit-screening capability.

## Dataset sources

- Mango: MLD24 v1, https://data.mendeley.com/datasets/6dvpywm2m2/1,
  6400 images, 8 labels, CC BY 4.0.
- Papaya: Papaya Leaf Disease Image Dataset v1,
  https://data.mendeley.com/datasets/3kwgxg4stb/1, 3626 RAW photos, 8 labels,
  CC BY 4.0. **Use only raw images, not the 18130 pre-augmented copies**.
- Pomegranate fruit: https://data.mendeley.com/datasets/b6s2rkpmvh/1,
  5099 fruit images, five labels, CC BY 4.0. Archive extracted size about 4.18 GB.
- Grapes baseline: GVLiD v5, https://data.mendeley.com/datasets/wkymf8bhcg/5.
  Existing model and artifacts remain frozen. See GRAPES_V3_BASELINE.md.

Retain archive, citation, licence and original labels. Keep raw data local,
not in Git. Obtain and record actual leaf/fruit, plant, tree, session and
orchard IDs where available; group by source before splitting. Perceptual
grouping does not prove source independence. Do not invent provenance.

## 1. Preserve and switch to isolated branch

Run from the existing project. Review git status first and preserve uncommitted
changes; do not force-switch or reset. Back up your local models/grapes,
models/checkpoints, reports/results, reports/grapes and dataset manifests on
separate storage if available. The old branches and local weights are retained.

```powershell
cd "D:\PROGRAMMING\Projects\plant disease detection"
git status -sb
git fetch origin
git switch -c feature/v3-all-crops-local --track origin/feature/v3-all-crops
.\.venv\Scripts\Activate.ps1
python -m pytest tests -q
python -c "import torch; print(torch.cuda.is_available())"
```

If the local branch already exists, switch to it and fast-forward pull instead.
The shared v3.expansion CLI supersedes the earlier isolated v3.mango training
instructions for fresh runs. Earlier Mango checkpoints lack the new provenance
fields and are not activated by this pipeline.

## 2. Extract original data

```powershell
$crops = @("mango","papaya","pomegranate")
foreach ($crop in $crops) {
    New-Item -ItemType Directory -Force -Path "data\$crop\raw"
}
```

Copy/extract only original photos into each raw directory; nested class folders
are permitted. The registered folder aliases are case/space/underscore
insensitive. Examples:
- Mango: Anthracnose, Bacterial Canker, Cutting Weevil, Die Back, Gall Midge,
  Healthy, Powdery Mildew, Sooty Mould.
- Papaya: Anthracnose, Bacterial Spot, Curl, Healthy, Mealybug, Mite Disease,
  Mosaic, Ringspot.
- Pomegranate fruit: Alternaria, Anthracnose, Bacterial_Blight, Cercospora,
  Healthy. Manually confirm all are fruit images.

## 3. Audit all crops

```powershell
$crops = @("mango","papaya","pomegranate")
foreach ($crop in $crops) {
    python -m v3.expansion.prepare --crop $crop --raw-root "data\$crop\raw" --out-dir "data\$crop\manifests\v1"
    if ($LASTEXITCODE -ne 0) { throw "Audit stopped: $crop. Review conflicts before proceeding." }
}
```

Optional per-crop `--groups-csv <path>` requires relative_path,source_group
columns from verified metadata. Inspect audit.json, rejected.csv, conflict
reports, group and class counts. Do not bypass unresolved cross-label
conflicts. A new audit directory is required for retries; if a provisional
quarantine is explicitly justified, the existing flags are available, but
review and document exclusions. Update subsequent manifest paths if needed.
Use only class-complete grouped splits. Target ~70/15/15, actual counts vary.

## 4. Smoke tests, then full training (sequential, RTX 3050)

Stop any native GPU training first. Use batch size 8 (4 if OOM), workers 0.
Do not start three simultaneous training jobs. Each smoke checkpoint is
separate and cannot be used for activation. Every path below is relative to
the repository root; choose fresh output paths on retries.

```powershell
foreach ($crop in $crops) {
    python -m v3.expansion.train --crop $crop --raw-root "data\$crop\raw" --manifest "data\$crop\manifests\v1\manifest.csv" --checkpoint "models\$crop\efficientnet_b0_${crop}_smoke.pth" --out-dir "reports\$crop\smoke_v1" --epochs 1 --batch-size 8 --workers 0 --smoke
    if ($LASTEXITCODE -ne 0) { throw "Smoke failed: $crop" }
}
```

Review smoke results before full training. Then:

```powershell
foreach ($crop in $crops) {
    python -m v3.expansion.train --crop $crop --raw-root "data\$crop\raw" --manifest "data\$crop\manifests\v1\manifest.csv" --checkpoint "models\$crop\efficientnet_b0_${crop}_best.pth" --out-dir "reports\$crop\train_v1" --epochs 15 --batch-size 8 --workers 0 --patience 4
    if ($LASTEXITCODE -ne 0) { throw "Training failed: $crop" }
}
```

Inspect history.json and test_results.json (macro F1, per-class support/recall,
confusion matrix, accuracy). Best epoch is selected on validation macro F1;
test does not select weights. Do not treat internal scores as field accuracy.

## 5. Fit calibration and similarity, evaluate frozen held-out test

```powershell
foreach ($crop in $crops) {
    python -m v3.expansion.reliability --crop $crop fit --raw-root "data\$crop\raw" --manifest "data\$crop\manifests\v1\manifest.csv" --out-dir "reports\$crop\reliability_v1" --batch-size 8
    if ($LASTEXITCODE -ne 0) { throw "Reliability fit failed: $crop" }
}
```

Creates calibration.json, ood_advisory.json and frozen_test_reliability.json.
Calibration and centroid thresholds are fitted on validation/training only.
Review frozen-test NLL/ECE (before/after), accuracy, macro F1 and low similarity
fraction. Calibration may worsen on unseen data; investigate before activation.
No automatic rejection. No metric or temperature is assumed across crops.

## 6. External evaluation, including frozen Grapes

Collect independent known and unknown images under
data/<crop>/external_known_images/<class>/ and
data/<crop>/external_unknown_images/<category>/.

Suggested target per class: 50 genuine known images; 50 per category of
non-objects, other crops/organs, and unsupported same-crop conditions as
appropriate. Use actual independent orchards and expert-verified labels;
keep sources and near-duplicates separate from all original raw images.
Use Pomegranate **fruit** known images; Pomegranate leaves are unknown for
that fruit model. Do not reuse the earlier exploratory 250-image Grapes
collection for threshold tuning or as a fresh independent final holdout.

```powershell
foreach ($crop in @("grapes","mango","papaya","pomegranate")) {
    python -m v3.expansion.reliability --crop $crop external --raw-root "data\$crop\raw" --known-root "data\$crop\external_known_images" --unknown-root "data\$crop\external_unknown_images" --out-dir "reports\$crop\external_eval_v1"
    if ($LASTEXITCODE -ne 0) { throw "External evaluation failed: $crop" }
}
```

The command checks exact byte duplicates and raw overlap, reports per-class
metrics, calibrated NLL/ECE, false-alert and false-accept rates, AUROC, and
category-wise mistakes with frozen thresholds. Optional single-set evaluation
may omit one root. It does not audit rotated/near-duplicate overlap or confirm
farm independence; complete those checks with source metadata/human review.
Grapes uses the original checkpoint and artifacts, never refits. The V2
Potato/Tomato endpoints are retained: test independent verified known/unknown
leaf photographs against that existing model, review per-class errors, and
retain V2's existing calibration/OOD artifacts.

## 7. Explicit experimental activation only

Review all available metrics and failure cases. For an internal prototype
only, the following command binds the exact local checkpoint and fitted
artifact hashes to the frozen test report. It does not certify production
quality and must not be run for a failed/unreviewed crop. Run for each crop
you actually approved, not automatically if metrics have not been reviewed.

```powershell
$crop = "mango"   # repeat with papaya and pomegranate only after review
python -m v3.expansion.reliability --crop $crop activate --test-report "reports\$crop\reliability_v1\frozen_test_reliability.json" --reviewed-experimental
```

## 8. Rebuild and verify Docker

```powershell
$env:COMPOSE_PROJECT_NAME = "plant-disease-v3"
$env:PLANT_HOST_API_PORT = "8011"
$env:PLANT_HOST_UI_PORT = "8510"
docker compose config --quiet
docker compose up --build --force-recreate -d
docker compose ps
Invoke-RestMethod http://127.0.0.1:8011/supported-crops | ConvertTo-Json -Depth 5
```

http://localhost:8510 dashboard; http://localhost:8011/docs API. Only crops
with local activation files appear; service verifies hashes and rejects
incompatible weights. Confirm each crop/organ with a known photo, calibrated
score, advisory and correct Grad-CAM; also test unsupported images and invalid
uploads. Potato/Tomato and Grapes should continue working. New model inference
is intentionally CPU (one cached new model) to protect 4 GB VRAM; native
training/fitting use CUDA. Docker models are mounted read-only. Restart API
after artifact updates; never overwrite an active checkpoint. Back up weights,
calibration, OOD, markers, audits and evaluation reports outside Git.

## 9. Project acceptance and release

A working six-choice research dashboard is not production completion.
Outstanding: independent farm/plant/session validation for all crops;
verified near-duplicate separation; expert-reviewed disease labels, severity
and management content; reliable crop/organ identification or explicit user
confirmation; robust near-OOD handling; Pomegranate leaf dataset if leaf-only
scope is required. New thresholds/models need fresh untouched final tests.
Keep draft PRs and experimental labeling; do not merge or claim deployment
readiness on internal scores alone.
