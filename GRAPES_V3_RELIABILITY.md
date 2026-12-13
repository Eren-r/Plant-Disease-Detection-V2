# Grapes V3 — Grad-CAM, calibration, and unknown-image research

**Status: Experimental.** The Docker dashboard runs Potato, Tomato and Grapes.
The standalone Grapes EfficientNet-B0 is trained on a *provisional* GVLiD
grouped dataset; it has not been independently tested on vineyard field images.
The current feature branch adds Grapes-specific Grad-CAM plus an **optional**
checkpoint-bound probability calibration and similarity advisory.

## What has been implemented

| Feature | Before running local fitting | After local fitting |
|---|---|---|
| Grapes Grad-CAM | Available in the main dashboard via `/explain-crop` | Same |
| Grapes temperature scaling | Uncalibrated softmax | Fitted on the validation split only |
| Grapes similarity advisory | Disabled | Fitted from train embeddings and validation similarity |
| Rejection of unknown crops | **Not available** | **Still not validated**; advisory, no auto rejection |
| V2 Potato/Tomato Grad-CAM & calibration | Untouched | Untouched |

**Grad-CAM is not proof of biological causation**; it is a visual explanation of
the model's feature sensitivity. The overlay shows the 224x224 center crop
seen by EfficientNet, not regions beyond the model's crop.

## Requirements and preservation

Run from PowerShell in the existing local project folder:

```powershell
cd "D:\PROGRAMMING\Projects\plant disease detection"
git status -sb
git fetch origin
git pull --ff-only origin feature/v3-grapes
.\.venv\Scripts\Activate.ps1
python -m pytest tests -q
```

Only use fast-forward pull on the local **synced** branch. Your earlier
`feature/v3-grapes` had two unique commits; preserve it. Do not use
`git reset --hard` to get new files. The earlier working model remains:

```text
models/grapes/efficientnet_b0_grapes_best.pth
```

**Do not overwrite or retrain this checkpoint**. Back it up on a separate
storage location with appropriate access controls. Both new JSON artifacts
are additive and written alongside it, under the Git-ignored
`models/grapes` directory.

## 1. Rebuild and test the dashboard with Grapes Grad-CAM

Before fitting anything, you can use Grapes Grad-CAM immediately. Ensure the
Docker app uses the latest feature-branch code (the rebuild is needed because
Python source files are baked into the Docker image).

If you previously used custom Docker host ports, keep the same values:

```powershell
$env:COMPOSE_PROJECT_NAME = "plant-disease-v3"
$env:PLANT_HOST_API_PORT = "8011"
$env:PLANT_HOST_UI_PORT = "8510"

docker compose up --build -d
docker compose ps
```

Open http://localhost:8510 (or your existing host dashboard port). Select
**Grapes**, upload a confirmed grape leaf and click **Analyze Leaf**. Click
**Generate Grapes Grad-CAM**. The overlay is produced by the actual separate
Grapes model, not the V2 Potato/Tomato model.

To inspect the extra FastAPI route:
http://localhost:8011/docs, `POST /explain-crop`.

## 2. Fit calibration + an internal similarity advisory locally

Use the **same provisional manifest and trained checkpoint** that produced
your Grapes model. The fitting script only uses `train` and `val` rows;
it does **not** use the `test` split to optimize calibration or thresholds.

```powershell
python -m v3.grapes.fit_reliability `
  --raw-root "data\grapes\raw" `
  --manifest "data\grapes\manifests\gvlid_provisional_v1\manifest.csv" `
  --checkpoint "models\grapes\efficientnet_b0_grapes_best.pth" `
  --artifact-dir "models\grapes" `
  --mode both `
  --batch-size 8
```

The command writes:

- `models/grapes/grapes_calibration.json`: learned temperature, before/after
  negative log-likelihood (NLL), expected calibration error (ECE), class order,
  manifest SHA256, checkpoint SHA256, sample counts and provisional status
- `models/grapes/grapes_ood_advisory.json`: train-only four class-centroid
  embeddings, a **5th-percentile internal validation similarity reference**
  and explicit no-automatic-rejection metadata

Validate the local output:

```powershell
$c = Get-Content "models\grapes\grapes_calibration.json" -Raw | ConvertFrom-Json
$c | Select-Object temperature, samples, nll_before, nll_after, ece_before, ece_after | Format-List

$o = Get-Content "models\grapes\grapes_ood_advisory.json" -Raw | ConvertFrom-Json
$o.fit | Select-Object train_images,validation_images,similarity_threshold,validation_fraction_below_threshold,automatic_rejection_enabled | Format-List
```

The original 99.08% **test accuracy** and 98.40% macro F1 remain internal
grouped-test metrics. Calibration and cosine similarity fitting do not raise
classification accuracy by themselves. The learning artifacts are bound by
SHA256 to the exact current `.pth` checkpoint, preventing stale thresholds
from being silently used after retraining.

### Optional external negative/unknown images

If you have a separate, labeled set of unrelated leaves/non-leaves, run:

```powershell
python -m v3.grapes.fit_reliability `
  --raw-root "data\grapes\raw" `
  --manifest "data\grapes\manifests\gvlid_provisional_v1\manifest.csv" `
  --checkpoint "models\grapes\efficientnet_b0_grapes_best.pth" `
  --artifact-dir "models\grapes" `
  --mode ood `
  --unknown-root "data\grapes\external_unknown_images" `
  --max-negatives 500 `
  --batch-size 8
```

This reports **exploratory** known/unknown AUC and false acceptance under the
*already chosen validation threshold*. It does NOT change that threshold.
Do not mix unknown samples from the training/validation dataset, and retain
an independent final unknown-image evaluation set for prospective testing.

**Critical interpretation:** A similarity value above the internal
threshold does not prove the image is a grape or an in-distribution grape.
A value below the threshold is an **uncertainty flag**, not a diagnosis or
definitive unknown-crop detection. The dashboard intentionally does not
automatically reject or make treatment decisions.

## 3. Reload Docker to see the local JSON artifacts

The Docker API bind-mounts `models/grapes` **read-only**. The service
loads optional calibration/advisory JSON at startup (first Grapes use).
Restart the API service after generating the JSON; no new image build is
needed if the Grapes code is already up to date.

```powershell
$env:COMPOSE_PROJECT_NAME = "plant-disease-v3"
$env:PLANT_HOST_API_PORT = "8011"
$env:PLANT_HOST_UI_PORT = "8510"

docker compose restart api
docker compose ps
```

Then select Grapes in the dashboard and run a new prediction. If artifacts
are present and valid, the response reports `calibration:
internal_validation_temperature_scaling` with `calibrated: true` and a
`ood` object marked `validated_unknown_detection: false`. If JSON is
absent, inference continues as before without calibration/novelty scores.

If the artifact is corrupted or tied to a different checkpoint, the Grapes
service will **fail closed** (HTTP 503) rather than silently applying
misleading thresholds. Review the JSON and checkpoint SHA256 rather than
bypassing the check.

## 4. Next field-validation milestone

Before claiming operational reliability, collect independent vineyard
photographs outside the GVLiD source. Preserve consent and provenance in
local/private records (farm/session/camera/date and expert-vetted label).
Keep all images of the same vine/farm/session in the same evaluation group,
and prevent near-duplicate source reuse. Suggested coverage:

- Grapes leaves across disease severity, cultivar, weather, devices, lighting,
  backgrounds and growth stages
- The four original classes including healthy, Esca, Black Rot and Leaf Blight,
  plus common **untrained** diseases, pests and nutrient deficiencies
- Potato, Tomato, other crop leaves, and non-leaf controls, clearly labeled as
  unsupported inputs; these are essential for real unknown-input evaluation

Report per-class precision, recall, macro F1, **class support** and confusion
matrix, plus calibration NLL/ECE/reliability diagrams on external data. For
unknown input analysis, report false-accept rate, false-alert rate, AUROC
and per-category error cases. Request expert agronomist review of Esca versus
Leaf Blight labels and any plant treatment text.

**Merge gate:** Keep PR #1 in draft; do not merge or describe Grapes as
production-ready until provenance, field metrics, unknown-input policy,
calibration transferability and agronomist sign-off have been reviewed.
