# Grapes V3 — experimental baseline closeout (2026-12-13)

Status: implementation complete for the current four-class research prototype; **not production-approved**. Preserve existing weights, dataset and Docker configuration. PR #1 stays draft.

## Evidence supplied by the developer from local Windows runs

- EfficientNet-B0, RTX 3050, 4 classes; 2,029 train / 440 validation / 436 internal test after provisional GVLiD v5 quarantine (572 excluded).
- Internal test accuracy 99.0825688%, macro F1 98.3996877%; best epoch 3. No verified farm grouping.
- Three-crop Docker dashboard and grape-specific Grad-CAM reported working.
- Validation-fit temperature 0.34377611799509916; NLL 0.029469683083222935 -> 0.01686541529285037; ECE 0.02304995948865718 -> 0.007979095726924242 (440 fitting samples, not independent).
- Frozen cosine threshold 0.5780214385654366; validation low-similarity 18/440.
- Corrected unknown collection: 250 images, no exact duplicate or raw GVLiD byte overlap reported by local evaluator; near-duplicate/provenance independence not established. 225 flagged / 25 missed.
- Category results: non-leaf 50/50, potato 50/50, tomato 48/50, other crop 45/50, unsupported grape conditions 32/50 flagged. Sixteen Downy Mildew and two Bacterial Leaf Spot images missed, all assigned Black Rot.
- Earlier pre-dedup pooled AUROC 0.9789181818181818; do not report this as corrected-set AUROC.

## Freeze and release policy

Keep `models/grapes/efficientnet_b0_grapes_best.pth`, `grapes_calibration.json`, `grapes_ood_advisory.json` together locally; JSON tied to model hash. Backup to independent storage; GitHub does not contain these local assets. Preserve `data/grapes/manifests/gvlid_provisional_v1`, raw data, and `reports/grapes/`.

No automatic rejection or treatment decisions. Low similarity is an advisory, and high similarity does not verify crop identity. Do not tune on the already inspected 250 examples. Independent field evaluation, frozen-test calibration assessment, source-group and label review, near-duplicate audit and agronomist sign-off remain required before a production release. A future model with more diseases must have fresh development and evaluation datasets.

Proceed with isolated new crop work; do not modify the working three-crop application until a new model has passed its own dataset audit and local evaluation.
