# V1 Field Validation Protocol — Plant Disease Detection

**Status:** Protocol and collection schema started; field collection and expert adjudication are not yet complete.  
**Protocol version:** 1.0  
**Base code:** \`feature/v3-all-crops\`  
**Validation branch:** \`validation/field-reliability-v1\`

## 1. Purpose and scope

This protocol evaluates whether the frozen six-crop screening system generalises to independently collected field images, whether its scores remain calibrated, and whether its current similarity advisory can separate supported inputs from unsupported inputs.

The six model pathways are:

| Pathway | Model scope | Current status |
|---|---|---|
| Potato | V2, leaf | Existing baseline |
| Tomato | V2, leaf | Existing baseline |
| Grapes | V3, leaf | Experimental |
| Mango | V3, leaf | Experimental |
| Papaya | V3, leaf | Experimental |
| Pomegranate | V3, **fruit only** | Experimental |

Pomegranate leaves are out-of-scope for the Pomegranate fruit model. The V3 models remain experimental until each pathway completes independent evaluation and expert review. Dataset class labels must not be represented as confirmed diagnoses unless qualified reviewers establish that reference.

## 2. Freeze the candidate before collection is evaluated

Record the Git commit, Python/dependency environment, checkpoint SHA-256, calibration artifact SHA-256, OOD artifact SHA-256, class order, input transform and current thresholds for every pathway. Store this inventory in the private validation record and copy the hashes into the final report.

Do not retrain, replace checkpoints, refit temperatures, recompute centroids, or change thresholds after opening the final field-test cohort. If an update is necessary, create a new model version and reserve a new untouched final cohort.

Do not overwrite existing reliability artifacts. The V3 expansion fitter intentionally refuses to overwrite existing calibration/OOD/activation files; retain them and make any new experiment versioned and separate.

## 3. Independent field-image collection

The field cohort must not contain any image, derivative, crop, burst, or near-duplicate from the training, validation, or internal test datasets. Do not use images from the same plant/session or source collection that contributed to model development. Record provenance at farm, plant and session level; a different filename or a different public URL does not establish independence.

### Capture coverage

Collect original camera files where possible. Include a mix of:
- farms/plots, cultivars or varieties, plant ages and disease severity;
- phone/camera models, distances, angles, lighting, shadows, backgrounds and weather;
- clear close-ups and whole-organ/context views;
- early, moderate and severe symptoms, plus healthy controls.

Capture the correct organ for the selected model. For Pomegranate, collect fruit for known-class evaluation; pomegranate leaves belong in the wrong-organ unknown category.

Avoid filters, AI enhancement, artificial backgrounds and unnecessary re-compression. Preserve the original file; create resized copies only for analysis if required. A single plant photographed many times is one correlated source group, not many independent plants.

### Initial collection targets (project planning targets, not a universal standard)

1. **Feasibility pilot:** aim for at least 30 expert-labelled images per supported class, from at least 3 independent farm/source groups where feasible. Use this to expose missing classes, poor image quality and obvious domain shift—not to claim validated reliability.
2. **Final external cohort:** determine the sample size after the pilot based on desired confidence-interval precision and the number of independent farms/plants. A practical planning target is 60–100 or more images per class across multiple farms and devices where feasible. Report actual counts and uncertainty; do not imply that meeting a raw image count alone proves independence.
3. **Unknown inputs:** collect each unknown category separately. Aim for at least 60 genuinely distinct plant/source observations per high-risk category for an initial false-accept assessment; more may be required, especially when images are clustered by farm. Report exact numerators, denominators and confidence intervals.

These are operational targets for this project, not formal certification thresholds. A statistician or study lead should refine final sample sizes if stronger claims are intended.

### Known-image folders

Use the exact model class-folder names accepted by the code. Do not invent or merge labels.

- Grapes: \`Grapes_Black_rot\`, \`Grapes_Esca\`, \`Grapes_healthy\`, \`Grapes_Leaf_blight\`.
- Mango: \`Mango_Anthracnose\`, \`Mango_Bacterial_Canker\`, \`Mango_Cutting_Weevil\`, \`Mango_Die_Back\`, \`Mango_Gall_Midge\`, \`Mango_healthy\`, \`Mango_Powdery_Mildew\`, \`Mango_Sooty_Mould\`.
- Papaya: \`Papaya_Anthracnose\`, \`Papaya_Bacterial_Spot\`, \`Papaya_Curl\`, \`Papaya_healthy\`, \`Papaya_Mealybug\`, \`Papaya_Mite_Disease\`, \`Papaya_Mosaic\`, \`Papaya_Ringspot\`.
- Pomegranate fruit: \`Pomegranate_Alternaria\`, \`Pomegranate_Anthracnose\`, \`Pomegranate_Bacterial_Blight\`, \`Pomegranate_Cercospora\`, \`Pomegranate_healthy\`.
- Potato/Tomato: obtain the exact class strings from the V2 checkpoint; do not guess folder names.

### Unknown-image categories

Keep these categories separate in the collection:
- \`other_crop_leaf\`: leaves from crops not selected in the request;
- \`wrong_organ\`: e.g. pomegranate leaf supplied to the fruit-only model;
- \`unsupported_same_crop_condition\`: diseases, pests, nutrient deficiencies or damage outside the model's class list;
- \`non_plant_or_background\`: soil, tools, hands, clothing, packaging and unrelated objects;
- \`poor_quality\`: blur, darkness, glare, severe occlusion, tiny organ, multiple ambiguous subjects;
- \`other_unknown\`: a documented unsupported input that does not fit the categories above.

Do not classify an unsupported disease as one of the model's known diseases merely to complete the folder structure.

## 4. Expert reference labels

Each known image should be reviewed independently by two qualified plant-pathology/agronomy reviewers. Reviewers must be blind to model predictions and confidence scores. Record reviewer codes, expertise/role, crop, organ, class, confidence, severity and uncertainty.

Disagreements, suspected mixed infections, or uncertain labels must be adjudicated by a third qualified reviewer or marked \`indeterminate\`. Do not force indeterminate images into a known class. Where practical, record whether field examination or laboratory confirmation supported the reference label. Keep reviewer identity and contact details outside the Git repository.

Obtain permission/consent for image capture and research use. Use pseudonymous farm, plant and reviewer codes. Do not store farmer names, phone numbers, exact home/farm coordinates or other identifying details in the public repository.

## 5. Split and leakage policy

Use two disjoint external cohorts if thresholds or operating points need to be selected:
- \`field_threshold_dev\`: may be used for pre-specified threshold selection or a separately documented calibration update;
- \`field_final_test\`: locked until the entire pipeline and thresholds are frozen.

No farm, plant, capture session, burst, or near-duplicate cluster may cross those cohorts. A final-test result must never be used to tune the threshold later reported on that same test set.

For an initial frozen-model assessment where no tuning is planned, the entire independent field cohort can be treated as final test. Keep the original development/test datasets separate from both external cohorts.

The existing V3 external evaluator rejects exact-byte overlap with the original raw dataset, but it does **not** prove farm independence or detect all near-duplicates. Perform perceptual/visual duplicate review and source-group checks before interpreting its output.

## 6. Required evaluation

### Known supported classes

Report, for every class and crop pathway:
- support, precision, recall/sensitivity, specificity, F1 and a confusion matrix;
- macro F1, balanced accuracy and overall accuracy;
- top-1 and (where useful) top-2 accuracy;
- 95% confidence intervals, resampling at the plant/farm group level where possible;
- stratified results by farm/source, device, lighting, cultivar and severity when support permits.

Do not report only pooled accuracy. Do not combine different crop models into one performance number.

### Calibration transfer

Keep the current temperature fixed for the first external evaluation. Compare raw and calibrated probabilities on the same untouched external known cohort using NLL, multiclass Brier score, top-label and classwise ECE, and reliability diagrams with uncertainty bands. Include calibration-by-class and sample counts. A lower ECE alone is not enough if NLL/Brier or classwise calibration worsens.

The current external command reports calibrated NLL and top-label ECE, but does not yet export the raw-logit probabilities needed for a complete before/after external calibration comparison. Add and test that reporting capability before making a calibration-transfer claim. Never refit temperature on the final field-test cohort.

### Unknown-input screening

Evaluate the current similarity advisory at its frozen threshold. Report:
- unknown false-accept rate overall and separately for every unknown category;
- known false-alert/review rate overall and per supported class;
- AUROC and AUPRC for known-versus-unknown separation;
- threshold-specific confusion counts and confidence intervals;
- risk-versus-coverage behaviour if a manual-review/abstention policy is considered.

A high similarity score does not prove crop or organ identity. The current V3 similarity flag is advisory only. Do not enable hard automatic rejection until a pre-specified threshold policy passes an independent final unknown cohort, the known-class false-alert cost is acceptable, and the failure modes have been reviewed. If those conditions are not met, keep the system in advisory/manual-review mode.

## 7. Model-specific execution notes

The current command in \`v3.expansion.reliability\` supports external evaluation for Grapes, Mango, Papaya and Pomegranate. It expects:
- \`--raw-root\`: the original development raw-image root, used for exact-hash overlap checks;
- \`--known-root\`: class-named folders from the independent known cohort;
- \`--unknown-root\`: category-named folders from the independent unknown cohort;
- \`--out-dir\`: a fresh, empty report folder.

Use one command/report directory per crop and cohort. The expansion models require matching calibration and OOD artifacts. Grapes uses its frozen model and its own optional artifacts. Do not refit Grapes.

The current command does not cover V2 Potato/Tomato external evaluation. Add a separate evaluator using the exact V2 checkpoint, class order, preprocessing, temperature and OOD artifact; do not route those images through a V3 crop service.

Before the first run, inspect the CLI help and confirm all artifact hashes. A command succeeding means evaluation ran; it does not mean a validation gate passed.

## 8. Decision and reporting gate

Before opening the final cohort, write down the intended-use population, primary metrics, subgroup analyses, unknown categories, threshold policy and acceptable error costs. Set acceptance criteria with a qualified agricultural reviewer; do not invent pass thresholds after seeing final-test results.

A crop pathway remains **experimental / not field-validated** if any of the following apply:
- inadequate independent source groups or missing class coverage;
- unresolved expert-label disagreement or weak provenance;
- substantial near-duplicate leakage;
- unacceptable class-specific errors or poor calibration transfer;
- unacceptable unknown false-accept or known false-alert rates;
- results are too imprecise to support the intended claim.

Any report must state the model/checkpoint hashes, data provenance, collection dates, inclusion/exclusion rules, reference-label procedure, per-class support, metrics with confidence intervals, failures, unknown categories, calibration plots, threshold policy, limitations and reviewer sign-off.

**No treatment advice or autonomous agronomic action is approved by this validation protocol.**
