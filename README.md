# Traffic sign detection — Kaggle training and offline reports

Hydra configures YOLOv8s/m/l and the optional Faster R-CNN baseline on ZA Traffic 2020. Each backend owns its training loop. GPU work runs on Kaggle; download a named report ZIP to view locally without Python or the dataset.

Use Python 3.10–3.13. The complete YOLO workflow is in [notebooks/kaggle_pipeline.ipynb](notebooks/kaggle_pipeline.ipynb); the separate Faster R-CNN training notebook is [notebooks/kaggle_fasterrcnn_training.ipynb](notebooks/kaggle_fasterrcnn_training.ipynb). Push your implementation before cloning on Kaggle, enable Internet and a GPU, and grant access to the WANDB_API_KEY Kaggle Secret. Never save keys in YAML or Git.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Dataset and preparation

The dataset root contains traffic_train/annotation.csv, traffic_train/images/ and the unlabeled traffic_public_test/images/. Sources are read-only.

Preparation deduplicates identical same-class boxes and splits by street so every street belongs to one split. It saves CSV hash, seed, split policy, image/street IDs and class counts in split.json, plus source-relative train.txt/val.txt. Images are symlinked when supported, otherwise copied. Letterboxing happens online; no resized dataset is written.

Use a new data.prepared_dir when CSV, seed, validation fraction or split policy changes. Prepared image symlinks and absolute data.yaml paths are not portable report artifacts.

### Optional same-class annotation cleaning

Set `data.same_class_merge_iou=0.5` to group overlapping annotations within the same image and class. Every pair in a merged group must meet the threshold (complete linkage). Keep the original box with the highest mean IoU to the other unique boxes; ties keep the first source row. Exact duplicates do not add weight. Different-class annotations are retained for separate review. This is an annotation policy, independent of prediction NMS.

Representatives of separate complete-link groups may still overlap above the threshold. EDA on the effective CSV reports these remaining pairs for inspection; cleaning does not repeatedly suppress them or merge chains that violate the group rule.

```bash
python train.py prepare_only=true \
  data.root=/kaggle/input/datasets/ducmonday/zalo-traffic-sign/za_traffic_2020 \
  data.prepared_dir=/kaggle/working/prepared_traffic_signs_clean_iou0p5 \
  data.same_class_merge_iou=0.5
```

Pass the same data overrides when training. The Kaggle notebook sets `SAME_CLASS_MERGE_IOU = 0.5` and forwards it to preparation, smoke runs and training. Set it to `None` to retain the original exact-only policy. The source dataset remains read-only. Train/validation membership is computed **before** near-duplicate cleaning, using the same original annotations, seed and street policy. Optionally pass `data.split_manifest=/path/to/previous/split.json` to reuse a split with the same source CSV; image coverage and street separation are checked. Use a new prepared directory when changing the cleaning threshold.

Cleaned preparation writes `effective_annotations.csv`, `cleaning_audit.csv`, per-class/per-image counts, `cleaning_review_samples.csv` (up to five merged groups per class and COCO size bin), and cleaning summaries. The audit maps every removed annotation to its final retained box, with original box IDs and CSV rows. Prepared data, training artifacts, validation and diagnostics share the effective annotation hash. Missing or changed snapshots are rejected; existing artifacts keep their original policy.

Inspect the clean labels using the original input images:

```bash
python eda.py --data-root /kaggle/input/datasets/ducmonday/zalo-traffic-sign/za_traffic_2020 \
  --annotation-csv /kaggle/working/prepared_traffic_signs_clean_iou0p5/effective_annotations.csv \
  --output-dir /kaggle/working/eda_clean
python visualize_image.py 10011 --data-root /kaggle/input/datasets/ducmonday/zalo-traffic-sign/za_traffic_2020 \
  --annotation-csv /kaggle/working/prepared_traffic_signs_clean_iou0p5/effective_annotations.csv \
  --output /kaggle/working/review_clean_10011.png
```

IoU-based grouping proposes removals; inspect random review samples before interpreting the cleaned dataset as corrected ground truth. Compare models on the same validation images **and** the same annotation policy. Existing source models cannot be evaluated against a changed policy through their original artifact context; train/publish a new run for the clean policy.

Cross-class EDA filters each pair by its own IoU, with no whole-image exclusion. `cross_class_overlap_pairs.csv` contains IoU >= 0.75; `cross_class_overlap_050_to_075_pairs.csv` contains 0.50 <= IoU < 0.75, including lower-IoU pairs in images that also have a strong pair. `cross_class_overlap_ge_050_pairs.csv` is the complete union at IoU >= 0.50. The corresponding image CSVs summarize each group; image counts can overlap between bands. Earlier versions of the `ge_050` files excluded entire images in the strong group; regenerate EDA to obtain the complete lists.

### Inspect low-IoU duplicate candidates

Find additional candidates on the cleaned annotation snapshot, using the source images:

```bash
python eda.py --data-root archive/za_traffic_2020 \
  --annotation-csv data/za_traffic_clean_iou050/effective_annotations.csv \
  --output-dir outputs/eda_low_iou_v1 --inspect-low-iou
```

Choose a new, empty output directory outside the source dataset. Open `inspection/index.html` in that directory to filter by priority, same/cross class, or image ID. Each pair has equally scaled crops showing the original, box A alone (red) and box B alone (green), plus an expandable image overview. Candidate boxes in the overview are red; other annotations are gray. Box IDs, source category IDs, class names and input CSV rows identify every annotation.

Only pairs with IoU < 0.5 are considered. Priority candidates have **IoS >= 0.8**, or normalized center distance <= 0.5 with width and height ratios <= 2. Extended candidates are the remaining pairs with center distance <= 0.75 and both dimension ratios <= 2. IoS is intersection divided by the smaller box area and has no dimension-ratio restriction. Center distance is `sqrt((dx/min(widths))^2 + (dy/min(heights))^2)` using box centers. Each dimension ratio is the larger dimension divided by the smaller one. Each pair appears once with all matching reasons; exact same-image, same-class, same-coordinate copies are collapsed first.

`low_iou_candidate_pairs.csv` retains metrics, reasons and annotation identities; `low_iou_candidate_images.csv` summarizes counts and metric ranges. `inspection/metadata.json` records the input CSV path, SHA-256, policy and thresholds. CSV source rows refer to the selected input file, including its header. These heuristics propose candidates for visual inspection; they do not confirm duplicates or change annotations or manual decisions. Running EDA without the flag retains the existing outputs and behavior.

### Manual annotation review (local to Kaggle)

Export candidates from an existing prepared dataset **before** manual corrections. The source images and CSV remain read-only:

```bash
python review_annotations.py --data-root archive/za_traffic_2020 \
  --prepared-dir data/za_traffic_clean_iou050 \
  --patch-dir annotation_patches/cross_class_v1 \
  --output-dir outputs/annotation_review/cross_class_v1 --iou 0.5
```

Open `outputs/annotation_review/cross_class_v1/index.html`. Each image has an overview and each overlapping pair has three equally scaled crops: the original without boxes, the first box alone, and the second box alone. Headers identify the real `box_id`, source category ID and class name, including when boxes coincide exactly. One box can appear in several pair panels but has only one decision row.

The report shows counts by pair-IoU band, lists lower-IoU pairs even in images with strong overlaps, and exports the complete `pairs.csv`, including IoS, normalized center distance and same/cross-class relation. To refresh the report/images for the same review after a code update, rerun the export command with `--refresh-report`. It verifies the review manifest and preserves the decision CSV and manifest byte-for-byte, including decisions already entered. Changing the input snapshot or automatic review threshold requires a new review package.

Add explicitly selected pairs to the same review, including low-IoU or same-class annotations:

```bash
python review_annotations.py --data-root archive/za_traffic_2020 \
  --prepared-dir data/za_traffic_clean_iou050 \
  --patch-dir annotation_patches/cross_class_v1 \
  --output-dir outputs/annotation_review/cross_class_v1 \
  --add-pair 10342 7930 7929 --add-pair 10168 7748 9651
```

Each `--add-pair` selects exactly two base annotation IDs in one image; unrelated boxes in that image are not added. Existing decision rows remain unchanged, newly selected boxes are appended as `pending`, and the manifest records the explicit pair selections. The report adds overviews, separate crops, IoU, IoS and `center_distance` for these pairs. Subsequent refreshes include the saved selections automatically. Preparation validates the union of automatic candidates and explicit selections; every newly added box needs a decision before the package is usable. Old manifests without explicit selections keep their original behavior.

Edit `annotation_patches/cross_class_v1/decisions.csv` in a UTF-8 CSV editor. Leave the identity/class columns intact and fill every `action`:

| action | Meaning | new_category_id |
|---|---|---|
| `keep` | Retain the current annotation | Empty |
| `delete` | Remove this annotation | Empty |
| `relabel` | Keep its original coordinates and assign the correct class | Source category ID **1–7**, as listed in the review |

Use `note` to record the reason. The default `pending`, missing/duplicate rows, unknown IDs, stale class values and invalid categories stop preparation. If two annotations describe one sign, explicitly delete the redundant box; changing a class never triggers another automatic merge. Exact duplicates created by a decision and deletion of all annotations of an image are rejected.

The sibling `decisions.manifest.json` pins the source CSV hash, pre-correction snapshot hash, cleaning threshold, candidate boxes and reviewed split, without machine-specific paths. Keep it unchanged. Commit **only the reviewed CSV and its manifest** under `annotation_patches/` alongside the implementation; keep generated review images under `outputs/`. Export refuses to overwrite existing review destinations. Use a new version directory when starting another review.

Apply the reviewed package locally or on Kaggle:

```bash
python train.py prepare_only=true data.root=archive/za_traffic_2020 \
  data.prepared_dir=data/za_traffic_clean_iou050_review_v1 \
  data.same_class_merge_iou=0.5 \
  data.annotation_corrections=annotation_patches/cross_class_v1/decisions.csv
```

Preparation validates the hashes and reuses the review's original street split; an explicit `data.split_manifest` must have the same membership. It applies decisions **after** automatic same-class cleaning, then writes the final `effective_annotations.csv`, YOLO labels, `annotation_corrections_audit.csv`, correction counts, and a copy of the decision package. The existing `cleaning_by_*.csv` tables and removal audit describe the automatic stage before manual decisions. Never edit an existing prepared snapshot or its YOLO labels directly; changing decisions requires a new `data.prepared_dir`.

In `notebooks/kaggle_pipeline.ipynb`, set `ANNOTATION_CORRECTIONS = 'annotation_patches/cross_class_v1/decisions.csv'` after committing the completed review, and checkout that commit with `REPO_REF`. The notebook forwards this option to prepare, smoke, train and resume and gives the prepared directory a patch-version suffix. The default `None` preserves the previous behavior; incomplete reviews cannot start training.

Training artifacts include the decision package, audit, final annotation snapshot and hashes. Both `evaluate.py` and `diagnose.py` restore the artifact's decisions when rebuilding data in a fresh Kaggle session, rather than using a training-machine path or the latest repository patch. A missing or changed decision package is an error. Old artifacts retain their original policy. Comparing an old model against newly corrected ground truth requires a separate explicit evaluation workflow; normal artifact evaluation deliberately enforces the training run's annotation identity.

```bash
python train.py prepare_only=true \
  data.root=/kaggle/input/<dataset>/za_traffic_2020 \
  data.prepared_dir=/kaggle/working/prepared_traffic_signs
```

## Training

```bash
python train.py \
  model=yolov8 \
  data.root=/kaggle/input/<dataset>/za_traffic_2020 \
  data.prepared_dir=/kaggle/working/prepared_traffic_signs \
  output_dir=/kaggle/working/traffic_sign_runs \
  tracking.name=baseline-yolov8s \
  tracking.mode=online \
  augmentation.enabled=false \
  model.batch_size=16 \
  model.epochs=50 \
  evaluation.inference.score_threshold=0.001
```

Recipes are yolov8 (s), yolov8m and yolov8l. Batch 16 is a starting point, not a VRAM guarantee; reduce it for larger models. Current repository config enables augmentation; the notebook baseline explicitly disables it. YOLO recipes use workers 4, 640-pixel input, 50 epochs and patience 10. Null train arguments inherit pinned Ultralytics defaults. With optimizer=auto, Ultralytics can select its own learning rate.

Each unique run saves resolved config, overrides, split snapshots, package/GPU/Git metadata and run_manifest.json. Training retains validation for best selection and early stopping. **Separate small-object evaluation no longer runs inside the YOLO training process.**

At completion, the workflow publishes best.pt and run context together in the W&B model collection run_<id>_model, waits for upload, and prints its immutable versioned URI. Use that printed URI: native Ultralytics may also have published a weights-only version in the collection. Model blobs are managed by W&B; report ZIPs exclude weights.

## Faster R-CNN baseline and analysis

Train the Torchvision ResNet-50 FPN V2 baseline with the same street split and W&B tracking:

```bash
python train.py \
  model=fasterrcnn \
  data.root=/kaggle/input/<dataset>/za_traffic_2020 \
  data.prepared_dir=/kaggle/working/prepared_traffic_signs \
  output_dir=/kaggle/working/traffic_sign_runs \
  tracking.name=baseline-fasterrcnn \
  tracking.mode=online
```

The run logs validation AP50 and AP50:95, saves the best checkpoint and small-object metrics, and publishes a version-pinned model artifact with its resolved config and split provenance. By default, `configs/model/fasterrcnn.yaml` uses `anchor_sizes=[16,32,64,128,256]` (set `model.anchor_sizes=null` for Torchvision's default `[32,64,128,256,512]`), HSV-only augmentation (`model.augmentation.mode=hsv` with `hsv_h=0.015`, `hsv_s=0.2`, `hsv_v=0.4` when `augmentation.enabled=true`), and optional overlapping tiling (`model.tiling.enabled=true`, `tile_size=640`, `overlap=0.2` for both training and post-training evaluation/tuning). Use the artifact URI printed at the end of training:

```bash
python evaluate.py \
  analysis.checkpoint=wandb://<entity>/<project>/run_<id>_model:vN \
  analysis.run_dir=/kaggle/working/traffic_sign_runs/<run-name> \
  data.root=/kaggle/input/<dataset>/za_traffic_2020 \
  data.prepared_dir=/kaggle/working/prepared_traffic_signs \
  evaluation.batch_size=1 \
  evaluation.device=0

python tune.py \
  analysis.checkpoint=wandb://<entity>/<project>/run_<id>_model:vN \
  analysis.run_dir=/kaggle/working/traffic_sign_runs/<run-name> \
  data.root=/kaggle/input/<dataset>/za_traffic_2020 \
  data.prepared_dir=/kaggle/working/prepared_traffic_signs
```

For older Faster R-CNN artifacts trained before `anchor_sizes` was saved in `best.pt`, pass `model.anchor_sizes=null` for the `[32..512]` baseline or `model.anchor_sizes=[16,32,64,128,256]` for the small-anchor run.

python diagnose.py \
  analysis.checkpoint=wandb://<entity>/<project>/run_<id>_model:vN \
  analysis.run_dir=/kaggle/working/traffic_sign_runs/<run-name> \
  data.root=/kaggle/input/<dataset>/za_traffic_2020 \
  data.prepared_dir=/kaggle/working/prepared_traffic_signs \
  diagnostic.batch_size=1 \
  diagnostic.device=0
```

Faster R-CNN analysis uses COCO AP50/AP50:95, per-class AP, operating metrics, small-object metrics, confidence/NMS threshold tuning, and the shared image-level error gallery. Its post-training stages accept one device (`0` or `cpu`) at a time. Tuning uses validation data and is not an independent test result. `predict.py` can save still-image predictions for the unlabeled public-test images; it does not produce AP metrics.

## Evaluate from W&B in a fresh process

```bash
python evaluate.py \
  analysis.checkpoint=wandb://<entity>/<project>/run_<id>_model:vN \
  analysis.run_dir=/kaggle/working/traffic_sign_runs/<run-name> \
  data.root=/kaggle/input/<dataset>/za_traffic_2020 \
  data.prepared_dir=/kaggle/working/prepared_traffic_signs \
  evaluation.batch_size=1 \
  evaluation.workers=0 \
  evaluation.device=0 \
  evaluation.amp=true
```

This also works in a new Kaggle session. Analysis caches the immutable W&B model, restores its config, and checks CSV/split identity. Current CLI overrides take precedence; changing source data/split is rejected. A local checkpoint is supported with an analysis.run_dir containing the saved config and split/split.json. Older weights-only artifacts need republishing with context for this workflow.

Evaluation batch defaults to 1 independently of training. Native AP uses confidence 0.001. Operating micro-P/R/F1 use evaluation.conf=0.25 and evaluation.match_iou=0.5. Matching IoU differs from NMS IoU. Ultralytics AP and supplemental COCO AP are labeled separately.

Small-object AP uses cumulative overlapping ranges <128, <256, <512 and <1024 px² in original-image coordinates. Recall uses disjoint bins with GT counts. Empty groups are N/A. CPU predictions are reused for all cutoffs. Evaluation logs to its own W&B run linked to the source training run.

Each attempt has a unique directory; the manifest records its status and exact path. Failures raise errors and are not reported as success.

## Optional tuning, diagnostics and prediction

```bash
python tune.py \
  analysis.run_dir=/kaggle/working/traffic_sign_runs/<run-name> \
  data.root=/kaggle/input/<dataset>/za_traffic_2020 \
  data.prepared_dir=/kaggle/working/prepared_traffic_signs \
  tuning.nms_iou.metric=map50_95 \
  tuning.conf.metric=f1 \
  tuning.batch_size=1

python diagnose.py \
  analysis.run_dir=/kaggle/working/traffic_sign_runs/<run-name> \
  data.root=/kaggle/input/<dataset>/za_traffic_2020 \
  data.prepared_dir=/kaggle/working/prepared_traffic_signs \
  diagnostic.batch_size=1 \
  diagnostic.conf=0.25
```

Default tuning selects NMS IoU by validation mAP50:95, then confidence by micro-F1. Confidence sweeps filter cached CPU predictions. The tuning.run_name option remains an exact-name W&B lookup. End-to-end models reject an NMS sweep.

Pass analysis.thresholds_file=/path/to/best_thresholds.json to evaluate.py and diagnose.py for tuned results. Checkpoint checksum, split and inference geometry must match. AP still uses low confidence; operating metrics use the selected threshold. Tuning results are validation-selected, not independent test performance.

Diagnostics exports all error overlays and up to 30 deterministic error-free samples. It separates missed signs, localization errors, wrong classes, combined localization/class errors, and extra predictions (duplicate or other). Green=correct, red=extra, orange=missed, purple=wrong class, blue=localization, pink=localization + class. Set `diagnostic.localization_min_iou=0.1` (must be below `diagnostic.match_iou`, default 0.5): unmatched boxes with sufficient overlap are associated one-to-one as localization errors. This association is heuristic; missed means no associated prediction at `diagnostic.conf`, not proof that no low-confidence box exists.

`class_error_summary.csv` contains mutually exclusive GT outcomes and rates per true class (empty support = N/A in HTML), plus extra/duplicate counts by predicted class and standard TP/FP/FN. `errors.csv` includes flags, IoU, confidence, coordinates and GT size. `class_confusions.csv` includes wrong-class pairs, including combined errors. `error_examples.csv` selects up to `diagnostic.examples_per_error=5` images per class/error type in filename order. Rerun export to see these tables, plots and example galleries in HTML. A localization or class error is one diagnostic event but contributes one FP plus one FN to evaluation counts. Evaluation matching is unchanged. Legacy diagnostic.checkpoint commands remain supported.

The notebook includes optional predict.py commands for public-test images; these have no AP metrics. Faster R-CNN remains a separate optional baseline with its existing native evaluation. The new analysis workflow supports YOLO only.

## Export and view offline

```bash
python export_reports.py \
  analysis.run_dir=/kaggle/working/traffic_sign_runs/<run-name> \
  analysis.export_dir=/kaggle/working/exports
```

Download <run-name>-reports-<export-id>.zip from Kaggle outputs, unzip and open index.html. No server, CDN, Internet, Python or source dataset is needed for viewing.

The report contains class metrics, PR/confidence curves, confusion matrices, small-object plots, optional tuning comparisons and a filterable detection gallery. Plots are also PNGs and data are CSV/JSON. Config, split manifests, W&B links and numeric training logs are included. **Training charts, weights, raw/prepared datasets, W&B caches and README files are excluded.** Missing/failed steps stay explicit. Rerun export after optional analysis; each export creates a new ZIP.

## Resume and verification

Periodic recovery artifacts retain optimizer state, last.pt, sibling best.pt and run.json. Best-model artifacts are for inference. After each successful periodic upload, older recovery versions are pruned; deletion failure is a warning.

```bash
python train.py \
  resume=<entity>/<project>/run_<id>_checkpoint:latest \
  data.root=/kaggle/input/<dataset>/za_traffic_2020 \
  data.prepared_dir=/kaggle/working/prepared_traffic_signs
```

Resume keeps the original epoch budget and optimizer. Start a new run to change the recipe. Offline runs must be synced before W&B-based analysis; retain local weights/context until upload succeeds.

Unit tests cover synthetic data, matching, provenance, artifact mocks, metrics, notebook syntax and exports. They do not prove GPU memory sufficiency, online W&B permissions or interrupted optimizer resume. Smoke-test those integrations on the target Kaggle GPU.
