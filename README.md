# Traffic sign detection — Kaggle training and offline reports

Hydra configures YOLOv8s/m/l and the optional Faster R-CNN baseline on ZA Traffic 2020. Each backend owns its training loop. GPU work runs on Kaggle; download a named report ZIP to view locally without Python or the dataset.

Use Python 3.10–3.13. The complete workflow is in [notebooks/kaggle_pipeline.ipynb](notebooks/kaggle_pipeline.ipynb). Push your implementation before cloning on Kaggle, enable Internet and a GPU, and grant access to the WANDB_API_KEY Kaggle Secret. Never save keys in YAML or Git.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Dataset and preparation

The dataset root contains traffic_train/annotation.csv, traffic_train/images/ and the unlabeled traffic_public_test/images/. Sources are read-only.

Preparation deduplicates identical same-class boxes and splits by street so every street belongs to one split. It saves CSV hash, seed, split policy, image/street IDs and class counts in split.json, plus source-relative train.txt/val.txt (and test.txt for three-way manifests). Images are symlinked when supported, otherwise copied. Letterboxing happens online; no resized dataset is written.

Use a new data.prepared_dir when CSV, seed, validation fraction or split policy changes. Prepared image symlinks and absolute data.yaml paths are not portable report artifacts.

### Fixed train/validation/test split

`splits/train_val_test_v1.json` preserves **3,613 training images (27 streets)**.
The original 887 validation images become **486 val images (5 streets)** and
**401 test images (6 streets)**. The target is 50/50; complete streets and class
balance determine the actual counts. Membership uses original exact-deduplicated
annotations before cleaning/corrections. Share this committed manifest across models.

To reproduce it at a new output path (existing files are never overwritten):

```bash
python split_validation.py --data-root /path/to/za_traffic_2020 \
  --source-split annotation_patches/cross_class_v1/decisions.manifest.json \
  --test-fraction 0.5 --seed 42 --output /new/path/split.json
```

`--source-split` also accepts the original prepared `split.json`. Use the committed
manifest directly to prepare data and start a **new run from recipe pretrained weights**:

```bash
python train.py prepare_only=true data.root=/path/to/za_traffic_2020 \
  data.prepared_dir=data/traffic_three_way \
  data.split_manifest=splits/train_val_test_v1.json data.same_class_merge_iou=0.5
python train.py model=yolov8 data.root=/path/to/za_traffic_2020 \
  data.prepared_dir=data/traffic_three_way \
  data.split_manifest=splits/train_val_test_v1.json data.same_class_merge_iou=0.5 \
  tracking.name=yolov8-three-way
```

Add the same `data.annotation_corrections=annotation_patches/cross_class_v1/decisions.csv`
to both commands if using the completed review package. Its train membership and
annotation identity remain protected; only the held-out partition can change.
Training uses val for checkpoint selection/early stopping; test is excluded.
Do not resume an old training run after changing its validation split.

Evaluate the immutable W&B model artifact twice, changing only `evaluation.split`:

```bash
python evaluate.py 'analysis.checkpoint=wandb://entity/project/run_ID_model:v1' \
  data.root=/path/to/za_traffic_2020 data.prepared_dir=data/eval_three_way \
  data.split_manifest=splits/train_val_test_v1.json evaluation.split=val
python evaluate.py 'analysis.checkpoint=wandb://entity/project/run_ID_model:v1' \
  data.root=/path/to/za_traffic_2020 data.prepared_dir=data/eval_three_way \
  data.split_manifest=splits/train_val_test_v1.json evaluation.split=test
```

The default is `val`; requesting a missing test split is an error. Results, snapshots
and W&B metrics are separated by subset and baseline/tuned variant. Keep inference
settings identical across both evaluations. Tune only on val (pass the same manifest
to `tune.py`), then explicitly pass the chosen confidence/NMS to both evaluations.
Diagnostics also use val. For old checkpoints selected on the full validation set,
the test results are retrospective, not independent; metrics and HTML record this
overlap. Artifacts without context remain usable with a warning, but their train
membership cannot be verified. The Kaggle notebook defaults to this fixed manifest.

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

IoU-based grouping proposes removals; inspect random review samples before interpreting the cleaned dataset as corrected ground truth. Compare models on the same validation images **and** the same annotation policy. Artifact-mode evaluation preserves the original annotation policy. To evaluate an existing checkpoint against cleaned/reviewed ground truth, use `evaluation.ground_truth=clean` with explicit annotation settings and a fixed split manifest; training membership stays unchanged.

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

Preparation validates the hashes and reuses the review's original street split; an explicit `data.split_manifest` must preserve train and the combined held-out pool, and may subdivide val into val/test. It applies decisions **after** automatic same-class cleaning, then writes the final `effective_annotations.csv`, YOLO labels, `annotation_corrections_audit.csv`, correction counts, and a copy of the decision package. The existing `cleaning_by_*.csv` tables and removal audit describe the automatic stage before manual decisions. Never edit an existing prepared snapshot or its YOLO labels directly; changing decisions requires a new `data.prepared_dir`.

In `notebooks/kaggle_pipeline.ipynb`, set `ANNOTATION_CORRECTIONS = 'annotation_patches/cross_class_v1/decisions.csv'` after committing the completed review, and checkout that commit with `REPO_REF`. The notebook forwards this option to prepare, smoke, train and resume and gives the prepared directory a patch-version suffix. The default `None` preserves the previous behavior; incomplete reviews cannot start training.

Training artifacts include the decision package, audit, final annotation snapshot and hashes. Both `evaluate.py` and `diagnose.py` restore the artifact's decisions when rebuilding data in a fresh Kaggle session, rather than using a training-machine path or the latest repository patch. A missing or changed decision package is an error. Old artifacts retain their original policy. To compare an old model against newly corrected ground truth, explicitly set `evaluation.ground_truth=clean` (or `small_evaluation.ground_truth=clean`) and supply the review and split paths; artifact-mode evaluation enforces the training run's annotation identity.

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

This also works in a new Kaggle session. Analysis caches the immutable W&B model, restores its config, and checks CSV, annotation and train membership identity. An explicit `data.split_manifest` may repartition the held-out pool while keeping train unchanged; changing source data or train membership is rejected. Post-training stages require a W&B model artifact URI. Older weights-only artifacts use the current configuration with a warning that training membership cannot be verified.

Evaluation batch defaults to 1 independently of training. Native AP uses confidence 0.001. Operating micro-P/R/F1 use evaluation.conf=0.25 and evaluation.match_iou=0.5. Matching IoU differs from NMS IoU. Ultralytics AP and supplemental COCO AP are labeled separately.

Small-object evaluation is a separate command; `evaluate.py` now writes overall metrics only. Both commands read the same `evaluation.*` runtime settings and support YOLO and Faster R-CNN artifacts.

### Small signs and visual comparisons

```bash
python small_evaluate.py \
  'analysis.checkpoint=wandb://<entity>/<project>/run_<id>_model:vN' \
  analysis.run_dir=/kaggle/working/traffic_sign_runs/<run-name> \
  data.root=/kaggle/input/<dataset>/za_traffic_2020 \
  data.prepared_dir=/kaggle/working/prepared_traffic_signs \
  evaluation.split=val evaluation.device=0 evaluation.batch_size=1
```

This runs independently of `evaluate.py`. In the notebook, run the **Small-sign metrics** cell immediately after **Evaluate in a new session**; its `evaluation.*` overrides are listed inline so they can be edited independently of the evaluate cell. After setup, fill in RUN_NAME and ARTIFACT_URI at the top of the small-sign cell; it sets RUN_DIR itself and produces the report without running the evaluate cell. ZIP packaging remains in the existing Export cell.

The CLI defaults to `small_evaluation.ground_truth=artifact`, preserving the checkpoint's annotation policy. The YOLO notebook's small-sign cell explicitly uses **clean GT: same-class IoU 0.5 plus the completed `cross_class_v1` review**, with the fixed train/val/test split. This lets an old raw-trained baseline and a clean-trained model be evaluated against the same answers without retraining either model. For the same workflow from the CLI, add:

```bash
small_evaluation.ground_truth=clean \
data.same_class_merge_iou=0.5 \
data.annotation_corrections=annotation_patches/cross_class_v1/decisions.csv \
data.split_manifest=splits/train_val_test_v1.json
```

Clean mode requires an explicit split manifest. It overrides evaluation annotations only, retaining the artifact's training context and checks on the source CSV and known training membership. `training_annotation_preparation` and `evaluation_annotation_preparation` are saved separately; `annotation_preparation` remains an alias for evaluation GT. Weights-only artifacts still have unverified training membership. `evaluate.py` also accepts `evaluation.ground_truth=clean` with the same `data.*` overrides. Its CLI default remains `evaluation.ground_truth=artifact`; tune/diagnose retain the artifact annotation policy.

On Kaggle, update the repository to a commit containing this code and both `decisions.csv` and `decisions.manifest.json`; the small-sign cell checks these inputs before running. Keep the original dataset mount. No extra dependency or separately uploaded clean dataset is required: clean labels are rebuilt in a separate cache keyed by source/split/review/settings, while old raw caches and reports remain intact. Run the baseline again in clean mode, then reuse **that clean run's** sample manifest or `compare_to` for the improved model. Old raw-GT manifests are rejected when their GT differs. The evaluation split remains controlled by `EVAL_SPLIT`; selecting test does not by itself establish an independent test set.

The report includes **mAP50, mAP50-95 and operating recall** for GT areas `<128`, `<256`, `<512`, `<1024 px^2` in original images. The main result is `<1024`. AP uses `evaluation.inference.score_threshold` (default 0.001) and COCO maxDets=100; operating recall uses `evaluation.conf` and `evaluation.match_iou` (0.25/0.5). Empty groups are N/A. Recall is also plotted for disjoint area bins. Size is based on the original GT boxes, independently of inference resizing/tiling.

Each attempt under `small_evaluation/<split>/<variant>/` contains `index.html`, metric/size/error CSVs, provenance/config, PNG plots and two galleries: up to **3 images per error type** (miss, wrong class, localization, localization+class, duplicate, extra), plus **6 fixed images selected from GT coverage**. Examples show an overview and 4x crops, GT/prediction IDs, classes, confidence and IoU. Low-IoU associations (minimum 0.1) are diagnostic only. Missed means no associated prediction at the chosen confidence; extra predictions use predicted area, while duplicates refer to small GT.

To reuse the exact six images and crops for an improved model, pass `small_evaluation.sample_manifest=/path/to/baseline/sample_manifest.json`. To also render baseline/current pairs, use `small_evaluation.compare_to=/path/to/baseline/attempt` instead. Save/download the baseline attempt and make it available in the next session. Different weights/imgsz/tiling are allowed; source images, GT, split and size cutoff must agree. Model names and inference settings are printed on comparisons. Both galleries and all tables are included by the existing report exporter; legacy reports remain supported.


Each attempt has a unique directory; the manifest records its status and exact path. Failures raise errors and are not reported as success.

## Local video demo (Streamlit)

The demo plays uploaded video with live, frame-by-frame detection in one large
preview. It does not preprocess or encode a result video before playback, and it
does not require FFmpeg or the training dataset. Download the model before
presenting; after that, inference works offline. Frame skipping is controlled by
the user: the app never drops extra source frames to catch up when inference is
slow. Playback slows down when hardware cannot keep up.

Install in an environment compatible with the pinned training dependencies
(Python 3.11+ is required by the pinned OpenVINO runtime). Install a CUDA-enabled PyTorch build appropriate
for your machine if using an NVIDIA GPU; the app also supports CPU inference.

```powershell
python -m pip install -r requirements-demo.txt
```

The demo defaults to **OpenVINO FP32** on CPU. In **Cài đặt nâng cao → Backend**,
choose **PyTorch** to compare with the original runtime (Auto/CPU/CUDA), or launch
with `--backend pytorch`. OpenVINO is pinned in the demo requirements; the training
requirements remain independent of it. A missing OpenVINO installation is shown
with an install command, and the backend selector remains available.

Log into W&B using `wandb login` (or provide `WANDB_API_KEY` through your environment).
Copy the artifact reference from your completed training run and replace `<run_id>`:

```powershell
python download_demo_model.py "ducholmes-vietnam-national-university-hanoi/Traffic Sign/run_<run_id>_model:best"
python -m streamlit run demo.py --server.address 127.0.0.1 -- --checkpoint outputs/demo/model/best.pt
```

OpenVINO converts the selected checkpoint once, before video playback, and reuses
the completed export under `outputs/demo/model/openvino_fp32/`. To prepare it
explicitly before opening the UI:

```powershell
python export_demo_openvino.py --checkpoint outputs/demo/model/best.pt --imgsz 640
```

The conversion uses FP32 (`quantize=32`), batch 1, dynamic shapes and no embedded
NMS. Dynamic shapes preserve the same rectangular letterboxing as PyTorch for
landscape/portrait frames; the inference size remains the selected value. The
runtime is explicitly targeted at the Intel **CPU**, with FP32 precision on
Windows and the Ultralytics OpenVINO `LATENCY` performance hint. A dummy frame
initializes the predictor once so reading class names on UI reruns does not
recompile a throwaway model. The real video's first inference still warms up its
actual input shape before the playback clock starts.
The OpenVINO worker also caps PyTorch's pre/postprocessing threads at two, matching
Ultralytics' backend setup, so idle OpenMP threads do not compete with OpenVINO.

Each cache entry records the source checkpoint SHA-256, inference size, export
settings and Ultralytics/OpenVINO versions in `export.json`. Changing weights,
size or package version creates a separate cache entry. Conversion stages a copy
of the weights and publishes a complete model directory; the source checkpoint
is not modified. Incomplete, unreadable or mismatched cache entries trigger an
automatic rebuild into a separate cache generation. Existing bundles are kept,
including ones another Windows session may have open, and later runs reuse the
valid rebuilt bundle. A failed conversion leaves the previous cache untouched.
Exports need no calibration data or training dataset.

A local CPU check used the existing checkpoint at inference size 640 in separate
processes for PyTorch and OpenVINO, with three warmups and three repeats. Median
headless results on the i7-8665U were:

| Measurement | PyTorch | OpenVINO FP32 |
| --- | --- | --- |
| Prediction call, mean over the same 20 samples | 160.3 ms | 134.3 ms |
| Video worker, skip 0 | 3.92 FPS | 4.31 FPS |
| Video worker, skip 4 | 2.93 FPS | 3.85 FPS |

The sample check used 16 validation images and four video frames. Both runtimes
produced the same eight detections with matching classes; minimum matched box IoU
was 0.999999, maximum coordinate difference was 0.000031 pixels and maximum
confidence difference was below 0.000001. Preprocessed tensor shapes matched.
The serialized graph's floating constants were FP32, and the runtime reported
CPU execution, float32 precision and LATENCY mode. This is a numerical smoke
check, not a full-dataset mAP evaluation. Worker measurements used the same first
60 source frames and manual skip settings; they exclude browser rendering and
model startup. CPU timing varies, and this improvement does not reach 25–30 FPS.

Use the **model** artifact (`run_<run_id>_model:best`), rather than the periodic
recovery checkpoint. You can replace `:best` with an immutable version such as
`:v0`. The downloader records the resolved artifact version and digest beside
`best.pt`. Pass `--output` to the downloader for a different destination, and pass
that checkpoint path when starting Streamlit. Model files and outputs are ignored
by Git. See the official [W&B artifact download documentation](https://docs.wandb.ai/models/artifacts/download-and-use-an-artifact).

Choose settings in the sidebar, then upload an MP4 up to 200 MB. Playback starts
automatically as soon as the upload and first inference are ready. The first
inference warms up the model before the playback clock starts, so model startup
does not skip the beginning of the video. Advanced controls include inference
size, runtime backend, labels/confidence, box width and class filtering. With
PyTorch, Auto chooses CUDA when available, otherwise CPU; CUDA is hidden when
unavailable. OpenVINO FP32 exposes CPU only. Selecting no
classes displays the original frames with detection FPS equal to zero.
Confidence text is shown alongside labels when labels are enabled.

The sidebar's **Bỏ qua giữa hai lần nhận diện (frame)** slider ranges from 0 to 29
(default 0). A value of 0 processes every frame; 2 processes frames 0, 3, 6, ...;
4 processes frames 0, 5, 10, ... . This exact sampling pattern is preserved even
when inference is slow. Stop the video, change this setting and replay to apply it.
Skipped frames are decoded without retrieving/rendering them and do not run the
model. Increasing this value reduces the number of predictions, but does not make
an individual prediction faster or increase the smoothness of the preview.

The app locks settings and uploads during playback. **Dừng** requests cancellation;
it takes effect after the current frame's inference or interrupts a playback wait.
After completion or cancellation, change settings and use **Chạy lại từ đầu** to
restart. A new upload automatically starts a new run; ordinary UI reruns never
restart an existing upload. Closing the browser is not a cancellation request:
use **Dừng** first and wait for confirmation before closing it.

The UI checks for new previews at most 30 times per second and replaces the image
only when its sequence changes. The worker encodes each new 960x540 RGB preview
once as JPEG at quality 100; Streamlit receives those existing bytes without
encoding the same NumPy image again on every UI tick. The idle image is cached.
Single-element placeholders outside the polling fragment retain the picture
between updates without accumulating image elements. Statistics and progress
refresh at most four times per second during steady playback; first-frame,
cancellation, error and completion transitions refresh them immediately. A full
app rerun reseeds the placeholders from the current job's snapshot.

The project config disables Streamlit's `runner.postScriptGC`. Streamlit 1.58
otherwise forces a full generation-2 garbage collection after every production
fragment execution; on the loaded local model that pause measured about 142 ms,
which is incompatible with a 33 ms refresh interval. Python's normal automatic
garbage collector remains enabled. Streamlit's AppTest runner skips this forced
cleanup, so AppTest and worker-only FPS measurements miss its cost. Restart the
server after changing this setting. If launching outside the project directory,
pass `--runner.postScriptGC false` before the script's `--` argument separator.

The worker retains only the latest annotated preview, without a growing frame
queue. Source FPS and the selected skip count determine playback pacing.
No wall-clock-based frame dropping is used;
even videos above 30 FPS retain every selected frame and play slower if needed.
Detection FPS is the number of completed predictions in a rolling one-second
window (normalized to elapsed playback time during the first second). The initial warmup prediction
is excluded from this rate. It includes the effect of playback pacing and is not
a model-only benchmark. The UI also reports source FPS, inference milliseconds per
frame, skipped frames and source-time progress. Inference timing covers the
synchronous prediction call, excluding annotation and preview rendering.

Bounding boxes are drawn at source resolution before the complete annotated image
is scaled into a centered 16:9 preview, with padding for portrait/square videos.
The picture is never stretched or cropped. Larger inference sizes may help small
signs but cost more time and memory. NMS IoU is fixed at 0.75 and max detections at
300. Video audio is not played.

Completion retains the last frame and statistics; it does not switch to a saved
video player. Jobs live under `outputs/demo/jobs/<unique-id>/`, with their input
and settings. No intermediate AVI or output MP4 is generated. Jobs are retained;
remove old job directories manually when the app is stopped to reclaim disk space.

Before presenting, run a short representative video, verify that detection appears
before the video ends, check FPS/progress, try stopping and replaying, then
disconnect the network and repeat. A corrupt video, invalid FPS metadata, or an
inference failure is reported in the UI. FPS depends on the model, inference size,
video resolution and available CPU/GPU; each selected frame is processed in order
and each prediction takes its actual inference time. Source progress can advance
slower than elapsed wall time when inference is slow.

Display optimization does not change the checkpoint, inference size, bounding-box
rendering or fixed source-frame sampling. It removes duplicate JPEG work and UI
updates; the inference rate can still limit visible motion. When comparing
performance, warm up the model, use identical source frames/settings and report
preview construction, JPEG encoding and image-update work separately from model
inference and browser rendering.

A local headless comparison on an Intel i7-8665U used the existing checkpoint,
`imgsz=640`, the first 60 source frames of the same clip, three warmup predictions
and three runs per configuration. Both versions processed exactly 60 frames at
skip 0 and 12 at skip 4. The main thread exercised Streamlit's image conversion
path at up to 30 Hz while the real inference worker ran in the background.
The following are medians; FPS excludes the first prediction/startup:

| Configuration | JPEG encodes before → after | Processing FPS before → after |
| --- | --- | --- |
| Skip 0 | 853 → 60 | 2.04 → 2.88 |
| Skip 4, initial comparison | 157 → 12 | 2.13 → 1.51 |
| Skip 4, confirmation without concurrent tests | 183 → 12 | 1.79 → 2.22 |

These measurements exclude network transfer, browser rendering and full widget
marshalling. Source-resolution preview construction remained about 54–58 ms per
processed frame in the confirmation run; JPEG encoding moved from the UI thread
to the worker and cost about 12 ms per processed frame. Total FPS was noisy:
one confirmation run averaged about 855 ms per prediction versus about 319 ms
in another optimized run. Duplicate image work was consistently removed, but
these results do not establish a stable browser FPS improvement or a 30 FPS target.

The demo requirements pin Starlette alongside Streamlit. With Streamlit 1.58.0,
newer Starlette media middleware can cause `Expected ASGI message
'http.response.start', but got 'http.response.body'`, breaking images and video
playback. Stop Streamlit, reinstall `requirements-demo.txt`, then restart the
server if this error appears. Reload the browser after restarting.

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

The notebooks include optional predict.py commands for public-test images; these have no AP metrics. Both YOLO and Faster R-CNN support the W&B analysis workflow.

## Faster R-CNN on Kaggle

Use [notebooks/kaggle_fasterrcnn_pipeline.ipynb](notebooks/kaggle_fasterrcnn_pipeline.ipynb) (or the dedicated parallel experiment notebooks below) for Faster R-CNN ResNet50-FPN v2 pretrained on COCO. It preserves the dataset cleaning, reviewed-label options and fixed train/val/test manifest from the YOLO notebook. Defaults: centered letterbox **640x640**, **20 epochs maximum**, patience 10, batch 2 (`model.grad_accum_steps=1`) on GPU 0, AMP, AdamW lr `1e-4` / weight decay `1e-4`, warmup 3 epochs + cosine 17 epochs. Reduce `TRAIN_BATCH` to 1 and increase `GRAD_ACCUM_STEPS` (e.g. `TRAIN_BATCH = 1`, `GRAD_ACCUM_STEPS = 2` for `1280x1280`) to keep effective batch size while fitting in Kaggle T4/P100 VRAM. Torch and torchvision must be a compatible pair; preflight checks CUDA and the torchvision NMS operator.

Dedicated parallel Kaggle notebooks (preconfigured to clone branch `test` with `SPLIT_MANIFEST = 'splits/train_val_test_v1.json'` and `ANNOTATION_CORRECTIONS = 'annotation_patches/cross_class_v1/decisions.csv'`):

- [notebooks/kaggle_fasterrcnn_01_eval_baseline.ipynb](notebooks/kaggle_fasterrcnn_01_eval_baseline.ipynb): clean `val` evaluation of baseline Faster R-CNN (`run_gyxcoli5_model:v0`) plus commented templates for winner `test` and `small_evaluate`.
- [notebooks/kaggle_fasterrcnn_02_anchor16_640.ipynb](notebooks/kaggle_fasterrcnn_02_anchor16_640.ipynb): `640x640` training with smaller FPN anchors (`model.anchor_sizes=[16,32,64,128,256]`, `batch=2`, `epochs=20`).
- [notebooks/kaggle_fasterrcnn_03_1280_hsv.ipynb](notebooks/kaggle_fasterrcnn_03_1280_hsv.ipynb): `1280x1280` training with `anchor_sizes=[16,32,64,128,256]`, `RandomHSV`, `batch=1`, `grad_accum_steps=2`, `epochs=12`.
- [notebooks/kaggle_fasterrcnn_04_tiling640.ipynb](notebooks/kaggle_fasterrcnn_04_tiling640.ipynb): `640x640` training with `model.tiling.enabled=true` (`tile_size=640`, `overlap=0.2`, `min_box_visibility=0.2`, `anchor_sizes=[16,32,64,128,256]`, `batch=2`, `epochs=10`) and tiled `val` evaluation (`evaluation.tile=640`).
- [notebooks/kaggle_fasterrcnn_05_baseline_clean_640.ipynb](notebooks/kaggle_fasterrcnn_05_baseline_clean_640.ipynb): clean-data ablation at `640x640` matching baseline (`anchor_sizes=null`, `augmentation.enabled=false`, `epochs=20`).
- [notebooks/kaggle_fasterrcnn_06_anchor8_640.ipynb](notebooks/kaggle_fasterrcnn_06_anchor8_640.ipynb): ultra-small anchor run at `640x640` (`anchor_sizes=[8,16,32,64,128]`, `RandomHSV`, `epochs=20`).
- [notebooks/kaggle_fasterrcnn_07_960_hsv.ipynb](notebooks/kaggle_fasterrcnn_07_960_hsv.ipynb): intermediate `960x960` resolution (`anchor_sizes=[16,32,64,128,256]`, `RandomHSV`, `batch=1`, `grad_accum_steps=2`, `epochs=16`).
- [notebooks/kaggle_fasterrcnn_08_1280_anchor32.ipynb](notebooks/kaggle_fasterrcnn_08_1280_anchor32.ipynb): `1280x1280` with default COCO anchors (`anchor_sizes=null`, `RandomHSV`, `batch=1`, `grad_accum_steps=2`, `epochs=12`).
- [notebooks/kaggle_fasterrcnn_09_tiling480.ipynb](notebooks/kaggle_fasterrcnn_09_tiling480.ipynb): `480x480` tiling (`tile_size=480`, `overlap=0.2`, `anchor_sizes=[16,32,64,128,256]`, `epochs=8`, `evaluation.tile=480`).

Only train images receive the pinned Ultralytics `RandomHSV` augmentation (`hsv_h=0.015`, `hsv_s=0.2`, `hsv_v=0.4`), with correct RGB/BGR conversion. There are no flips, affine transforms or mosaic. Validation and test use deterministic letterbox only unless tiled inference is requested. Optional `model.anchor_sizes` (default `null`) overrides the ResNet50-FPN anchor generator across feature levels and is saved into `best.pt` / `last.pt` so evaluation and analysis restore it automatically. Optional `model.tiling` (default `enabled=false`) crops `tile_size=640` patches with `overlap=0.2` and `min_box_visibility=0.2` during training (retaining empty background tiles). Set `RUN_SMOKE=True` for the optional 2-epoch run on a seeded 2% train subset; full validation is retained. Faster R-CNN optimizer resume is not implemented.

The main notebook defaults to fresh-session evaluation (`RUN_TRAINING = False`) and sets `ANNOTATION_CORRECTIONS = 'annotation_patches/cross_class_v1/decisions.csv'`. Fill in `RUN_NAME` and the exact versioned `ARTIFACT_URI` in configuration, then run Install and preflight, Command runner, Select the source run, Evaluate and Export. Prepare, smoke and training cells automatically skip in this mode; no local training manifest is required. Set `EVAL_SPLIT` to `val` or `test` and edit `EVALUATION_ARGS` for evaluation settings. The Faster R-CNN notebook defaults to `EVALUATION_GROUND_TRUTH = 'clean'`: Evaluate and Small-sign metrics both apply `SAME_CLASS_MERGE_IOU`, `ANNOTATION_CORRECTIONS` and `SPLIT_MANIFEST` from the configuration cell. Set `ANNOTATION_CORRECTIONS` to your completed decisions CSV (with its sibling `.manifest.json`) to evaluate old checkpoints against the reviewed labels. No retraining is required. To use the original training labels, select `EVALUATION_GROUND_TRUTH = 'artifact'`. Clean caches are keyed by checkpoint and GT inputs, and metrics record training/evaluation annotation policies separately. Diagnostics and tuning still use artifact labels. Small-sign metrics, Diagnostics, Tuning and Predict run separately. To train a new model, set `RUN_TRAINING = True`, then run prepare and train before source selection. New artifacts contain best weights, class names, config, environment and split/annotation context. For direct CLI use, add `model=fasterrcnn`; artifacts with complete context also restore the backend and anchor configuration automatically. Older weights-only artifacts still require explicit backend selection and cannot verify training membership.

Faster R-CNN evaluation exports COCO AP50/AP50:95, per-class AP and COCO PR at IoU 0.50, alongside the existing operating P/R/F1, confidence curves and confusion matrix. Reports label COCO and Ultralytics metrics separately, and remain compatible with older YOLO reports. Small-sign metrics use **original-image area**, not 640-pixel resized area. Reuse a YOLO `small_evaluation.sample_manifest` or `small_evaluation.compare_to` to inspect the same six images and crops when dataset, split and labels match. `evaluation.device=[0,1]`, `diagnostic.device=[0,1]` and `tuning.device=[0,1]` shard analysis images across GPUs; training uses a single GPU. Tiled inference is disabled by default (`tile=false`); set `evaluation.tile=640` or `evaluation.tile=480` (shared by `evaluate` and `small_evaluate`) alongside `model.tiling.overlap` to evaluate tiling checkpoints with overlapping full-image prediction merging.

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
