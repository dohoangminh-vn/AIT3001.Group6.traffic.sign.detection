# Human annotation decisions

Store each portable review in its own version directory, containing `decisions.csv` and `decisions.manifest.json`. Generate it with `review_annotations.py`; generated comparison images belong under `outputs/`.

Complete every `pending` decision locally before enabling `data.annotation_corrections` or the Kaggle notebook's `ANNOTATION_CORRECTIONS`. Use `keep`, `delete`, or `relabel`; only `relabel` accepts `new_category_id` (source IDs 1–7). Keep the existing IDs, original class columns and manifest unchanged when editing decisions by hand. A box shown in multiple comparisons still has only one CSV row.

To extend an existing review with a same-class or low-IoU pair, rerun `review_annotations.py` with the same base prepared dataset, patch/output directories and `--add-pair IMAGE_ID BOX_A BOX_B`. Repeat the flag for multiple pairs. This verifies the original review identity and coverage, preserves the old decision bytes, appends only newly selected boxes with `action=pending`, and updates the manifest's `additional_review_pairs` plus the review images/report. All IDs refer to boxes retained in the base prepared dataset. Repeated selections add no duplicate rows. `--refresh-report` subsequently reuses these explicit selections and preserves both decision files byte-for-byte. The new pending decisions must be completed before the package can be applied.

Commit the completed CSV and its manifest together, then use the same repository commit on Kaggle. Source images, source annotations, prepared datasets and review images are not part of the package. Training artifacts preserve an immutable copy for evaluation/diagnostics in later sessions.
