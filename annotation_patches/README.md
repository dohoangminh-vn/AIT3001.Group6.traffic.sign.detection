# Human annotation decisions

Store each portable review in its own version directory, containing `decisions.csv` and `decisions.manifest.json`. Generate it with `review_annotations.py`; generated comparison images belong under `outputs/`.

Complete every `pending` decision locally before enabling `data.annotation_corrections` or the Kaggle notebook's `ANNOTATION_CORRECTIONS`. Use `keep`, `delete`, or `relabel`; only `relabel` accepts `new_category_id` (source IDs 1–7). Keep the existing IDs, original class columns and manifest unchanged. A box shown in multiple comparisons still has only one CSV row.

Commit the completed CSV and its manifest together, then use the same repository commit on Kaggle. Source images, source annotations, prepared datasets and review images are not part of the package. Training artifacts preserve an immutable copy for evaluation/diagnostics in later sessions.
