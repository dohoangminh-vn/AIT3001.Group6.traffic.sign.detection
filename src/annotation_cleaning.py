"""Deterministic, class-aware annotation cleaning in original pixel coordinates."""

import csv
import io
import math
import random
from collections import Counter, defaultdict
from itertools import combinations


CLEANING_POLICY = "complete_link_medoid_v1"
AUDIT_FIELDS = [
    "image_id", "source_category_id", "class_name", "group_id", "reason",
    "kept_box_id", "removed_box_id", "kept_source_row", "removed_source_row",
    "kept_bbox_xywh", "removed_bbox_xywh", "iou_to_kept", "group_min_iou",
    "representative_mean_iou", "unique_group_size",
]


def bbox_iou(first, second):
    x, y, width, height = first
    other_x, other_y, other_width, other_height = second
    intersection = max(0.0, min(x + width, other_x + other_width) - max(x, other_x)) * max(
        0.0, min(y + height, other_y + other_height) - max(y, other_y)
    )
    return intersection / (width * height + other_width * other_height - intersection)


def clean_annotations(records, threshold):
    """Return retained source records, removal audit and near-duplicate counts.

    Records carry image_id, category_id, bbox, source_row and the original CSV row.
    Exact duplicates never add weight to the representative's mean IoU.
    """
    if isinstance(threshold, bool) or not math.isfinite(float(threshold)) or not 0 < float(threshold) <= 1:
        raise ValueError("same_class_merge_iou must be null or a finite number in (0, 1]")
    threshold = float(threshold)
    canonical, originals, groups = {}, defaultdict(list), defaultdict(list)
    for record in records:
        key = (record["image_id"], record["category_id"], record["bbox"])
        if key not in canonical:
            canonical[key] = record
            groups[key[:2]].append(record)
        originals[canonical[key]["source_row"]].append(record)

    retained, audit = [], []
    near_groups = near_removed = 0
    affected_images = set()
    for members in groups.values():
        scores = {(i, j): bbox_iou(members[i]["bbox"], members[j]["bbox"])
                  for i, j in combinations(range(len(members)), 2)}

        def score(first, second):
            return scores[tuple(sorted((first, second)))]

        clusters = [(i,) for i in range(len(members))]
        while True:
            candidates = []
            for i, j in combinations(range(len(clusters)), 2):
                minimum = min(score(a, b) for a in clusters[i] for b in clusters[j])
                if minimum >= threshold:
                    merged = tuple(sorted(clusters[i] + clusters[j]))
                    candidates.append((-minimum, tuple(members[k]["source_row"] for k in merged), i, j, merged))
            if not candidates:
                break
            _, _, i, j, merged = min(candidates)
            clusters = [cluster for k, cluster in enumerate(clusters) if k not in (i, j)] + [merged]

        for cluster in clusters:
            means = {i: math.fsum(score(i, j) for j in cluster if j != i) / (len(cluster) - 1)
                     if len(cluster) > 1 else 1.0 for i in cluster}
            representative = min(cluster, key=lambda i: (-means[i], members[i]["source_row"]))
            kept = members[representative]
            retained.append(kept)
            minimum = min((score(i, j) for i, j in combinations(cluster, 2)), default=1.0)
            group_id = f"{kept['image_id']}:{kept['category_id']}:{kept['source_row']}"
            if len(cluster) > 1:
                near_groups += 1
                near_removed += len(cluster) - 1
                affected_images.add(kept["image_id"])
            for i in cluster:
                canonical_member = members[i]
                for removed in originals[canonical_member["source_row"]]:
                    if removed["source_row"] == kept["source_row"]:
                        continue
                    audit.append({
                        "image_id": kept["image_id"], "source_category_id": kept["category_id"],
                        "class_name": kept["row"]["supercategory"], "group_id": group_id,
                        "reason": "exact_duplicate" if removed["source_row"] != canonical_member["source_row"]
                                  else "same_class_overlap",
                        "kept_box_id": kept["row"]["box_id"], "removed_box_id": removed["row"]["box_id"],
                        "kept_source_row": kept["source_row"], "removed_source_row": removed["source_row"],
                        "kept_bbox_xywh": str(kept["bbox"]), "removed_bbox_xywh": str(removed["bbox"]),
                        "iou_to_kept": bbox_iou(kept["bbox"], removed["bbox"]), "group_min_iou": minimum,
                        "representative_mean_iou": means[representative], "unique_group_size": len(cluster),
                    })
    retained.sort(key=lambda record: record["source_row"])
    audit.sort(key=lambda row: row["removed_source_row"])
    return retained, audit, {
        "near_duplicate_groups": near_groups, "near_duplicate_annotations_removed": near_removed,
        "near_duplicate_images": len(affected_images),
    }


def csv_text(fieldnames, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def cleaning_reports(records, retained, audit, seed):
    """Return per-class/per-image counts and reproducible stratified review rows."""
    unique = {}
    for record in records:
        unique.setdefault((record["image_id"], record["category_id"], record["bbox"]), record)
    tables = {}
    for name, key in (("class", "category_id"), ("image", "image_id")):
        counts = [Counter(record[key] for record in source) for source in (records, unique.values(), retained)]
        tables[name] = [{key: value, "raw_count": counts[0][value], "after_exact_dedup": counts[1][value],
                         "retained_count": counts[2][value], "removed_count": counts[0][value] - counts[2][value]}
                        for value in sorted(counts[0])]
    sized_strata, seen_groups = defaultdict(list), set()
    kept_by_row = {record["source_row"]: record for record in retained}
    for row in audit:
        if row["reason"] != "same_class_overlap" or row["group_id"] in seen_groups:
            continue
        seen_groups.add(row["group_id"])
        _, _, width, height = kept_by_row[row["kept_source_row"]]["bbox"]
        area = width * height
        size = "small" if area < 32**2 else "medium" if area < 96**2 else "large"
        sized_strata[(row["source_category_id"], size)].append({**row, "size": size})
    rng = random.Random(seed)
    samples = []
    for key, rows in sorted(sized_strata.items()):
        samples.extend(rng.sample(rows, min(5, len(rows))))
    return tables, samples
