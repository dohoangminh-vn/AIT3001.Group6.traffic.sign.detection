"""Portable, explicit human decisions applied after automatic annotation cleaning."""

import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from src.annotation_cleaning import bbox_iou, clean_annotations, csv_text


CORRECTION_POLICY = "manual_box_decisions_v1"
DECISION_FIELDS = ["image_id", "box_id", "category_id", "class_name", "action", "new_category_id", "note"]
CORRECTION_AUDIT_FIELDS = [
    "image_id", "box_id", "action", "old_category_id", "new_category_id",
    "old_class_name", "new_class_name", "bbox_xywh", "note",
]


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def exact_records(records):
    unique = {}
    for record in records:
        unique.setdefault((record["image_id"], record["category_id"], record["bbox"]), record)
    return list(unique.values())


def review_records(records, threshold):
    """Match the preparation policy without changing source records."""
    return clean_annotations(records, threshold)[0] if threshold is not None else exact_records(records)


def cross_class_pairs(records, threshold):
    if isinstance(threshold, bool) or not 0 < float(threshold) <= 1:
        raise ValueError("Review IoU must be a finite number in (0, 1]")
    threshold = float(threshold)
    grouped = defaultdict(list)
    for record in records:
        grouped[record["image_id"]].append(record)
    pairs = []
    for image_id, members in grouped.items():
        for first, second in combinations(members, 2):
            if first["category_id"] == second["category_id"]:
                continue
            overlap = bbox_iou(first["bbox"], second["bbox"])
            if overlap >= threshold:
                pairs.append((image_id, first, second, overlap))
    return sorted(pairs, key=lambda pair: (-pair[3], pair[0], int(pair[1]["row"]["box_id"]),
                                         int(pair[2]["row"]["box_id"])))


def record_key(record):
    return record["image_id"], int(record["row"]["box_id"])


def load_corrections(path):
    path = Path(path).expanduser().resolve()
    manifest_path = path.with_suffix(".manifest.json")
    if not path.is_file() or not manifest_path.is_file():
        raise ValueError(f"Annotation corrections require {path} and {manifest_path}")
    csv_bytes, manifest_bytes = path.read_bytes(), manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8-sig"))
    if manifest.get("policy") != CORRECTION_POLICY:
        raise ValueError("Unsupported annotation corrections policy")
    return {
        "csv_bytes": csv_bytes, "manifest_bytes": manifest_bytes, "manifest": manifest,
        "identity": {
            "annotation_corrections_policy": CORRECTION_POLICY,
            "annotation_corrections_sha256": hashlib.sha256(csv_bytes).hexdigest(),
            "annotation_corrections_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        },
    }


def apply_corrections(records, fields, names, patch, source_hash, same_class_merge_iou, split):
    """Validate a complete review, then return corrected copies, audit and counts."""
    manifest = patch["manifest"]
    if manifest.get("source_csv_sha256") != source_hash:
        raise ValueError("Annotation corrections source CSV hash differs from the reviewed dataset")
    base_hash = text_hash(csv_text(fields, [record["row"] for record in records]))
    if (manifest.get("base_effective_csv_sha256") != base_hash
            or manifest.get("same_class_merge_iou") != same_class_merge_iou):
        raise ValueError("Annotation corrections base snapshot or cleaning policy differs from the review")
    if manifest.get("split_manifest", {}).get("splits") != split:
        raise ValueError("Annotation corrections split differs from the reviewed split")
    pairs = cross_class_pairs(records, manifest.get("review_iou", 0.5))
    candidates = {record_key(record) for _, first, second, _ in pairs for record in (first, second)}
    expected = manifest.get("review_box_keys")
    if expected != [list(key) for key in sorted(candidates)]:
        raise ValueError("Annotation corrections review coverage differs from the candidate boxes")
    by_key = {record_key(record): record for record in records}
    decisions = {}
    reader = csv.DictReader(io.StringIO(patch["csv_bytes"].decode("utf-8-sig"), newline=""))
    if reader.fieldnames != DECISION_FIELDS:
        raise ValueError(f"Annotation corrections CSV must have columns {DECISION_FIELDS}")
    for line, row in enumerate(reader, 2):
        try:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("Malformed decision row; preserve all CSV columns")
            key = int(row["image_id"]), int(row["box_id"])
            if key in decisions:
                raise ValueError(f"Duplicate decision for box {key}")
            if key not in candidates or key not in by_key:
                raise ValueError(f"Unknown review box {key}")
            record = by_key[key]
            if int(row["category_id"]) != record["category_id"] or row["class_name"] != record["row"]["supercategory"]:
                raise ValueError(f"Original class differs for box {key}")
            action = row["action"].strip()
            if action not in {"keep", "delete", "relabel"}:
                raise ValueError(f"Box {key} is pending or has an invalid action; complete every decision")
            category = int(row["new_category_id"]) if action == "relabel" else record["category_id"]
            if category not in range(1, len(names) + 1):
                raise ValueError(f"Invalid category for box {key}")
            if action != "relabel" and row["new_category_id"].strip():
                raise ValueError("Only relabel decisions may set new_category_id")
            decisions[key] = (action, category, row["note"])
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"Annotation corrections row {line}: {exc}") from exc
    if set(decisions) != candidates:
        raise ValueError("Annotation corrections must decide every review box exactly once")

    corrected, audit = [], []
    for record in records:
        decision = decisions.get(record_key(record))
        if decision is None:
            corrected.append(record)
            continue
        action, category, note = decision
        audit.append(dict(
            image_id=record["image_id"], box_id=record["row"]["box_id"], action=action,
            old_category_id=record["category_id"], new_category_id="" if action == "delete" else category,
            old_class_name=record["row"]["supercategory"],
            new_class_name="" if action == "delete" else names[category - 1],
            bbox_xywh=str(record["bbox"]), note=note,
        ))
        if action != "delete":
            corrected.append({**record, "category_id": category,
                              "row": {**record["row"], "category_id": str(category),
                                      "supercategory": names[category - 1]}})
    if {record["image_id"] for record in corrected} != {record["image_id"] for record in records}:
        raise ValueError("Annotation corrections cannot delete every annotation of an image")
    keys = [(record["image_id"], record["category_id"], record["bbox"]) for record in corrected]
    if len(keys) != len(set(keys)):
        raise ValueError("Decisions create exact same-class duplicate boxes; explicitly delete the redundant box")
    if {record["category_id"] for record in corrected} != set(range(1, len(names) + 1)):
        raise ValueError("Annotation corrections must retain all dataset categories")
    counts = Counter(row["action"] for row in audit)
    return corrected, audit, {
        "manual_reviewed_boxes": len(audit), "manual_annotations_deleted": counts["delete"],
        "manual_annotations_relabeled": counts["relabel"],
    }
