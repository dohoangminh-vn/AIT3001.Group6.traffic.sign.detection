"""Generate dataset EDA tables for ZA Traffic 2020 annotations."""

import argparse
import ast
import csv
import math
from collections import defaultdict
from pathlib import Path


SIZE_BINS = (
    ("small", 0.0, 32**2),
    ("medium", 32**2, 96**2),
    ("large", 96**2, math.inf),
)
OVERLAP_THRESHOLDS = (0.0, 0.1, 0.5, 0.75)
CROSS_CLASS_OVERLAP_THRESHOLD = 0.75
CROSS_CLASS_INSPECTION_THRESHOLD = 0.5
SAME_CLASS_OVERLAP_THRESHOLD = 0.75
SAME_CLASS_INSPECTION_THRESHOLD = 0.5


def _quantile(values, probability):
    """Return a linearly interpolated quantile for a non-empty sequence."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _write_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _iou(first, second):
    """Compute IoU for xyxy boxes."""
    intersection_width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    intersection_height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    intersection = intersection_width * intersection_height
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def _overlap_pair_row(first, second, iou):
    pair = {"image_id": first["image_id"], "street_id": first["street_id"], "iou": iou}
    for prefix, annotation in (("first", first), ("second", second)):
        pair.update({
            f"{prefix}_source_category_id": annotation["category_id"],
            f"{prefix}_class_name": annotation["class_name"],
            f"{prefix}_bbox_xywh": str(annotation["bbox"]),
            f"{prefix}_box_id": annotation["box_id"],
            f"{prefix}_source_row": annotation["source_row"],
        })
    return pair


def _overlap_image_rows(pairs):
    pairs_by_image = defaultdict(list)
    for pair in pairs:
        pairs_by_image[pair["image_id"]].append(pair)
    return [{
        "image_id": image_id,
        "street_id": image_pairs[0]["street_id"],
        "pair_count": len(image_pairs),
        "iou_min": min(pair["iou"] for pair in image_pairs),
        "iou_max": max(pair["iou"] for pair in image_pairs),
    } for image_id, image_pairs in sorted(pairs_by_image.items(),
                                          key=lambda item: (int(item[0]), item[0]))]


def _inspection_sample_lines(image_rows):
    """Show at most five unique images at each end of the group's IoU range."""
    lines = ["", "Inspection samples: up to 5 images with the highest per-image maximum IoU "
             "and up to 5 with the lowest per-image minimum IoU. Ties use ascending numeric image ID. "
             "The two sample lists may share images. Full image and pair lists remain in the CSV files."]
    for title, field, direction in (("Highest IoU", "iou_max", -1), ("Lowest IoU", "iou_min", 1)):
        selected = sorted(image_rows, key=lambda row: (direction * row[field], int(row["image_id"]), row["image_id"]))[:5]
        lines.extend(["", f"**{title} (up to 5 images)**", "",
                      "Image IDs: " + (", ".join(row["image_id"] for row in selected) or "none") + ".",
                      "", "| Image ID | Street ID | Pairs in group | Min IoU | Max IoU |",
                      "|---:|---:|---:|---:|---:|"])
        for row in selected:
            lines.append(f"| {row['image_id']} | {row['street_id']} | {row['pair_count']} | "
                         f"{row['iou_min']:.6f} | {row['iou_max']:.6f} |")
    return lines


def analyze(root, output_dir, annotation_csv=None, *, inspect_low_iou=False):
    """Read labeled training annotations and write CSV tables plus summary."""
    root = Path(root).expanduser().resolve()
    if root.name == "traffic_train":
        root = root.parent
    output_dir = Path(output_dir).expanduser().resolve()
    source = Path(annotation_csv).expanduser().resolve() if annotation_csv else root / "traffic_train" / "annotation.csv"
    if not source.is_file():
        raise FileNotFoundError(f"Annotation CSV not found: {source}")
    if inspect_low_iou:
        from src.annotation_inspection import candidate_detail_lines, candidate_metrics, export_inspection

        if output_dir == root or root in output_dir.parents:
            raise ValueError("Inspection outputs must be outside the source dataset")
        if output_dir.exists() and any(output_dir.iterdir()):
            raise ValueError("Inspection requires a new, empty output directory")

    raw_images = {}
    classes = {}
    raw_annotations = []
    duplicate_groups = defaultdict(list)
    geometry_classes = defaultdict(set)
    geometry_annotations = defaultdict(list)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for line_number, row in enumerate(csv.DictReader(stream), 2):
            try:
                image_id = row["image_id"]
                street_id = row["street_id"]
                category_id = int(row["category_id"])
                class_name = row["supercategory"]
                width, height = int(row["width"]), int(row["height"])
                bbox = ast.literal_eval(row["bbox"])
                if len(bbox) != 4:
                    raise ValueError("bbox must have four values")
                x, y, box_width, box_height = map(float, bbox)
                if not all(math.isfinite(value) for value in (x, y, box_width, box_height)):
                    raise ValueError("bbox coordinates must be finite")
                if width <= 0 or height <= 0 or box_width <= 0 or box_height <= 0:
                    raise ValueError("image and bbox dimensions must be positive")
            except (KeyError, TypeError, ValueError, SyntaxError) as error:
                raise ValueError(f"{source}, row {line_number}: {error}") from error

            if category_id in classes and classes[category_id] != class_name:
                raise ValueError(f"Inconsistent class name for category {category_id}")
            classes[category_id] = class_name
            image = raw_images.setdefault(image_id, {
                "street_ids": set(), "width": width, "height": height,
            })
            if image["width"] != width or image["height"] != height:
                raise ValueError(f"Inconsistent image dimensions for image_id {image_id}")
            image["street_ids"].add(street_id)
            record = {
                "image_id": image_id,
                "street_id": street_id,
                "category_id": category_id,
                "class_name": class_name,
                "width": width,
                "height": height,
                "bbox": (x, y, box_width, box_height),
                "box": (x, y, x + box_width, y + box_height),
                "box_id": row.get("box_id", ""),
                "source_row": line_number,
                "file_name": row.get("file_name", ""),
            }
            raw_annotations.append(record)
            duplicate_key = (image_id, category_id, record["bbox"])
            duplicate_groups[duplicate_key].append(record)
            geometry_key = (image_id, record["bbox"])
            geometry_classes[geometry_key].add(category_id)
            geometry_annotations[geometry_key].append(record)

    if not raw_images:
        raise ValueError(f"No annotation rows found in {source}")
    street_conflicts = {image_id: sorted(image["street_ids"]) for image_id, image in raw_images.items()
                        if len(image["street_ids"]) != 1}
    if street_conflicts:
        sample = "; ".join(f"{image_id}: {streets}" for image_id, streets in list(street_conflicts.items())[:10])
        raise ValueError(f"Images must map to exactly one street_id; conflicts: {sample}")

    duplicate_rows = [records for records in duplicate_groups.values() if len(records) > 1]
    duplicate_annotations_removed = sum(len(records) - 1 for records in duplicate_rows)
    cross_class_geometry = [records for key, records in geometry_annotations.items()
                            if len(geometry_classes[key]) > 1]
    unique_annotations = [records[0] for records in duplicate_groups.values()]

    images = {}
    street_images = defaultdict(set)
    street_boxes = defaultdict(int)
    class_boxes = defaultdict(int)
    class_images = defaultdict(set)
    size_boxes = defaultdict(int)
    size_images = defaultdict(set)
    class_size_boxes = defaultdict(int)
    areas = []
    for image_id, metadata in raw_images.items():
        images[image_id] = {
            "image_id": image_id,
            "street_ids": metadata["street_ids"],
            "width": metadata["width"],
            "height": metadata["height"],
            "boxes": 0,
            "classes": set(),
            "areas": [],
            "sizes": defaultdict(int),
            "annotations": [],
        }
    for record in unique_annotations:
        image_id = record["image_id"]
        category_id = record["category_id"]
        street_id = record["street_id"]
        _, _, box_width, box_height = record["bbox"]
        image = images[image_id]
        image["boxes"] += 1
        image["classes"].add(category_id)
        image["annotations"].append(record)

        area = box_width * box_height
        areas.append(area)
        image["areas"].append(area)
        class_boxes[category_id] += 1
        class_images[category_id].add(image_id)
        street_images[street_id].add(image_id)
        street_boxes[street_id] += 1

        size_name = next(name for name, lower, upper in SIZE_BINS if lower <= area < upper)
        image["sizes"][size_name] += 1
        size_boxes[size_name] += 1
        size_images[size_name].add(image_id)
        class_size_boxes[(category_id, size_name)] += 1

    overlap_pairs = []
    cross_class_overlap_pairs = []
    same_class_review_pairs = []
    low_iou_pairs = []
    overlapping_images = {threshold: set() for threshold in OVERLAP_THRESHOLDS}
    overlapping_pair_counts = {threshold: 0 for threshold in OVERLAP_THRESHOLDS}
    total_image_pairs = 0
    for image_id, image in images.items():
        annotations = image["annotations"]
        total_image_pairs += len(annotations) * (len(annotations) - 1) // 2
        for first_index in range(len(annotations)):
            first = annotations[first_index]
            for second_index in range(first_index + 1, len(annotations)):
                second = annotations[second_index]
                iou = _iou(first["box"], second["box"])
                if inspect_low_iou:
                    metrics = candidate_metrics(first["bbox"], second["bbox"], iou)
                    if metrics is not None:
                        low_iou_pairs.append({
                            **_overlap_pair_row(first, second, iou), **metrics,
                            "class_relation": "same" if first["category_id"] == second["category_id"] else "cross",
                        })
                for threshold in OVERLAP_THRESHOLDS:
                    if iou > threshold if threshold == 0 else iou >= threshold:
                        overlapping_pair_counts[threshold] += 1
                        overlapping_images[threshold].add(image_id)
                if iou > 0:
                    overlap_pairs.append({
                        "image_id": image_id,
                        "street_id": next(iter(image["street_ids"])),
                        "first_category_id": first["category_id"] - 1,
                        "first_class_name": first["class_name"],
                        "second_category_id": second["category_id"] - 1,
                        "second_class_name": second["class_name"],
                        "iou": iou,
                    })
                if first["category_id"] != second["category_id"] and iou >= CROSS_CLASS_INSPECTION_THRESHOLD:
                    cross_class_overlap_pairs.append(_overlap_pair_row(first, second, iou))
                if first["category_id"] == second["category_id"] and iou >= SAME_CLASS_INSPECTION_THRESHOLD:
                    same_class_review_pairs.append(_overlap_pair_row(first, second, iou))
    overlap_pairs.sort(key=lambda row: (-row["iou"], int(row["image_id"]),
                                        row["first_category_id"], row["second_category_id"]))
    cross_class_overlap_pairs.sort(key=lambda row: (-row["iou"], int(row["image_id"]),
                                                    row["first_source_row"], row["second_source_row"]))
    cross_class_review_pairs = cross_class_overlap_pairs
    cross_class_review_images = _overlap_image_rows(cross_class_review_pairs)
    cross_class_lower_pairs = [pair for pair in cross_class_overlap_pairs
                               if pair["iou"] < CROSS_CLASS_OVERLAP_THRESHOLD]
    cross_class_overlap_pairs = [pair for pair in cross_class_overlap_pairs
                                 if pair["iou"] >= CROSS_CLASS_OVERLAP_THRESHOLD]
    cross_class_overlap_images = _overlap_image_rows(cross_class_overlap_pairs)
    cross_class_lower_images = _overlap_image_rows(cross_class_lower_pairs)
    cross_class_shared_image_ids = ({row["image_id"] for row in cross_class_overlap_images}
                                    & {row["image_id"] for row in cross_class_lower_images})
    boundary_pairs = [pair for pair in cross_class_lower_pairs
                      if pair["iou"] == CROSS_CLASS_INSPECTION_THRESHOLD]
    same_class_review_pairs.sort(key=lambda row: (-row["iou"], int(row["image_id"]),
                                                  row["first_source_row"], row["second_source_row"]))
    same_class_overlap_pairs = [pair for pair in same_class_review_pairs
                                if pair["iou"] >= SAME_CLASS_OVERLAP_THRESHOLD]
    same_class_overlap_images = _overlap_image_rows(same_class_overlap_pairs)
    same_class_lower_pairs = [pair for pair in same_class_review_pairs
                              if pair["iou"] < SAME_CLASS_OVERLAP_THRESHOLD]
    same_class_lower_images = _overlap_image_rows(same_class_lower_pairs)
    same_class_shared_image_ids = ({row["image_id"] for row in same_class_overlap_images}
                                   & {row["image_id"] for row in same_class_lower_images})

    output_dir.mkdir(parents=True, exist_ok=True)
    total_boxes = len(areas)
    image_rows = []
    for image_id, image in sorted(images.items(), key=lambda item: (int(item[0]), item[0])):
        image_rows.append({
            "image_id": image_id,
            "street_id": next(iter(image["street_ids"])),
            "width": image["width"],
            "height": image["height"],
            "bbox_count": image["boxes"],
            "class_count": len(image["classes"]),
            "bbox_area_min_px2": min(image["areas"]),
            "bbox_area_median_px2": _quantile(image["areas"], 0.5),
            **{f"{name}_bbox_count": image["sizes"][name] for name, _, _ in SIZE_BINS},
        })
    _write_csv(output_dir / "image_stats.csv", [
        "image_id", "street_id", "width", "height", "bbox_count", "class_count",
        "bbox_area_min_px2", "bbox_area_median_px2", "small_bbox_count",
        "medium_bbox_count", "large_bbox_count",
    ], image_rows)

    class_rows = [{
        "category_id": category_id - 1,
        "source_category_id": category_id,
        "class_name": class_name,
        "bbox_count": class_boxes[category_id],
        "image_count": len(class_images[category_id]),
        "bbox_fraction": class_boxes[category_id] / total_boxes,
    } for category_id, class_name in sorted(classes.items())]
    _write_csv(output_dir / "class_counts.csv", [
        "category_id", "source_category_id", "class_name", "bbox_count", "image_count", "bbox_fraction",
    ], class_rows)

    street_rows = [{
        "street_id": street_id,
        "image_count": len(street_images[street_id]),
        "bbox_count": street_boxes[street_id],
        "image_fraction": len(street_images[street_id]) / len(images),
    } for street_id in sorted(street_images, key=lambda value: (-len(street_images[value]), value))]
    _write_csv(output_dir / "street_counts.csv", [
        "street_id", "image_count", "bbox_count", "image_fraction",
    ], street_rows)

    size_rows = [{
        "size": name,
        "area_min_px2_inclusive": lower,
        "area_max_px2_exclusive": "inf" if math.isinf(upper) else upper,
        "bbox_count": size_boxes[name],
        "bbox_fraction": size_boxes[name] / total_boxes,
        "image_count": len(size_images[name]),
        "image_fraction": len(size_images[name]) / len(images),
    } for name, lower, upper in SIZE_BINS]
    _write_csv(output_dir / "box_size_distribution.csv", [
        "size", "area_min_px2_inclusive", "area_max_px2_exclusive", "bbox_count",
        "bbox_fraction", "image_count", "image_fraction",
    ], size_rows)

    class_size_rows = [{
        "category_id": category_id - 1,
        "class_name": classes[category_id],
        "size": size_name,
        "bbox_count": class_size_boxes[(category_id, size_name)],
        "class_bbox_fraction": class_size_boxes[(category_id, size_name)] / class_boxes[category_id],
    } for category_id in sorted(classes) for size_name, _, _ in SIZE_BINS]
    _write_csv(output_dir / "class_size_counts.csv", [
        "category_id", "class_name", "size", "bbox_count", "class_bbox_fraction",
    ], class_size_rows)

    class_size_lookup = {(row["category_id"], row["size"]): row for row in class_size_rows}
    image_bbox_counts = [image["boxes"] for image in images.values()]
    image_bbox_histogram = defaultdict(int)
    for count in image_bbox_counts:
        image_bbox_histogram[count] += 1
    overlap_class_pair_counts = defaultdict(int)
    for pair in overlap_pairs:
        first_id, second_id = sorted((pair["first_category_id"], pair["second_category_id"]))
        overlap_class_pair_counts[(first_id, second_id)] += 1
    overlap_ious = [pair["iou"] for pair in overlap_pairs]

    overlap_threshold_rows = [{
        "threshold": threshold,
        "comparison": ">" if threshold == 0 else ">=",
        "total_pairs_same_image": total_image_pairs,
        "overlapping_pairs": overlapping_pair_counts[threshold],
        "pair_fraction": overlapping_pair_counts[threshold] / total_image_pairs if total_image_pairs else 0.0,
        "images_with_overlap": len(overlapping_images[threshold]),
        "image_fraction": len(overlapping_images[threshold]) / len(images),
    } for threshold in OVERLAP_THRESHOLDS]
    _write_csv(output_dir / "overlap_thresholds.csv", [
        "threshold", "comparison", "total_pairs_same_image", "overlapping_pairs", "pair_fraction",
        "images_with_overlap", "image_fraction",
    ], overlap_threshold_rows)
    _write_csv(output_dir / "overlap_pairs.csv", [
        "image_id", "street_id", "first_category_id", "first_class_name",
        "second_category_id", "second_class_name", "iou",
    ], overlap_pairs)
    overlap_pair_fields = [
        "image_id", "street_id", "iou",
        "first_source_category_id", "first_class_name", "first_bbox_xywh", "first_box_id", "first_source_row",
        "second_source_category_id", "second_class_name", "second_bbox_xywh", "second_box_id", "second_source_row",
    ]
    for prefix, pairs, image_summary in (
        ("cross_class_overlap", cross_class_overlap_pairs, cross_class_overlap_images),
        ("cross_class_overlap_ge_050", cross_class_review_pairs, cross_class_review_images),
        ("cross_class_overlap_050_to_075", cross_class_lower_pairs, cross_class_lower_images),
        ("same_class_overlap", same_class_overlap_pairs, same_class_overlap_images),
        ("same_class_overlap_050_to_075", same_class_lower_pairs, same_class_lower_images),
    ):
        _write_csv(output_dir / f"{prefix}_pairs.csv", overlap_pair_fields, pairs)
        _write_csv(output_dir / f"{prefix}_images.csv", [
            "image_id", "street_id", "pair_count", "iou_min", "iou_max",
        ], image_summary)
    duplicate_audit_rows = [{
        "image_id": records[0]["image_id"],
        "street_id": records[0]["street_id"],
        "source_category_id": records[0]["category_id"],
        "class_name": records[0]["class_name"],
        "bbox_xywh": str(records[0]["bbox"]),
        "annotation_count": len(records),
        "duplicates_removed": len(records) - 1,
        "box_ids": ";".join(str(record["box_id"]) for record in records),
        "source_rows": ";".join(str(record["source_row"]) for record in records),
    } for records in duplicate_rows]
    _write_csv(output_dir / "duplicate_annotations.csv", [
        "image_id", "street_id", "source_category_id", "class_name", "bbox_xywh",
        "annotation_count", "duplicates_removed", "box_ids", "source_rows",
    ], duplicate_audit_rows)
    cross_class_rows = [{
        "image_id": records[0]["image_id"],
        "street_id": records[0]["street_id"],
        "bbox_xywh": str(records[0]["bbox"]),
        "source_category_ids": ";".join(str(value) for value in sorted({record["category_id"] for record in records})),
        "class_names": ";".join(classes[value] for value in sorted({record["category_id"] for record in records})),
        "annotation_count": len(records),
        "box_ids": ";".join(str(record["box_id"]) for record in records),
        "source_rows": ";".join(str(record["source_row"]) for record in records),
    } for records in cross_class_geometry]
    _write_csv(output_dir / "cross_class_bbox_conflicts.csv", [
        "image_id", "street_id", "bbox_xywh", "source_category_ids", "class_names",
        "annotation_count", "box_ids", "source_rows",
    ], cross_class_rows)

    lines = [
        "# ZA Traffic 2020 — EDA summary", "",
        f"- Annotation source: `{source}`",
        f"- Labeled images: {len(images):,}",
        f"- Raw annotation rows: {len(raw_annotations):,}",
        f"- Exact duplicate rows removed: {duplicate_annotations_removed:,} across {len(duplicate_rows):,} duplicate groups.",
        f"- Unique bbox annotations used for every EDA table: {total_boxes:,}",
        f"- Same-image, same-coordinate boxes with different classes (retained and flagged): {len(cross_class_rows):,}.",
        f"- Classes: {len(classes)}",
        f"- Streets: {len(street_images)}",
        "- Duplicate key: same image ID + exact bbox `[x, y, w, h]` coordinates + same class. The source CSV is not modified.",
        "- Area is computed from original pixel bbox width × height; COCO bins use small < 1,024 px², medium 1,024–< 9,216 px², and large ≥ 9,216 px².",
        "",
        "## Bounding-box area quantiles (px²)",
        "",
        "| Percentile | Area |", "|---:|---:|",
    ]
    lines.extend(f"| {percentile:.0%} | {_quantile(areas, percentile):.2f} |"
                 for percentile in (0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1))
    lines.extend(["", "## COCO size groups", "", "| Group | Area (px²) | Boxes | Box share | Images containing group |",
                  "|---|---:|---:|---:|---:|"])
    for row in size_rows:
        upper = "∞" if row["area_max_px2_exclusive"] == "inf" else f"<{row['area_max_px2_exclusive']:,.0f}"
        lower = f"≥{row['area_min_px2_inclusive']:,.0f}" if row["size"] == "large" else f"{row['area_min_px2_inclusive']:,.0f}"
        interval = f"{lower}–{upper}" if row["size"] != "large" else lower
        lines.append(f"| {row['size']} | {interval} | {row['bbox_count']:,} | {row['bbox_fraction']:.1%} | {row['image_count']:,} |")
    lines.extend(["", "## Class distribution", "",
                  "Image counts are not mutually exclusive: an image can contain multiple classes.",
                  "", "| Class | Bboxes | Share of bboxes | Images containing class |", "|---|---:|---:|---:|"])
    for row in class_rows:
        lines.append(f"| {row['class_name']} | {row['bbox_count']:,} | {row['bbox_fraction']:.1%} | {row['image_count']:,} |")
    lines.extend(["", "## Bbox size by class", "",
                  "Counts are bbox counts; percentages show the size-group share within each class.",
                  "", "| Class | Small | Medium | Large |", "|---|---:|---:|---:|"])
    for category_id, class_name in sorted(classes.items()):
        cells = []
        for size_name in ("small", "medium", "large"):
            row = class_size_lookup[(category_id - 1, size_name)]
            cells.append(f"{row['bbox_count']:,} ({row['class_bbox_fraction']:.1%})")
        lines.append(f"| {class_name} | " + " | ".join(cells) + " |")
    lines.extend(["", "## Images by street", "",
                  "| Street ID | Images | Share of images | Bboxes |", "|---:|---:|---:|---:|"])
    for row in street_rows:
        lines.append(f"| {row['street_id']} | {row['image_count']:,} | {row['image_fraction']:.1%} | {row['bbox_count']:,} |")
    lines.extend(["", "## Bboxes per image", "",
                  f"Images have {min(image_bbox_counts)}–{max(image_bbox_counts)} bboxes; mean {sum(image_bbox_counts) / len(image_bbox_counts):.2f}, median {_quantile(image_bbox_counts, 0.5):.0f}.",
                  "", "| Bboxes in image | Number of images |", "|---:|---:|"])
    lines.extend(f"| {count} | {image_bbox_histogram[count]:,} |" for count in sorted(image_bbox_histogram))
    lines.extend(["", "## Ground-truth bbox overlap", "",
                  "IoU is computed between distinct bbox pairs in the same image. Pair fractions use all same-image pairs as the denominator; image fractions use all labeled images. These thresholds describe rectangle overlap and do not establish visual occlusion.",
                  "", "| IoU threshold | Overlapping pairs | Pair fraction | Images with overlap | Image fraction |",
                  "|---:|---:|---:|---:|---:|"])
    for row in overlap_threshold_rows:
        lines.append(f"| {row['comparison']} {row['threshold']:.2f} | {row['overlapping_pairs']:,} / {row['total_pairs_same_image']:,} | {row['pair_fraction']:.2%} | {row['images_with_overlap']:,} / {len(images):,} | {row['image_fraction']:.2%} |")
    if overlap_pairs:
        lines.extend(["", "Positive-IoU pair summary: "
                      f"{len(overlap_pairs):,} pairs; IoU median {_quantile(overlap_ious, 0.5):.3f}, "
                      f"95th percentile {_quantile(overlap_ious, 0.95):.3f}, "
                      f"exact-IoU-1 pairs {sum(iou == 1 for iou in overlap_ious):,}.",
                      "", "Most frequent overlapping class pairs (IoU > 0):",
                      "Counts include every pair with any positive-area intersection; they are not filtered at the 0.1, 0.5, or 0.75 thresholds above.",
                      "", "| Class pair | Pairs with IoU > 0 |", "|---|---:|"])
        top_class_pairs = sorted(overlap_class_pair_counts.items(), key=lambda item: (-item[1], item[0]))[:10]
        for (first_id, second_id), count in top_class_pairs:
            label = classes[first_id + 1] if first_id == second_id else f"{classes[first_id + 1]} × {classes[second_id + 1]}"
            lines.append(f"| {label} | {count:,} |")
        lines.extend(["", "Highest-IoU bbox pairs for visual review:", "",
                      "| Image ID | Street ID | Class pair | IoU |", "|---:|---:|---|---:|"])
        for pair in overlap_pairs[:10]:
            label = pair["first_class_name"] if pair["first_class_name"] == pair["second_class_name"] else f"{pair['first_class_name']} × {pair['second_class_name']}"
            lines.append(f"| {pair['image_id']} | {pair['street_id']} | {label} | {pair['iou']:.3f} |")
    lines.extend(["", "## Strong cross-class bbox overlap", "",
                  f"Different-class pairs in the same image with IoU >= {CROSS_CLASS_OVERLAP_THRESHOLD:.2f}: "
                  f"{len(cross_class_overlap_pairs):,} pairs across {len(cross_class_overlap_images):,} images.",
                  "Counts are after exact same-class deduplication and include identical boxes with different labels. "
                  "These are candidates for visual review, not confirmed annotation errors. "
                  "Pair CSV category IDs are the original source IDs (1-based); source rows include the header. "
                  "The first source annotation represents each deduplicated group.",
                  "", "Visualize an image with `python visualize_image.py <image_id> --deduplicate`."])
    lines.extend(_inspection_sample_lines(cross_class_overlap_images))
    lines.extend(["", "## Complete cross-class inspection: IoU >= 0.50", "",
                  "Filter each box pair by its own IoU. No images are excluded because another pair in the same "
                  "image has a higher IoU. An image in the strong group has at least one qualifying strong pair; "
                  "its other pairs may have lower IoU.",
                  "", f"Complete review: {len(cross_class_review_pairs):,} pairs across "
                  f"{len(cross_class_review_images):,} images. Full list: `cross_class_overlap_ge_050_pairs.csv`.",
                  "", "| Cross-class inspection group | Pairs | Images |", "|---|---:|---:|",
                  f"| IoU >= {CROSS_CLASS_OVERLAP_THRESHOLD:.2f} | {len(cross_class_overlap_pairs):,} | {len(cross_class_overlap_images):,} |",
                  f"| {CROSS_CLASS_INSPECTION_THRESHOLD:.2f} <= IoU < {CROSS_CLASS_OVERLAP_THRESHOLD:.2f} | {len(cross_class_lower_pairs):,} | {len(cross_class_lower_images):,} |",
                  f"| All IoU >= {CROSS_CLASS_INSPECTION_THRESHOLD:.2f} | {len(cross_class_review_pairs):,} | {len(cross_class_review_images):,} |",
                  "", "The two bands are disjoint by pair, not by image; do not add image counts to get the total. "
                  f"Images appearing in both cross-class bands: {len(cross_class_shared_image_ids):,}.",
                  "", f"The lower bound is inclusive: IoU exactly {CROSS_CLASS_INSPECTION_THRESHOLD:.2f} is included "
                  f"({len(boundary_pairs):,} different-class pairs). IoU exactly 0.75 belongs only to the strong band.",
                  "", "### Lower cross-class band: 0.50 <= IoU < 0.75", "",
                  "Full pair and image lists are in `cross_class_overlap_050_to_075_pairs.csv` and "
                  "`cross_class_overlap_050_to_075_images.csv`, including images also present in the strong band.",
                  "", "Lower-band pairs (up to 20; the CSV contains every pair):", "",
                  "| Image ID | First box ID | Second box ID | IoU | Image also in strong band |",
                  "|---:|---:|---:|---:|---|"])
    for pair in cross_class_lower_pairs[:20]:
        shared = "yes" if pair["image_id"] in cross_class_shared_image_ids else "no"
        lines.append(f"| {pair['image_id']} | {pair['first_box_id']} | {pair['second_box_id']} | {pair['iou']:.6f} | {shared} |")
    lines.extend(_inspection_sample_lines(cross_class_lower_images))
    lines.extend(["", "## Same-class overlap inspection: different bbox coordinates", "",
                  "Compare boxes in the same image with the same category but different exact xywh coordinates. "
                  "Exact same-image, same-coordinate, same-class duplicates have already been collapsed, keeping "
                  "the first source annotation. High IoU marks candidates for review; it does not prove two boxes "
                  "describe the same object. These reports do not remove boxes from the source or training labels.",
                  "", "The two inspection groups are disjoint by box pair, not by image. The high group contains same-class pairs "
                  f"with IoU >= {SAME_CLASS_OVERLAP_THRESHOLD:.2f}. The lower group uses "
                  f"{SAME_CLASS_INSPECTION_THRESHOLD:.2f} <= IoU < {SAME_CLASS_OVERLAP_THRESHOLD:.2f}. "
                  "A single image may appear in both groups with different qualifying pairs; no images are excluded "
                  "based on same-class or different-class overlap elsewhere in that image. IoU exactly 0.50 "
                  "is included in the lower group and exactly 0.75 belongs only to the high group.",
                  "", f"Images appearing in both same-class groups: {len(same_class_shared_image_ids):,}. "
                  "Both same-class and cross-class inspection retain all qualifying pairs, even in shared images.",
                  "", "| Same-class inspection group | Pairs | Images |",
                  "|---|---:|---:|",
                  f"| IoU >= {SAME_CLASS_OVERLAP_THRESHOLD:.2f} | {len(same_class_overlap_pairs):,} | {len(same_class_overlap_images):,} |",
                  f"| {SAME_CLASS_INSPECTION_THRESHOLD:.2f} <= IoU < {SAME_CLASS_OVERLAP_THRESHOLD:.2f} | {len(same_class_lower_pairs):,} | {len(same_class_lower_images):,} |",
                  "", "Pair CSVs contain original category IDs, class names, both xywh boxes, box IDs and source rows. "
                  "Image CSVs contain unique image IDs, pair counts and IoU ranges, sorted numerically. "
                  "Visualize an image with `python visualize_image.py <image_id> --deduplicate`."])
    for title, rows in (("Same-class IoU >= 0.75", same_class_overlap_images),
                        ("Lower same-class 0.50 <= IoU < 0.75", same_class_lower_images)):
        lines.extend(["", f"### {title}"])
        lines.extend(_inspection_sample_lines(rows))
    lines.extend(["", "## Outputs", "", "- `class_counts.csv`: bbox count and image count per class.",
                  "- `street_counts.csv`: images and boxes per street.",
                  "- `box_size_distribution.csv`: COCO size bins.",
                  "- `class_size_counts.csv`: size-bin counts within each class.",
                  "- `image_stats.csv`: per-image counts and bbox-area summary.",
                  "- `overlap_thresholds.csv`: pair and image overlap rates at each IoU threshold.",
                  "- `overlap_pairs.csv`: every positive-IoU bbox pair after dedup, sorted by IoU descending.",
                  f"- `cross_class_overlap_pairs.csv`: different-class pairs with IoU >= {CROSS_CLASS_OVERLAP_THRESHOLD:.2f}, including coordinates and source references.",
                  "- `cross_class_overlap_images.csv`: affected image IDs, pair counts, and minimum/maximum IoU, sorted by numeric image ID.",
                  "- `cross_class_overlap_ge_050_pairs.csv`: every different-class pair with IoU >= 0.50, with no image exclusion.",
                  "- `cross_class_overlap_ge_050_images.csv`: all review image IDs and per-image pair/IoU statistics.",
                  "- `cross_class_overlap_050_to_075_pairs.csv`: different-class pairs with 0.50 <= IoU < 0.75, including images in the strong band.",
                  "- `cross_class_overlap_050_to_075_images.csv`: lower-band cross-class image IDs and per-image pair/IoU statistics.",
                  "- `same_class_overlap_pairs.csv`: same-class, different-coordinate pairs with IoU >= 0.75 after exact deduplication.",
                  "- `same_class_overlap_images.csv`: high-group same-class image IDs and per-image pair/IoU statistics.",
                  "- `same_class_overlap_050_to_075_pairs.csv`: same-class pairs with 0.50 <= IoU < 0.75; images may also appear in the high same-class group.",
                  "- `same_class_overlap_050_to_075_images.csv`: lower-group same-class image IDs and per-image pair/IoU statistics, with no image exclusion.",
                  "- `duplicate_annotations.csv`: exact same-image, same-class bbox duplicates and source rows.",
                  "- `cross_class_bbox_conflicts.csv`: identical bbox coordinates assigned different classes; retained in EDA and overlap pending review.", ""])
    inspection_counts = {}
    if inspect_low_iou:
        inspection_counts = export_inspection(root, source, output_dir, images, low_iou_pairs)
        lines.extend([
            "## Low-IoU duplicate candidates", "",
            f"{inspection_counts['low_iou_candidate_pairs']} pairs across "
            f"{inspection_counts['low_iou_candidate_images']} images: "
            f"{inspection_counts['low_iou_priority_pairs']} priority / "
            f"{inspection_counts['low_iou_extended_pairs']} extended; "
            f"{inspection_counts['low_iou_same_class_pairs']} same-class / "
            f"{inspection_counts['low_iou_cross_class_pairs']} cross-class.", "",
            "Only IoU < 0.5 is considered. Priority: IoS >= 0.8 OR normalized center distance <= 0.5 "
            "with width and height ratios <= 2. Extended: remaining pairs with normalized center "
            "distance <= 0.75 and both ratios <= 2. IoS has no size-ratio restriction.", "",
            "Center distance = sqrt((dx/min(widths))^2 + (dy/min(heights))^2), using box centers. "
            "Candidates are inspection heuristics, not confirmed duplicate objects. "
            "Every qualifying pair is retained, including images with other high-IoU pairs.", "",
        ])
        lines.extend(candidate_detail_lines(low_iou_pairs))
    (output_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return {"images": len(images), "raw_annotations": len(raw_annotations), "duplicates_removed": duplicate_annotations_removed,
            "boxes": total_boxes, "classes": len(classes), "cross_class_conflicts": len(cross_class_rows),
            "cross_class_overlap_pairs": len(cross_class_overlap_pairs),
            "cross_class_overlap_images": len(cross_class_overlap_images),
            "cross_class_overlap_ge_050_pairs": len(cross_class_review_pairs),
            "cross_class_overlap_ge_050_images": len(cross_class_review_images),
            "cross_class_overlap_050_to_075_pairs": len(cross_class_lower_pairs),
            "cross_class_overlap_050_to_075_images": len(cross_class_lower_images),
            "same_class_overlap_pairs": len(same_class_overlap_pairs),
            "same_class_overlap_images": len(same_class_overlap_images),
            "same_class_overlap_050_to_075_pairs": len(same_class_lower_pairs),
            "same_class_overlap_050_to_075_images": len(same_class_lower_images),
            "streets": len(street_images), "output_dir": output_dir, **inspection_counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="archive/za_traffic_2020",
                        help="Dataset root containing traffic_train/annotation.csv")
    parser.add_argument("--output-dir", default="outputs/eda", help="Directory for EDA outputs")
    parser.add_argument("--annotation-csv", help="Optional effective_annotations.csv; images remain under --data-root")
    parser.add_argument("--inspect-low-iou", action="store_true",
                        help="Export low-IoU candidate tables and a visual gallery; requires a new output directory")
    args = parser.parse_args()
    result = analyze(args.data_root, args.output_dir, annotation_csv=args.annotation_csv,
                     inspect_low_iou=args.inspect_low_iou)
    print(f"EDA complete: {result['images']} images, {result['raw_annotations']} raw annotations, "
          f"removed {result['duplicates_removed']} duplicates; {result['boxes']} unique annotations, "
          f"{result['classes']} classes, {result['streets']} streets; "
          f"{result['cross_class_overlap_pairs']} cross-class pairs with IoU >= {CROSS_CLASS_OVERLAP_THRESHOLD:.2f} "
          f"in {result['cross_class_overlap_images']} images; "
          f"all cross-class IoU >= {CROSS_CLASS_INSPECTION_THRESHOLD:.2f}: "
          f"{result['cross_class_overlap_ge_050_pairs']} pairs in "
          f"{result['cross_class_overlap_ge_050_images']} images; "
          f"same-class IoU >= {SAME_CLASS_OVERLAP_THRESHOLD:.2f}: "
          f"{result['same_class_overlap_pairs']} pairs in {result['same_class_overlap_images']} images; "
          f"same-class {SAME_CLASS_INSPECTION_THRESHOLD:.2f} <= IoU < {SAME_CLASS_OVERLAP_THRESHOLD:.2f}: "
          f"{result['same_class_overlap_050_to_075_pairs']} pairs in "
          f"{result['same_class_overlap_050_to_075_images']} images -> {result['output_dir']}")
    if args.inspect_low_iou:
        print(f"Low-IoU inspection: {result['low_iou_candidate_pairs']} pairs / "
              f"{result['low_iou_candidate_images']} images; "
              f"{result['low_iou_priority_pairs']} priority / {result['low_iou_extended_pairs']} extended. "
              f"Open {result['output_dir'] / 'inspection' / 'index.html'}")


if __name__ == "__main__":
    main()
