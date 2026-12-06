"""Run post-training validation inference and write image-level error reports."""

import csv
import hashlib
import json
import math
import multiprocessing
import random
import re
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFont

from src.data import prepare


IMAGE_SUMMARY_FIELDS = (
    "image", "width", "height", "ground_truths", "predictions", "true_positives",
    "false_positives", "false_negatives", "misclassifications", "error_count", "overlay",
    "classes", "error_types",
)
ERROR_FIELDS = (
    "image", "error_type", "ground_truth_class_id", "ground_truth_class",
    "predicted_class_id", "predicted_class", "confidence", "iou",
    "gt_x1", "gt_y1", "gt_x2", "gt_y2", "pred_x1", "pred_y1", "pred_x2", "pred_y2",
    "localization_error", "classification_error", "prediction_subtype",
    "gt_width", "gt_height", "gt_area_px2",
)

COLORS = {
    "true_positive": (26, 160, 84),
    "false_positive": (222, 48, 48),
    "false_negative": (238, 143, 24),
    "misclassification": (153, 67, 190),
    "localization": (0, 130, 210),
    "localization_and_classification": (190, 50, 130),
}

GT_OUTCOMES = ("true_positive", "false_negative", "localization", "misclassification",
               "localization_and_classification")


def diagnose_detections(ground_truths, predictions, iou_threshold=0.5, localization_min_iou=0.1):
    """Extend standard matching with one-to-one, low-IoU diagnostic associations.

    The low-IoU associations are heuristics, not evaluation matches.
    """
    if not 0 < localization_min_iou < iou_threshold <= 1:
        raise ValueError("Require 0 < localization_min_iou < match_iou <= 1")
    standard = match_detections(ground_truths, predictions, iou_threshold)
    matches = [dict(item) for item in standard["matches"]]
    remaining_gt = set(standard["unmatched_ground_truths"])
    remaining_pred = set(standard["unmatched_predictions"])
    candidates = []
    for gi in sorted(remaining_gt):
        for pi in sorted(remaining_pred):
            overlap = box_iou(ground_truths[gi]["box"], predictions[pi]["box"])
            if overlap >= localization_min_iou:
                candidates.append((-overlap, gi, pi))
    for negative_overlap, gi, pi in sorted(candidates):
        if gi not in remaining_gt or pi not in remaining_pred:
            continue
        remaining_gt.remove(gi)
        remaining_pred.remove(pi)
        same_class = ground_truths[gi]["class_id"] == predictions[pi]["class_id"]
        matches.append({"ground_truth_index": gi, "prediction_index": pi,
                        "iou": -negative_overlap,
                        "error_type": "localization" if same_class else "localization_and_classification"})
    matched_gt = {item["ground_truth_index"] for item in matches}
    duplicates = {pi for pi in remaining_pred if any(
        box_iou(predictions[pi]["box"], ground_truths[gi]["box"]) >= iou_threshold
        for gi in matched_gt)}
    return {**standard, "matches": sorted(matches, key=lambda item: item["ground_truth_index"]),
            "unmatched_ground_truths": sorted(remaining_gt),
            "unmatched_predictions": sorted(remaining_pred),
            "duplicate_predictions": sorted(duplicates)}


def _write_diagnostic_tables(output_dir, names, class_counts, errors, image_rows, example_limit):
    """Write compact per-class rates (0..1) and detailed error tables."""
    def write(name, records, fields):
        with (output_dir / name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)

    summaries = []

    def rate(count, total):
        return round(count / total, 4) if total else ""

    for class_id in sorted(set(names) | set(class_counts)):
        counts = class_counts[class_id]
        total = counts["gt_count"]
        summaries.append({"class_id": class_id, "class_name": _class_name(class_id, names),
                          "gt_count": total,
                          "precision": rate(counts["tp"], counts["tp"] + counts["fp"]),
                          "recall_50": rate(counts["tp_50"], total),
                          "recall_75": rate(counts["tp_75"], total),
                          "miss_rate": rate(counts["false_negative"], total),
                          "wrong_class_rate": rate(counts["misclassification"], total),
                          "localization_error_rate": rate(
                              counts["localization"] + counts["localization_and_classification"], total)})
    summaries.sort(key=lambda row: (
        row["gt_count"] == 0,
        class_counts[row["class_id"]]["tp_50"] / row["gt_count"] if row["gt_count"] else 0,
        row["class_id"],
    ))
    fields = ("class_id", "class_name", "gt_count", "precision", "recall_50", "recall_75",
              "miss_rate", "wrong_class_rate", "localization_error_rate")
    write("class_error_summary.csv", summaries, fields)
    confusion = Counter((row["ground_truth_class"], row["predicted_class"]) for row in errors
                        if row["classification_error"])
    write("class_confusions.csv", [{"ground_truth_class": gt, "predicted_class": pred, "count": count}
                                   for (gt, pred), count in sorted(confusion.items())],
          ("ground_truth_class", "predicted_class", "count"))
    overlays = {row["image"]: row["overlay"] for row in image_rows}
    groups = defaultdict(dict)
    for row in errors:
        class_id = row["ground_truth_class_id"] if row["ground_truth_class_id"] != "" else row["predicted_class_id"]
        groups[class_id, row["error_type"]].setdefault(row["image"], row)
    examples = []
    for (class_id, kind), images in sorted(groups.items()):
        for image_name in sorted(images)[:example_limit]:
            examples.append({**images[image_name], "class_id": class_id,
                             "class_name": _class_name(class_id, names), "overlay": overlays[image_name]})
    write("error_examples.csv", examples, (*ERROR_FIELDS, "class_id", "class_name", "overlay"))


def box_iou(first, second):
    """Calculate IoU for two pixel-coordinate xyxy boxes."""
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def match_detections(ground_truths, predictions, iou_threshold=0.5):
    """Match same-class boxes first, then identify overlapping class mistakes.

    Each detection is a mapping containing ``class_id`` and ``box`` (xyxy).
    A wrong-class overlap is one diagnostic event, while duplicate predictions
    remain false positives.
    """
    if not 0.0 < float(iou_threshold) <= 1.0:
        raise ValueError("match_iou must be greater than 0 and at most 1")

    used_ground_truths, used_predictions = set(), set()
    matches = []

    def consume_candidates(class_agnostic):
        candidates = []
        for ground_truth_index, ground_truth in enumerate(ground_truths):
            if ground_truth_index in used_ground_truths:
                continue
            for prediction_index, prediction in enumerate(predictions):
                if prediction_index in used_predictions:
                    continue
                same_class = ground_truth["class_id"] == prediction["class_id"]
                if (class_agnostic and same_class) or (not class_agnostic and not same_class):
                    continue
                overlap = box_iou(ground_truth["box"], prediction["box"])
                if overlap >= iou_threshold:
                    candidates.append((overlap, ground_truth_index, prediction_index))
        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        for overlap, ground_truth_index, prediction_index in candidates:
            if ground_truth_index in used_ground_truths or prediction_index in used_predictions:
                continue
            used_ground_truths.add(ground_truth_index)
            used_predictions.add(prediction_index)
            ground_truth = ground_truths[ground_truth_index]
            prediction = predictions[prediction_index]
            matches.append({
                "ground_truth_index": ground_truth_index,
                "prediction_index": prediction_index,
                "iou": overlap,
                "error_type": (
                    "true_positive" if ground_truth["class_id"] == prediction["class_id"]
                    else "misclassification"
                ),
            })

    # First make the conventional class-aware matches.
    consume_candidates(class_agnostic=False)
    # Of the remaining boxes, pair spatially overlapping different classes.
    consume_candidates(class_agnostic=True)
    matches.sort(key=lambda item: (item["ground_truth_index"], item["prediction_index"]))

    return {
        "matches": matches,
        "unmatched_ground_truths": [
            index for index in range(len(ground_truths)) if index not in used_ground_truths
        ],
        "unmatched_predictions": [
            index for index in range(len(predictions)) if index not in used_predictions
        ],
        "true_positives": sum(item["error_type"] == "true_positive" for item in matches),
        "misclassifications": sum(item["error_type"] == "misclassification" for item in matches),
    }


def resolve_diagnostic_checkpoint(reference, download_root):
    """Resolve a local best.pt or download best.pt from a W&B checkpoint artifact."""
    reference = str(reference).strip()
    local_path = Path(reference).expanduser()
    if local_path.is_file():
        return local_path.resolve()
    if local_path.is_absolute() or local_path.suffix.lower() == ".pt":
        raise FileNotFoundError(f"Local checkpoint not found: {reference}")

    artifact_reference = reference.removeprefix("wandb://")
    if artifact_reference.count("/") < 2 or ":" not in artifact_reference:
        raise FileNotFoundError(
            f"Checkpoint not found: {reference}. Pass a local best.pt or "
            "a W&B checkpoint artifact URI such as entity/project/run_x_checkpoint:latest."
        )

    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError("Install wandb to download a checkpoint artifact from W&B") from exc

    try:
        directory = Path(wandb.Api().artifact(
            artifact_reference, type="model" if "_model:" in artifact_reference else "checkpoint"
        ).download(root=str(download_root)))
    except Exception as exc:
        raise RuntimeError(
            f"Could not download W&B checkpoint artifact {artifact_reference!r}; "
            "check the URI, WANDB_API_KEY, and artifact permissions."
        ) from exc

    direct = directory / "best.pt"
    if direct.is_file():
        return direct.resolve()
    candidates = sorted(path.resolve() for path in directory.rglob("best.pt"))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise ValueError(f"W&B checkpoint artifact contains no best.pt: {artifact_reference}")
    raise ValueError(
        f"W&B checkpoint artifact contains multiple best.pt files: {artifact_reference}"
    )


def _to_list(value):
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    return value


def _read_ground_truth(label_path, width, height):
    if not label_path.is_file():
        raise FileNotFoundError(f"Missing validation label file: {label_path}")
    detections = []
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"Expected five YOLO label values at {label_path}:{line_number}")
        try:
            class_id = int(fields[0])
            center_x, center_y, box_width, box_height = map(float, fields[1:])
        except ValueError as exc:
            raise ValueError(f"Invalid YOLO label at {label_path}:{line_number}") from exc
        values = (center_x, center_y, box_width, box_height)
        if class_id < 0 or not all(math.isfinite(value) for value in values):
            raise ValueError(f"Invalid YOLO label at {label_path}:{line_number}")
        if not (0 <= center_x <= 1 and 0 <= center_y <= 1 and 0 < box_width <= 1
                and 0 < box_height <= 1):
            raise ValueError(f"Out-of-range YOLO label at {label_path}:{line_number}")
        detections.append({
            "class_id": class_id,
            "box": (
                (center_x - box_width / 2) * width,
                (center_y - box_height / 2) * height,
                (center_x + box_width / 2) * width,
                (center_y + box_height / 2) * height,
            ),
        })
    return detections


def _read_predictions(result):
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    coordinates = _to_list(boxes.xyxy)
    class_ids = _to_list(boxes.cls)
    confidences = _to_list(boxes.conf)
    return [
        {"class_id": int(class_id), "box": tuple(map(float, coordinates[index])),
         "confidence": float(confidences[index])}
        for index, class_id in enumerate(class_ids)
    ]


def _class_name(class_id, names):
    return names.get(class_id, f"class_{class_id}")


def _draw_dashed_line(draw, start, end, color, width, dash_length, gap_length):
    x1, y1 = start
    x2, y2 = end
    length = abs(x2 - x1) + abs(y2 - y1)
    if length == 0:
        return
    horizontal = y1 == y2
    direction = 1 if (x2 - x1 if horizontal else y2 - y1) >= 0 else -1
    position = 0
    while position < length:
        end_position = min(position + dash_length, length)
        if horizontal:
            first = (x1 + direction * position, y1)
            last = (x1 + direction * end_position, y1)
        else:
            first = (x1, y1 + direction * position)
            last = (x1, y1 + direction * end_position)
        draw.line((first, last), fill=color, width=width)
        position += dash_length + gap_length


def _draw_box_outline(draw, box, color, width, dashed=False):
    x1, y1, x2, y2 = (round(value) for value in box)
    if not dashed:
        draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
        return
    dash_length = max(6, width * 3)
    gap_length = max(4, width * 2)
    corners = ((x1, y1), (x2, y1), (x2, y2), (x1, y2), (x1, y1))
    for start, end in zip(corners, corners[1:]):
        _draw_dashed_line(draw, start, end, color, width, dash_length, gap_length)


def _load_font(image_size):
    font_size = max(12, min(image_size) // 48)
    candidates = (
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, font_size)
        except OSError:
            continue
    return ImageFont.load_default()


def _write_overlay(image_path, ground_truths, predictions, matching, names, destination):
    status_labels = {
        "true_positive": "correct",
        "false_negative": "missed",
        "false_positive": "extra",
        "misclassification": "wrong class",
        "localization": "localization error",
        "localization_and_classification": "localization + class error",
    }
    gt_status = {}
    prediction_status = {}
    gt_iou, pred_iou = {}, {}
    for match in matching["matches"]:
        gt_iou[match["ground_truth_index"]] = match["iou"]
        pred_iou[match["prediction_index"]] = match["iou"]
        gt_status[match["ground_truth_index"]] = match["error_type"]
        prediction_status[match["prediction_index"]] = match["error_type"]
    for index in matching["unmatched_ground_truths"]:
        gt_status[index] = "false_negative"
    for index in matching["unmatched_predictions"]:
        prediction_status[index] = "false_positive"

    with Image.open(image_path) as opened:
        image = opened.convert("RGB")
    draw = ImageDraw.Draw(image)
    font = _load_font(image.size)
    line_width = max(2, min(image.size) // 250)
    for index, ground_truth in enumerate(ground_truths):
        status = gt_status[index]
        _draw_box_outline(draw, ground_truth["box"], COLORS[status], line_width)
    for index, prediction in enumerate(predictions):
        status = prediction_status[index]
        _draw_box_outline(draw, prediction["box"], COLORS[status], line_width, dashed=True)

    def box_text(box):
        return ", ".join(f"{round(value)}" for value in box)

    note_rows = [
        (None, "Legend: GT = solid box; PRED = dashed box. Box color shows the outcome."),
        (None, f"Ground truth ({len(ground_truths)})"),
    ]
    if ground_truths:
        for index, ground_truth in enumerate(ground_truths):
            status = gt_status[index]
            details = (
                f"GT #{index + 1} | {_class_name(ground_truth['class_id'], names)} | "
                f"{status_labels[status]} | box=({box_text(ground_truth['box'])})"
            )
            if index in gt_iou:
                details += f" | IoU={gt_iou[index]:.2f}"
            note_rows.append((COLORS[status], details))
    else:
        note_rows.append((None, "None"))

    note_rows.append((None, f"Predictions ({len(predictions)})"))
    if predictions:
        for index, prediction in enumerate(predictions):
            status = prediction_status[index]
            status_label = (
                "duplicate" if status == "false_positive"
                and index in matching.get("duplicate_predictions", [])
                else "extra" if status == "false_positive"
                else status_labels[status]
            )
            details = (
                f"PRED #{index + 1} | {_class_name(prediction['class_id'], names)} | "
                f"{status_label} | conf={prediction['confidence']:.2f} | "
                f"box=({box_text(prediction['box'])})"
            )
            if index in pred_iou:
                details += f" | IoU={pred_iou[index]:.2f}"
            note_rows.append((COLORS[status], details))
    else:
        note_rows.append((None, "None"))

    panel_padding = max(10, min(image.size) // 40)
    panel_width = image.width
    row_gap = max(3, panel_padding // 4)
    line_box = draw.textbbox((0, 0), "Ag", font=font)
    line_height = max(1, line_box[3] - line_box[1])
    text_left = panel_padding + max(8, line_height)
    text_width = max(1, panel_width - text_left - panel_padding)

    def wrap_text(text):
        words = text.split()
        lines = []
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if draw.textlength(candidate, font=font) <= text_width:
                current = candidate
                continue
            if current:
                lines.append(current)
            current = ""
            for character in word:
                candidate = current + character
                if current and draw.textlength(candidate, font=font) > text_width:
                    lines.append(current)
                    current = character
                else:
                    current = candidate
        if current:
            lines.append(current)
        return lines or [""]

    laid_out_rows = [(color, wrap_text(text)) for color, text in note_rows]
    panel_height = panel_padding * 2 + sum(
        len(lines) * (line_height + row_gap) + row_gap for _, lines in laid_out_rows
    )
    canvas = Image.new("RGB", (panel_width, image.height + panel_height), (248, 249, 251))
    canvas.paste(image, (0, 0))
    panel_draw = ImageDraw.Draw(canvas)
    panel_draw.line(
        (0, image.height, panel_width, image.height), fill=(180, 185, 192), width=2
    )
    y = image.height + panel_padding
    for color, lines in laid_out_rows:
        if color is not None:
            panel_draw.rectangle(
                (panel_padding, y + 2, panel_padding + max(6, line_height // 2),
                 y + max(8, line_height - 2)), fill=color
            )
        for line in lines:
            panel_draw.text((text_left, y), line, fill=(30, 34, 40), font=font)
            y += line_height + row_gap
        y += row_gap
    canvas.save(destination, format="JPEG", quality=92)


def _error_record(image_name, error_type, ground_truth=None, prediction=None, iou=None, names=None):
    names = names or {}
    record = {
        "image": image_name,
        "error_type": error_type,
        "localization_error": error_type in {"localization", "localization_and_classification"},
        "classification_error": error_type in {"misclassification", "localization_and_classification"},
        "prediction_subtype": "",
        "gt_width": "", "gt_height": "", "gt_area_px2": "",
        "ground_truth_class_id": "",
        "ground_truth_class": "",
        "predicted_class_id": "",
        "predicted_class": "",
        "confidence": "",
        "iou": "" if iou is None else round(iou, 6),
        "gt_x1": "", "gt_y1": "", "gt_x2": "", "gt_y2": "",
        "pred_x1": "", "pred_y1": "", "pred_x2": "", "pred_y2": "",
    }
    if ground_truth is not None:
        x1, y1, x2, y2 = ground_truth["box"]
        record.update(gt_width=round(x2-x1, 2), gt_height=round(y2-y1, 2),
                      gt_area_px2=round((x2-x1)*(y2-y1), 2))
        record["ground_truth_class_id"] = ground_truth["class_id"]
        record["ground_truth_class"] = _class_name(ground_truth["class_id"], names)
        for key, value in zip(("gt_x1", "gt_y1", "gt_x2", "gt_y2"), ground_truth["box"]):
            record[key] = round(value, 2)
    if prediction is not None:
        record["predicted_class_id"] = prediction["class_id"]
        record["predicted_class"] = _class_name(prediction["class_id"], names)
        record["confidence"] = round(prediction["confidence"], 6)
        for key, value in zip(("pred_x1", "pred_y1", "pred_x2", "pred_y2"), prediction["box"]):
            record[key] = round(value, 2)
    return record


def _error_records(image_name, ground_truths, predictions, matching, names):
    records = []
    for match in matching["matches"]:
        if match["error_type"] != "true_positive":
            records.append(_error_record(
                image_name, match["error_type"],
                ground_truths[match["ground_truth_index"]],
                predictions[match["prediction_index"]], match["iou"], names,
            ))
    for index in matching["unmatched_predictions"]:
        records.append(_error_record(
            image_name, "false_positive", prediction=predictions[index], names=names,
        ))
        records[-1]["prediction_subtype"] = (
            "duplicate" if index in matching.get("duplicate_predictions", []) else "other")
    for index in matching["unmatched_ground_truths"]:
        records.append(_error_record(
            image_name, "false_negative", ground_truth=ground_truths[index], names=names,
        ))
    return records


def _load_dataset(data_yaml):
    data_yaml = Path(data_yaml)
    config = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    dataset_root = Path(config.get("path") or data_yaml.parent)
    if not dataset_root.is_absolute():
        dataset_root = (data_yaml.parent / dataset_root).resolve()
    validation = config["val"]
    if isinstance(validation, list):
        raise ValueError("Diagnostic mode expects one validation image directory")
    val_path = Path(validation)
    if not val_path.is_absolute():
        val_path = dataset_root / val_path
    if val_path.is_dir():
        image_paths = sorted(
            (path for path in val_path.iterdir()
             if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}),
            key=lambda path: path.name.casefold(),
        )
    elif val_path.is_file():
        image_paths = []
        for item in val_path.read_text(encoding="utf-8").splitlines():
            if item.strip():
                path = Path(item.strip())
                image_paths.append(path if path.is_absolute() else dataset_root / path)
    else:
        raise FileNotFoundError(f"Validation image path does not exist: {val_path}")
    if not image_paths:
        raise ValueError(f"No validation images found at {val_path}")

    names_config = config["names"]
    if isinstance(names_config, list):
        names = {index: str(value) for index, value in enumerate(names_config)}
    elif isinstance(names_config, dict):
        names = {int(key): str(value) for key, value in names_config.items()}
    else:
        raise ValueError("data.yaml names must be a list or class-ID mapping")
    label_dir = data_yaml.parent / "labels" / "val"
    return image_paths, label_dir, names


def _new_output_dir(output_root, checkpoint_reference):
    tail = checkpoint_reference.rsplit("/", 1)[-1].split(":", 1)[0]
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", tail).strip("._-") or "model"
    slug = slug[-60:]
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output_dir = output_root / "diagnostics" / f"{slug}-{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "images").mkdir()
    return output_dir


def run_diagnostics(cfg):
    from omegaconf import OmegaConf
    if OmegaConf.is_config(cfg) and (cfg.analysis.checkpoint or cfg.analysis.run_dir):
        from src.analysis import analysis_manifest_path, analysis_stage, prepare_analysis, read_json, resolve_analysis, write_json
        cfg, root, checkpoint, expected = resolve_analysis(cfg, "diagnostic")
        with analysis_stage(root, "diagnostics", cfg) as output:
            data_yaml = prepare_analysis(cfg, expected)
            cfg.diagnostic.checkpoint = str(checkpoint)
            if cfg.model.backend == "yolo":
                from ultralytics import settings
                settings.update({"wandb": False})
            _run_diagnostics(cfg, data_yaml, output, checkpoint)
            report = read_json(output / "report.json")
            source = read_json(analysis_manifest_path(root, cfg))
            report.update({key: source[key] for key in ("run_name", "artifact_uri", "checkpoint_sha256")})
            write_json(output / "report.json", report)
        return output
    return _run_diagnostics(cfg)


def _diagnostic_device_ids(value):
    """Normalize diagnostic.device into GPU IDs or a single CPU device."""
    from omegaconf import OmegaConf
    if OmegaConf.is_list(value):
        raw = OmegaConf.to_container(value, resolve=True)
    elif isinstance(value, (list, tuple)):
        raw = list(value)
    else:
        text = str(value).strip()
        if text.lower() in {"cpu", "mps"}:
            return [text.lower()]
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1]
        raw = text.split(",")
    devices = []
    for item in raw:
        device = str(item).strip().lower()
        if device.startswith("cuda:"):
            device = device.split(":", 1)[1]
        if not device.isdigit():
            raise ValueError("Multi-GPU diagnostics require diagnostic.device as GPU IDs, e.g. [0,1]")
        if device not in devices:
            devices.append(device)
    if not devices:
        raise ValueError("diagnostic.device must select at least one GPU")
    return devices


def _diagnostic_prediction_worker(checkpoint, image_paths, output_path, device, batch_size,
                                  imgsz, confidence, nms_iou, max_detections, amp, tile):
    """Predict one diagnostic image shard and return CPU-only boxes."""
    from ultralytics import YOLO, settings

    settings.update({"wandb": False})
    model = YOLO(checkpoint)
    results = model.predict(
        source=image_paths, stream=True, save=False, verbose=False,
        conf=float(confidence), iou=float(nms_iou), max_det=int(max_detections),
        batch=int(batch_size), half=bool(amp), imgsz=int(imgsz), tile=tile,
        device=int(device), workers=0,
    )
    rows = []
    for image_path, result in zip(image_paths, results, strict=True):
        rows.append({"image": str(Path(image_path).resolve()), "predictions": _read_predictions(result)})
    Path(output_path).write_text(json.dumps(rows), encoding="utf-8")


def _predict_diagnostic_shards(checkpoint, image_paths, cfg, devices):
    """Run inference on all selected GPUs, then merge image predictions on CPU."""
    total_batch = int(cfg.diagnostic.batch_size)
    batch_per_gpu = max(1, math.ceil(total_batch / len(devices)))
    shards = [image_paths[index::len(devices)] for index in range(len(devices))]
    predictions_by_image = {}
    with tempfile.TemporaryDirectory(prefix="traffic-sign-diagnostic-multi-gpu-") as temporary:
        context = multiprocessing.get_context("spawn")
        processes = []
        for device, shard in zip(devices, shards, strict=True):
            if not shard:
                continue
            output_path = str(Path(temporary) / f"predictions-gpu-{device}.json")
            process = context.Process(
                target=_diagnostic_prediction_worker,
                args=(str(checkpoint), [str(path.resolve()) for path in shard], output_path,
                      device, batch_per_gpu,
                      int(getattr(cfg.diagnostic, "imgsz", cfg.model.imgsz)),
                      float(cfg.diagnostic.conf), float(cfg.diagnostic.nms_iou),
                      int(cfg.diagnostic.max_detections), bool(cfg.diagnostic.amp),
                      cfg.diagnostic.tile),
                name=f"diagnostic-gpu-{device}",
            )
            process.start()
            processes.append((device, process, output_path))

        try:
            for _, process, _ in processes:
                process.join()
        finally:
            for _, process, _ in processes:
                if process.is_alive():
                    process.terminate()
                process.join()
        failed = [(device, process.exitcode) for device, process, _ in processes if process.exitcode]
        if failed:
            details = ", ".join(f"GPU {device}: exit code {code}" for device, code in failed)
            raise RuntimeError(f"Multi-GPU diagnostic worker failed ({details}); see worker traceback above")

        for _, _, output_path in processes:
            for row in json.loads(Path(output_path).read_text(encoding="utf-8")):
                predictions_by_image[row["image"]] = row["predictions"]

    if len(predictions_by_image) != len(image_paths):
        raise RuntimeError(
            f"Received {len(predictions_by_image)} predictions for {len(image_paths)} diagnostic images"
        )
    return predictions_by_image


def _run_diagnostics(cfg, prepared_yaml=None, destination=None, checkpoint=None):
    """Run predictions over the prepared validation split and write a report."""
    reference = cfg.diagnostic.checkpoint
    if not reference:
        raise ValueError(
            "Set diagnostic.checkpoint to a local best.pt or a W&B checkpoint artifact URI."
        )
    confidence = float(cfg.diagnostic.conf)
    match_iou = float(cfg.diagnostic.match_iou)
    localization_min_iou = float(getattr(cfg.diagnostic, "localization_min_iou", 0.1))
    example_limit = int(getattr(cfg.diagnostic, "examples_per_error", 5))
    if not 0 < localization_min_iou < match_iou <= 1:
        raise ValueError("Require 0 < diagnostic.localization_min_iou < diagnostic.match_iou <= 1")
    if example_limit < 0:
        raise ValueError("diagnostic.examples_per_error must be nonnegative")
    devices = _diagnostic_device_ids(cfg.diagnostic.device)
    use_half = bool(cfg.diagnostic.amp) and devices[0] not in {"cpu", "mps"}
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("diagnostic.conf must be between 0 and 1")
    if not 0.0 < match_iou <= 1.0:
        raise ValueError("diagnostic.match_iou must be greater than 0 and at most 1")

    from src.data import preparation_options
    data_yaml = prepared_yaml or prepare(
        cfg.data.root, cfg.data.prepared_dir, cfg.seed, cfg.data.val_fraction,
        **preparation_options(cfg.data)
    )
    image_paths, label_dir, names = _load_dataset(data_yaml)
    split_manifest_path = Path(data_yaml).parent / "split.json"
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    split_ids = split_manifest.get("splits", {}).get("val", [])
    split_hash = hashlib.sha256(
        json.dumps(split_ids, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    preparation = split_manifest.get("preparation", {})
    from types import SimpleNamespace
    inference = SimpleNamespace(
        nms_iou=float(getattr(cfg.diagnostic, "nms_iou", 0.7)),
        max_detections=int(getattr(cfg.diagnostic, "max_detections", 300)),
    )
    correct_remaining = int(getattr(cfg.diagnostic, "correct_samples", 30))
    if correct_remaining < 0:
        raise ValueError("diagnostic.correct_samples must be nonnegative")
    random.Random(cfg.seed).shuffle(image_paths)

    if cfg.model.backend == "fasterrcnn" and len(devices) > 1:
        raise ValueError("Faster R-CNN diagnostics currently supports one device")
    if cfg.model.backend not in {"yolo", "fasterrcnn"}:
        raise ValueError(f"Unsupported diagnostic backend: {cfg.model.backend}")
    if cfg.model.backend == "yolo":
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Install the pinned dependencies from requirements.txt to run diagnostics") from exc

    output_root = Path(cfg.output_dir).expanduser().resolve()
    with tempfile.TemporaryDirectory(prefix="traffic-sign-diagnose-") as temporary:
        checkpoint_path = checkpoint or resolve_diagnostic_checkpoint(reference, temporary)
        if cfg.model.backend == "fasterrcnn":
            from src.fasterrcnn_analysis import collect_validation_predictions
            records, _, _, _ = collect_validation_predictions(
                cfg,
                checkpoint_path,
                cfg.diagnostic,
                score_threshold=confidence,
                nms_iou=float(inference.nms_iou),
                max_detections=int(inference.max_detections),
            )
            predictions_by_image = {record["image"]: record["predictions"] for record in records}
            prediction_items = ((path, predictions_by_image.get(path.name, [])) for path in image_paths)
        elif len(devices) > 1:
            predictions_by_image = _predict_diagnostic_shards(checkpoint_path, image_paths, cfg, devices)
            prediction_items = ((path, predictions_by_image[str(path.resolve())]) for path in image_paths)
        else:
            model = YOLO(str(checkpoint_path))
            device = devices[0]
            prediction_stream = model.predict(
                source=[str(path) for path in image_paths],
                stream=True,
                save=False,
                verbose=False,
                conf=confidence,
                iou=float(inference.nms_iou),
                max_det=int(inference.max_detections),
                batch=int(cfg.diagnostic.batch_size),
                half=use_half,
                imgsz=int(getattr(cfg.diagnostic, "imgsz", cfg.model.imgsz)),
                tile=cfg.diagnostic.tile,
                device=int(device) if device.isdigit() else device,
            )
            prediction_items = ((path, _read_predictions(result)) for path, result in
                                zip(image_paths, prediction_stream, strict=True))
        output_dir = destination or _new_output_dir(output_root, str(reference))
        (output_dir / "images").mkdir(exist_ok=True)
        image_summary_path = output_dir / "image_summary.csv"
        errors_path = output_dir / "errors.csv"
        class_counts = defaultdict(Counter)
        all_errors, image_rows = [], []
        totals = {
            "images": 0, "ground_truths": 0, "predictions": 0, "true_positives": 0,
            "false_positives": 0, "false_negatives": 0, "misclassifications": 0,
            "error_events": 0,
        }
        print(
            f"Diagnosing {len(image_paths)} validation images with confidence={confidence} "
            f"and match_iou={match_iou}."
        )

        with image_summary_path.open("w", newline="", encoding="utf-8-sig") as summary_stream, \
                errors_path.open("w", newline="", encoding="utf-8-sig") as errors_stream:
            summary_writer = csv.DictWriter(summary_stream, fieldnames=IMAGE_SUMMARY_FIELDS)
            errors_writer = csv.DictWriter(errors_stream, fieldnames=ERROR_FIELDS)
            summary_writer.writeheader()
            errors_writer.writeheader()

            processed = 0
            for image_path, predictions in prediction_items:
                with Image.open(image_path) as opened:
                    width, height = opened.size
                ground_truths = _read_ground_truth(
                    label_dir / f"{image_path.stem}.txt", width, height
                )
                matching = match_detections(ground_truths, predictions, match_iou)
                threshold_matches = {match_iou: matching}
                for threshold, key in ((0.5, "tp_50"), (0.75, "tp_75")):
                    if threshold not in threshold_matches:
                        threshold_matches[threshold] = match_detections(ground_truths, predictions, threshold)
                    for item in threshold_matches[threshold]["matches"]:
                        if item["error_type"] == "true_positive":
                            class_id = ground_truths[item["ground_truth_index"]]["class_id"]
                            class_counts[class_id][key] += 1
                diagnostic_matching = diagnose_detections(ground_truths, predictions, match_iou, localization_min_iou)
                for gt in ground_truths:
                    class_counts[gt["class_id"]]["gt_count"] += 1
                for item in diagnostic_matching["matches"]:
                    class_counts[ground_truths[item["ground_truth_index"]]["class_id"]][item["error_type"]] += 1
                for gi in diagnostic_matching["unmatched_ground_truths"]:
                    class_counts[ground_truths[gi]["class_id"]]["false_negative"] += 1
                for pi in diagnostic_matching["unmatched_predictions"]:
                    counts = class_counts[predictions[pi]["class_id"]]
                    counts["extra_predictions"] += 1
                    counts["duplicate_predictions"] += int(pi in diagnostic_matching["duplicate_predictions"])
                for item in matching["matches"]:
                    actual = ground_truths[item["ground_truth_index"]]["class_id"]
                    predicted = predictions[item["prediction_index"]]["class_id"]
                    if item["error_type"] == "true_positive":
                        class_counts[actual]["tp"] += 1
                    else:
                        class_counts[actual]["fn"] += 1
                        class_counts[predicted]["fp"] += 1
                for gi in matching["unmatched_ground_truths"]:
                    class_counts[ground_truths[gi]["class_id"]]["fn"] += 1
                for pi in matching["unmatched_predictions"]:
                    class_counts[predictions[pi]["class_id"]]["fp"] += 1
                records = _error_records(
                    image_path.name, ground_truths, predictions, diagnostic_matching, names
                )
                error_count = len(records)
                overlay = ""
                if error_count or correct_remaining:
                    overlay_path = output_dir / "images" / f"{image_path.stem}.jpg"
                    _write_overlay(
                        image_path, ground_truths, predictions, diagnostic_matching, names, overlay_path
                    )
                    overlay = (Path("images") / overlay_path.name).as_posix()
                    if not error_count:
                        correct_remaining -= 1

                image_row = {
                    "image": image_path.name,
                    "width": width,
                    "height": height,
                    "ground_truths": len(ground_truths),
                    "predictions": len(predictions),
                    "true_positives": matching["true_positives"],
                    "false_positives": len(predictions) - matching["true_positives"],
                    "false_negatives": len(ground_truths) - matching["true_positives"],
                    "misclassifications": matching["misclassifications"],
                    "error_count": error_count,
                    "overlay": overlay,
                    "classes": "|".join(sorted({_class_name(item["class_id"], names) for item in ground_truths + predictions})),
                    "error_types": "|".join(sorted({item["error_type"] for item in records})),
                }
                summary_writer.writerow(image_row)
                image_rows.append(image_row)
                all_errors.extend(records)
                errors_writer.writerows(records)
                processed += 1
                totals["images"] += 1
                totals["ground_truths"] += len(ground_truths)
                totals["predictions"] += len(predictions)
                totals["true_positives"] += matching["true_positives"]
                totals["false_positives"] += len(predictions) - matching["true_positives"]
                totals["false_negatives"] += len(ground_truths) - matching["true_positives"]
                totals["misclassifications"] += matching["misclassifications"]
                totals["error_events"] += error_count
                if processed == 1 or processed % 100 == 0 or processed == len(image_paths):
                    print(f"Processed {processed}/{len(image_paths)} validation images.")
            if processed != len(image_paths):
                raise RuntimeError(
                    f"Model returned {processed} predictions for {len(image_paths)} validation images"
                )

        _write_diagnostic_tables(output_dir, names, class_counts, all_errors, image_rows, example_limit)
        report = {
            "backend": cfg.model.backend,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "checkpoint": str(reference),
            "validation_images": len(image_paths),
            "confidence_threshold": confidence,
            "matching_iou_threshold": match_iou,
            "localization_min_iou": localization_min_iou,
            "examples_per_error": example_limit,
            "schema_version": 2,
            "nms_iou_threshold": float(inference.nms_iou),
            "max_detections": int(inference.max_detections),
            "device": ",".join(devices),
            "half_precision": use_half if cfg.model.backend == "yolo" else False,
            "amp_autocast": use_half if cfg.model.backend == "fasterrcnn" else False,
            "imgsz": (
                int(getattr(getattr(cfg.model, "tiling", None), "tile_size", 640))
                if cfg.model.backend == "fasterrcnn"
                and (bool(cfg.diagnostic.tile) or bool(getattr(getattr(cfg.model, "tiling", None), "enabled", False)))
                else int(getattr(cfg.diagnostic, "imgsz", cfg.model.imgsz))
            ),
            "tile": (
                cfg.diagnostic.tile
                if cfg.model.backend == "yolo"
                else bool(cfg.diagnostic.tile) or bool(getattr(getattr(cfg.model, "tiling", None), "enabled", False))
            ),
            "class_names": {str(key): value for key, value in names.items()},
            "data_csv_sha256": preparation.get("csv_sha256"),
            "effective_csv_sha256": preparation.get("effective_csv_sha256"),
            "annotation_cleaning_policy": preparation.get("cleaning_policy"),
            "same_class_merge_iou": preparation.get("same_class_merge_iou"),
            "annotation_corrections_policy": preparation.get("annotation_corrections_policy"),
            "annotation_corrections_sha256": preparation.get("annotation_corrections_sha256"),
            "split_seed": preparation.get("seed"),
            "validation_split_sha256": split_hash,
            "totals": totals,
            "error_count_definition": (
                "GT outcomes are mutually exclusive diagnostic events. Low-IoU associations are heuristic. "
                "FP/FN are standard class-aware counts: a localization or class error contributes "
                "one FP and one FN. Missed means no association at the configured confidence; "
                "these counts are not mAP."
            ),
            "output_dir": str(output_dir),
        }
        (output_dir / "report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    print(f"Diagnostic report: {output_dir}")
    print(
        "Errors: "
        f"{totals['false_positives']} FP, {totals['false_negatives']} FN, "
        f"{totals['misclassifications']} class mismatches across {totals['images']} images."
    )
    return output_dir
