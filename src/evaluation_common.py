"""Shared CPU metrics, ground truth and streamed detection inference for analysis stages."""

import ast
import csv
import json
import math
import multiprocessing
import tempfile
from collections import Counter
from pathlib import Path

from src.diagnostics import _load_dataset, _read_ground_truth, _read_predictions, match_detections


def validate_inference_config(inference_cfg):
    """Validate inference controls without requiring any size-specific settings."""
    for key in ('score_threshold', 'nms_iou'):
        if not 0 <= float(inference_cfg[key]) <= 1:
            raise ValueError(f'inference.{key} must be in [0, 1]')
    value = float(inference_cfg['max_detections'])
    if not math.isfinite(value) or value < 1 or not value.is_integer():
        raise ValueError('inference.max_detections must be a positive integer')


def precision_recall(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def collect_predictions(model, data_yaml, cfg, confidence, nms_iou, section, max_detections=None):
    """Keep only CPU lists; never retain Results or CUDA tensors between images."""
    images, labels, names = _load_dataset(data_yaml, split=str(getattr(section, "split", "val")))
    device = _device_ids(section.device)[0]
    predict_kwargs = {}
    if getattr(cfg.model, "backend", "yolo") == "fasterrcnn" and section.tile is not False:
        tiling_cfg = getattr(cfg.model, "tiling", None)
        if tiling_cfg is not None and getattr(tiling_cfg, "overlap", None) is not None:
            predict_kwargs["tile_overlap"] = float(tiling_cfg.overlap)
    predictions = model.predict(
        source=[str(path) for path in images], stream=True, save=False, verbose=False,
        imgsz=int(getattr(section, "imgsz", cfg.model.imgsz)), conf=float(confidence), iou=float(nms_iou),
        max_det=int(max_detections if max_detections is not None else cfg.evaluation.inference.max_detections),
        batch=int(section.batch_size),
        device=int(device) if device.isdigit() else device,
        half=bool(section.amp) and device != "cpu",
        tile=section.tile, workers=int(getattr(section, "workers", 0)),
        **predict_kwargs,
    )
    records = []
    for path, result in zip(images, predictions, strict=True):
        height, width = result.orig_shape
        records.append({"image": path.name, "image_path": str(path.resolve()),
                        "ground_truths": _read_ground_truth(labels / f"{path.stem}.txt", width, height),
                        "predictions": _read_predictions(result)})
    return records, names


def _device_ids(value):
    """Normalize evaluation.device into Ultralytics device IDs."""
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
            raise ValueError("Multi-GPU evaluation requires evaluation.device as GPU IDs, e.g. [0,1]")
        if device not in devices:
            devices.append(device)
    if not devices:
        raise ValueError("evaluation.device must select at least one GPU")
    return devices


def _multi_gpu_prediction_worker(checkpoint, image_paths, output_path, device, batch_size,
                                 imgsz, confidence, nms_iou, max_detections, amp, tile, backend="yolo",
                                 anchor_sizes=None, tile_overlap=0.2):
    """Predict one image shard on one GPU and save CPU predictions to JSON."""
    from src.diagnostics import _read_predictions
    from src.inference import load_model
    model = load_model(checkpoint, backend, anchor_sizes=anchor_sizes) if anchor_sizes is not None else load_model(checkpoint, backend)
    predict_kwargs = {"tile_overlap": float(tile_overlap)} if backend == "fasterrcnn" and tile is not False else {}
    results = model.predict(
        source=image_paths, stream=True, save=False, verbose=False,
        imgsz=int(imgsz), conf=float(confidence), iou=float(nms_iou),
        max_det=int(max_detections), batch=int(batch_size), device=int(device),
        half=bool(amp), tile=tile, workers=0, **predict_kwargs,
    )
    rows = []
    for image_path, result in zip(image_paths, results, strict=True):
        rows.append({"image": str(Path(image_path).resolve()), "predictions": _read_predictions(result)})
    Path(output_path).write_text(json.dumps(rows), encoding="utf-8")


def collect_predictions_multi_gpu(checkpoint, data_yaml, cfg, confidence, nms_iou, section,
                                  max_detections=None):
    """Shard validation images across selected GPUs, then merge predictions on CPU."""
    images, labels, names = _load_dataset(data_yaml, split=str(getattr(section, "split", "val")))
    devices = _device_ids(section.device)
    shards = [images[index::len(devices)] for index in range(len(devices))]
    batch_size = max(1, math.ceil(int(section.batch_size) / len(devices)))
    max_detections = int(max_detections if max_detections is not None
                         else cfg.evaluation.inference.max_detections)
    predictions_by_image = {}

    with tempfile.TemporaryDirectory(prefix="traffic-sign-multi-gpu-") as temporary:
        context = multiprocessing.get_context("spawn")
        processes = []
        for index, (device, shard) in enumerate(zip(devices, shards, strict=True)):
            if not shard:
                continue
            output_path = str(Path(temporary) / f"predictions-gpu-{device}.json")
            anchor_sizes = getattr(cfg.model, "anchor_sizes", None)
            backend = getattr(cfg.model, "backend", "yolo")
            extra_args = (list(anchor_sizes), float(getattr(getattr(cfg.model, "tiling", None), "overlap", 0.2))) if (
                anchor_sizes is not None or (backend == "fasterrcnn" and section.tile is not False)
            ) else ()
            process = context.Process(
                target=_multi_gpu_prediction_worker,
                args=(str(checkpoint), [str(path.resolve()) for path in shard], output_path,
                      device, batch_size, int(getattr(section, "imgsz", cfg.model.imgsz)),
                      confidence, nms_iou, max_detections,
                      bool(section.amp) and str(device) != "cpu", section.tile, backend,
                      *extra_args),
                name=f"evaluate-gpu-{device}",
            )
            process.start()
            processes.append((device, process, output_path))

        for _, process, _ in processes:
            process.join()
        failed = [(device, process.exitcode) for device, process, _ in processes if process.exitcode]
        if failed:
            details = ", ".join(f"GPU {device}: exit code {code}" for device, code in failed)
            raise RuntimeError(f"Multi-GPU prediction worker failed ({details}); see worker traceback above")

        for _, _, output_path in processes:
            for row in json.loads(Path(output_path).read_text(encoding="utf-8")):
                predictions_by_image[row["image"]] = row["predictions"]

    records = []
    for path in images:
        key = str(path.resolve())
        if key not in predictions_by_image:
            raise RuntimeError(f"No prediction returned for validation image {path}")
        height, width = _image_size(path)
        records.append({"image": path.name, "image_path": str(path.resolve()),
                        "ground_truths": _read_ground_truth(labels / f"{path.stem}.txt", width, height),
                        "predictions": predictions_by_image[key]})
    return records, names


def _image_size(path):
    from PIL import Image
    with Image.open(path) as image:
        return image.height, image.width


def operating_metrics(records, names, confidence, match_iou, cutoffs):
    """Class-aware TP matching; a class mistake contributes one FP and one FN."""
    names = dict(sorted(names.items()))
    indices = {class_id: index for index, class_id in enumerate(names)}
    background = len(names)
    matrix = [[0] * (background + 1) for _ in range(background + 1)]
    counts = {key: Counter() for key in names}
    boundaries = [0] + sorted(map(int, cutoffs))
    size_rows = [{"area_min_px2": lower, "area_max_px2_exclusive": upper,
                  "gt_count": 0, "tp": 0} for lower, upper in zip(boundaries, boundaries[1:] + [None])]
    gt_matches = []
    for record in records:
        gt = record["ground_truths"]
        pred = [item for item in record["predictions"] if item["confidence"] >= confidence]
        matching = match_detections(gt, pred, match_iou)
        correct = {item["ground_truth_index"] for item in matching["matches"] if item["error_type"] == "true_positive"}
        for item in matching["matches"]:
            actual = gt[item["ground_truth_index"]]["class_id"]
            predicted = pred[item["prediction_index"]]["class_id"]
            matrix[indices[actual]][indices[predicted]] += 1
            if actual == predicted:
                counts[actual]["tp"] += 1
            else:
                counts[actual]["fn"] += 1
                counts[predicted]["fp"] += 1
        for index in matching["unmatched_ground_truths"]:
            actual = gt[index]["class_id"]
            counts[actual]["fn"] += 1
            matrix[indices[actual]][background] += 1
        for index in matching["unmatched_predictions"]:
            predicted = pred[index]["class_id"]
            counts[predicted]["fp"] += 1
            matrix[background][indices[predicted]] += 1
        for index, target in enumerate(gt):
            x1, y1, x2, y2 = target["box"]
            area = (x2 - x1) * (y2 - y1)
            detected = index in correct
            counts[target["class_id"]]["gt_count"] += 1
            gt_matches.append({"image": record["image"], "class_id": target["class_id"],
                               "area_px2": area, "detected": detected})
            for row in size_rows:
                if area >= row["area_min_px2"] and (row["area_max_px2_exclusive"] is None or area < row["area_max_px2_exclusive"]):
                    row["gt_count"] += 1
                    row["tp"] += int(detected)
                    break
    per_class = [{"class_id": key, "class_name": name, "gt_count": counts[key]["gt_count"],
                  **precision_recall(counts[key]["tp"], counts[key]["fp"], counts[key]["fn"])} for key, name in names.items()]
    for row in size_rows:
        row["recall"] = row["tp"] / row["gt_count"] if row["gt_count"] else None
    totals = precision_recall(*(sum(row[key] for row in per_class) for key in ("tp", "fp", "fn")))
    return totals, per_class, matrix, size_rows, gt_matches


def _mean_valid(values):
    values = [float(value) for value in values if math.isfinite(float(value)) and float(value) >= 0]
    return sum(values) / len(values) if values else None


def _precision_metrics(precision, iou_thresholds):
    """Average COCO precision tensor over recall, classes, and valid IoUs."""
    thresholds = [float(value) for value in iou_thresholds]
    iou_index = min(range(len(thresholds)), key=lambda index: abs(thresholds[index] - 0.5))
    if hasattr(precision, "shape"):
        tensor_shape = precision.shape
    else:
        dimensions = []
        current = precision
        while isinstance(current, (list, tuple)):
            dimensions.append(len(current))
            current = current[0]
        tensor_shape = dimensions
    max_det_index = tensor_shape[-1] - 1
    area_index = 0
    ap50_values = []
    ap_values = []
    for threshold_index in range(tensor_shape[0]):
        for recall_index in range(tensor_shape[1]):
            for class_index in range(tensor_shape[2]):
                value = precision[threshold_index][recall_index][class_index][area_index][max_det_index]
                if float(value) >= 0:
                    ap_values.append(float(value))
                    if threshold_index == iou_index:
                        ap50_values.append(float(value))
    return _mean_valid(ap50_values), _mean_valid(ap_values)


def _load_validation_ground_truth(data_root, prepared_dir, subset="val"):
    from src.data import prepared_annotation_csv, resolve_data_root
    data_root = resolve_data_root(data_root)
    prepared_dir = Path(prepared_dir).expanduser().resolve()
    split_path = prepared_dir / "split.json"
    if not split_path.is_file():
        raise FileNotFoundError(f"Prepared split manifest not found: {split_path}")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    source = prepared_annotation_csv(data_root, prepared_dir)
    if not source.is_file():
        raise FileNotFoundError(f"Annotation CSV not found: {source}")
    if subset not in ("val", "test") or not split["splits"].get(subset):
        raise ValueError(f"Dataset has no requested evaluation split: {subset}")
    val_ids = {int(value) for value in split["splits"][subset]}

    image_map = {}
    annotation_map = {}
    category_names = {}
    seen = set()
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for line_number, row in enumerate(csv.DictReader(stream), 2):
            image_id = int(row["image_id"])
            if image_id not in val_ids:
                continue
            try:
                category_id = int(row["category_id"]) - 1
                bbox = tuple(map(float, ast.literal_eval(row["bbox"])))
                if len(bbox) != 4 or not all(math.isfinite(value) for value in bbox):
                    raise ValueError("bbox must have four finite coordinates")
                x, y, width, height = bbox
                if x < 0 or y < 0 or width <= 0 or height <= 0:
                    raise ValueError("bbox coordinates and dimensions are invalid")
                image = {
                    "id": image_id,
                    "file_name": row["file_name"],
                    "width": int(row["width"]),
                    "height": int(row["height"]),
                }
                if image_id in image_map and image_map[image_id] != image:
                    raise ValueError(f"Inconsistent image metadata for image_id={image_id}")
                image_map[image_id] = image
                category_names[category_id] = row["supercategory"]
                key = (image_id, category_id, bbox)
                if key in seen:
                    continue
                seen.add(key)
                annotation_map.setdefault(image_id, []).append({
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": [x, y, width, height],
                    "area": width * height,
                    "iscrowd": 0,
                })
            except (KeyError, TypeError, ValueError, SyntaxError) as error:
                raise ValueError(f"{source}, row {line_number}: {error}") from error

    missing = val_ids - set(image_map)
    if missing:
        raise ValueError(f"Validation split contains images without labeled annotations: {sorted(missing)[:10]}")
    images = [image_map[image_id] for image_id in sorted(image_map)]
    annotations = []
    for image_id in sorted(annotation_map):
        for annotation in annotation_map[image_id]:
            annotation["id"] = len(annotations) + 1
            annotations.append(annotation)
    categories = [{"id": category_id, "name": name}
                  for category_id, name in sorted(category_names.items())]
    dataset = {"images": images, "annotations": annotations, "categories": categories}
    return dataset, image_map


def _coco_evaluator(dataset, predictions):
    """Compute COCO metrics once, retaining the precision tensor for reports."""
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as error:
        raise RuntimeError("pycocotools is required for validation evaluation") from error
    coco_gt = COCO()
    coco_gt.dataset = dataset
    coco_gt.createIndex()
    if predictions:
        coco_dt = coco_gt.loadRes(predictions)
    else:
        coco_dt = COCO()
        coco_dt.dataset = {"images": dataset["images"], "categories": dataset["categories"], "annotations": []}
        coco_dt.createIndex()
    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.params.imgIds = [image["id"] for image in dataset["images"]]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return evaluator


def evaluate_coco_predictions(dataset, predictions):
    """Return common COCO AP50 and AP50:95 in original coordinates."""
    evaluator = _coco_evaluator(dataset, predictions)
    return float(evaluator.stats[1]), float(evaluator.stats[0])


def save_coco_metrics(dataset, predictions, names, output):
    """Export per-class AP and IoU=.50 PR without claiming Ultralytics metrics."""
    from src.analysis import write_csv
    evaluator = _coco_evaluator(dataset, predictions)
    precision = evaluator.eval["precision"]
    categories = list(evaluator.params.catIds)
    iou_index = min(range(len(evaluator.params.iouThrs)),
                    key=lambda index: abs(float(evaluator.params.iouThrs[index]) - 0.5))
    rows, curves = [], []
    for class_id, name in sorted(names.items()):
        ap50, ap95 = None, None
        if class_id in categories:
            index = categories.index(class_id)
            ap50 = _mean_valid(precision[iou_index, :, index, 0, -1])
            ap95 = _mean_valid(precision[:, :, index, 0, -1].reshape(-1))
            for recall, value in zip(evaluator.params.recThrs, precision[iou_index, :, index, 0, -1], strict=True):
                if value >= 0:
                    curves.append({"curve": "COCO PR IoU=0.50", "class_name": name,
                                   "x": float(recall), "y": float(value),
                                   "x_label": "Recall", "y_label": "Precision"})
        rows.append({"class_id": class_id, "class_name": name, "ap50": ap50, "ap50_95": ap95})
    write_csv(output / "class_ap.csv", rows)
    write_csv(output / "native_curves.csv", curves,
              ["curve", "class_name", "x", "y", "x_label", "y_label"])
    return float(evaluator.stats[1]), float(evaluator.stats[0])


def coco_predictions_from_records(dataset, records, confidence=0.001):
    """Convert original-coordinate CPU predictions without filtering image/GT sizes."""
    image_ids = {row['file_name']: row['id'] for row in dataset['images']}
    predictions = []
    for record in records:
        for item in record['predictions']:
            if item['confidence'] < confidence:
                continue
            x1, y1, x2, y2 = item['box']
            predictions.append({'image_id': image_ids[record['image']], 'category_id': item['class_id'],
                                'bbox': [x1, y1, x2-x1, y2-y1], 'score': item['confidence']})
    return predictions
