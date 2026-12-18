"""Evaluate a trained YOLO checkpoint on nested ground-truth area ranges."""

import csv
import math
from pathlib import Path

from src.evaluation_common import (
    _load_validation_ground_truth, _mean_valid, _precision_metrics,
    evaluate_coco_predictions, validate_inference_config,
)


DEFAULT_AREA_CUTOFFS = (128, 256, 512, 1024)


def validate_evaluation_config(inference_cfg, area_cutoffs):
    """Validate shared thresholds before building either backend's evaluator."""
    validate_inference_config(inference_cfg)
    cutoffs = tuple(int(value) for value in area_cutoffs)
    if not cutoffs or any(value <= 0 for value in cutoffs) or len(set(cutoffs)) != len(cutoffs):
        raise ValueError("evaluation.small_object_area_cutoffs_px2 must contain unique positive values")
    return cutoffs


def _run_coco_area_eval(dataset, predictions, cutoff):
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as error:
        raise RuntimeError("pycocotools is required for small-object evaluation") from error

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
    # COCOeval bounds are inclusive. nextafter makes this implement strict area < cutoff.
    evaluator.params.areaRng = [[0.0, math.nextafter(float(cutoff), -math.inf)]]
    evaluator.params.areaRngLbl = ["small"]
    evaluator.evaluate()
    evaluator.accumulate()
    return _precision_metrics(evaluator.eval["precision"], evaluator.params.iouThrs)


def log_small_object_metrics(dataset, predictions, output_csv, run,
                             area_cutoffs=DEFAULT_AREA_CUTOFFS, recall_small=None):
    """Write and log area-limited AP and optional operating-point recall."""
    rows, log_values = [], {}
    cutoffs = tuple(int(value) for value in area_cutoffs)
    if not cutoffs or any(value <= 0 for value in cutoffs) or len(set(cutoffs)) != len(cutoffs):
        raise ValueError("small-object area cutoffs must be unique positive pixel areas")
    for cutoff in sorted(cutoffs):
        eligible = [annotation for annotation in dataset["annotations"] if annotation["area"] < cutoff]
        ap50, ap50_95 = _run_coco_area_eval(dataset, predictions, cutoff) if eligible else (None, None)
        suffix = f"area_lt_{cutoff}"
        recall = (recall_small or {}).get(cutoff)
        rows.append({"area_cutoff_px2_exclusive": cutoff, "gt_bbox_count": len(eligible),
                     "ap50": ap50, "ap50_95": ap50_95, "recall_small": recall})
        log_values[f"small_eval/{suffix}/AP50"] = ap50
        log_values[f"small_eval/{suffix}/mAP50-95"] = ap50_95
        log_values[f"small_eval/{suffix}/gt_bbox_count"] = len(eligible)
        if recall is not None:
            log_values[f"small_eval/{suffix}/Recall_small"] = float(recall)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "area_cutoff_px2_exclusive", "gt_bbox_count", "ap50", "ap50_95", "recall_small",
        ])
        writer.writeheader()
        writer.writerows(rows)
    if run is not None:
        run.log(log_values)
    return rows


def evaluate_small_objects(checkpoint, data_root, prepared_dir, output_csv, run,
                           imgsz=640, batch=4, device="0", workers=2,
                           inference_cfg=None, area_cutoffs=DEFAULT_AREA_CUTOFFS):
    """Run best-checkpoint validation and report metrics in original-image coordinates."""
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError("ultralytics is required for small-object evaluation") from error

    from src.data import resolve_data_root
    data_root = resolve_data_root(data_root)
    dataset, image_map = _load_validation_ground_truth(data_root, prepared_dir)
    image_paths = [str(data_root / "traffic_train" / "images" / image["file_name"])
                   for image in dataset["images"]]
    model = YOLO(str(checkpoint))
    inference_cfg = inference_cfg or {}
    results = model.predict(source=image_paths, imgsz=imgsz, batch=batch, device=device,
                            workers=workers,
                            conf=float(inference_cfg.get("score_threshold", 0.001)),
                            iou=float(inference_cfg.get("nms_iou", 0.7)),
                            max_det=int(inference_cfg.get("max_detections", 300)),
                            stream=True, verbose=False)
    predictions = []
    for result in results:
        image_id = int(Path(result.path).stem)
        if image_id not in image_map:
            raise ValueError(f"Prediction returned unknown validation image: {result.path}")
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            continue
        coordinates = boxes.xyxy.detach().cpu().tolist()
        confidences = boxes.conf.detach().cpu().tolist()
        categories = boxes.cls.detach().cpu().tolist()
        metadata = image_map[image_id]
        for box, confidence, category_id in zip(coordinates, confidences, categories):
            x1, y1, x2, y2 = map(float, box)
            x1, x2 = max(0.0, min(x1, metadata["width"])), max(0.0, min(x2, metadata["width"]))
            y1, y2 = max(0.0, min(y1, metadata["height"])), max(0.0, min(y2, metadata["height"]))
            width, height = x2 - x1, y2 - y1
            if width <= 0 or height <= 0:
                continue
            predictions.append({
                "image_id": image_id,
                "category_id": int(category_id),
                "bbox": [x1, y1, width, height],
                "score": float(confidence),
            })

    ap50, ap50_95 = evaluate_coco_predictions(dataset, predictions)
    run.log({"val/AP50": ap50, "val/AP50_95": ap50_95})
    return log_small_object_metrics(dataset, predictions, output_csv, run, area_cutoffs)
