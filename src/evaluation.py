"""GPU inference followed by CPU operating-point and small-object metrics."""

import csv
import json
import math
import multiprocessing
import tempfile
from collections import Counter
from pathlib import Path

from src.analysis import analysis_manifest_path, analysis_stage, prepare_analysis, read_json, resolve_analysis, split_hash, write_csv, write_json
from src.diagnostics import _load_dataset, _read_ground_truth, _read_predictions, match_detections


def precision_recall(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def collect_predictions(model, data_yaml, cfg, confidence, nms_iou, section, max_detections=None):
    """Keep only CPU lists; never retain Results or CUDA tensors between images."""
    images, labels, names = _load_dataset(data_yaml, split=str(getattr(section, "split", "val")))
    device = _device_ids(section.device)[0]
    predictions = model.predict(
        source=[str(path) for path in images], stream=True, save=False, verbose=False,
        imgsz=int(getattr(section, "imgsz", cfg.model.imgsz)), conf=float(confidence), iou=float(nms_iou),
        max_det=int(max_detections if max_detections is not None else cfg.evaluation.inference.max_detections),
        batch=int(section.batch_size),
        device=int(device) if device.isdigit() else device,
        half=bool(section.amp) and device != "cpu",
        tile=section.tile, workers=0,
    )
    records = []
    for path, result in zip(images, predictions, strict=True):
        height, width = result.orig_shape
        records.append({"image": path.name,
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
                                 imgsz, confidence, nms_iou, max_detections, amp, tile):
    """Predict one image shard on one GPU and save CPU predictions to JSON."""
    from src.diagnostics import _read_predictions
    from ultralytics import YOLO, settings

    settings.update({"wandb": False})
    model = YOLO(checkpoint)
    results = model.predict(
        source=image_paths, stream=True, save=False, verbose=False,
        imgsz=int(imgsz), conf=float(confidence), iou=float(nms_iou),
        max_det=int(max_detections), batch=int(batch_size), device=int(device),
        half=bool(amp), tile=tile, workers=0,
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
            process = context.Process(
                target=_multi_gpu_prediction_worker,
                args=(str(checkpoint), [str(path.resolve()) for path in shard], output_path,
                      device, batch_size, int(getattr(section, "imgsz", cfg.model.imgsz)),
                      confidence, nms_iou, max_detections,
                      bool(section.amp) and str(device) != "cpu", section.tile),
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
        records.append({"image": path.name,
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


def cumulative_small_recall(gt_matches, cutoffs):
    """Recall for cumulative small-box area cutoffs at the configured operating point."""
    result = {}
    for cutoff in map(int, cutoffs):
        eligible = [item for item in gt_matches if item["area_px2"] < cutoff]
        result[cutoff] = (
            sum(bool(item["detected"]) for item in eligible) / len(eligible) if eligible else None
        )
    return result


def _save_native_metrics(result, names, output):
    ap = {int(class_id): (float(ap50), float(ap95)) for class_id, ap50, ap95 in
          zip(result.box.ap_class_index, result.box.ap50, result.box.ap, strict=True)}
    write_csv(output / "class_ap.csv", [
        {"class_id": key, "class_name": name, "ap50": ap.get(key, (None, None))[0],
         "ap50_95": ap.get(key, (None, None))[1]} for key, name in sorted(names.items())])
    classes = [names[int(key)] for key in result.box.ap_class_index]
    curve_rows = []
    for curve_name, (x, y, x_title, y_title) in zip(result.curves, result.curves_results, strict=True):
        for class_name, values in zip(classes, y, strict=True):
            curve_rows.extend({"curve": curve_name, "class_name": class_name, "x": float(a), "y": float(b),
                               "x_label": x_title, "y_label": y_title} for a, b in zip(x, values, strict=True))
    write_csv(output / "native_curves.csv", curve_rows, ["curve", "class_name", "x", "y", "x_label", "y_label"])
    return {"map50": float(result.box.map50), "map50_95": float(result.box.map)}


def _small_object_wandb_metrics(path):
    """Flatten per-area CSV rows into W&B history values, preserving undefined AP as N/A."""
    values = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            prefix = f"small_eval/area_lt_{int(row['area_cutoff_px2_exclusive'])}"
            values[f"{prefix}/gt_bbox_count"] = int(row["gt_bbox_count"])
            for field, metric in (("ap50", "AP50"), ("ap50_95", "mAP50-95"),
                                  ("recall_small", "Recall_small")):
                if row.get(field) not in (None, ""):
                    values[f"{prefix}/{metric}"] = float(row[field])
    return values


def run_evaluation(cfg):
    cfg, root, checkpoint, expected = resolve_analysis(cfg)
    with analysis_stage(root, "evaluation", cfg) as output:
        from src.small_object_metrics import (
            _load_validation_ground_truth, evaluate_coco_predictions,
            log_small_object_metrics, validate_evaluation_config,
        )
        validate_evaluation_config(cfg.evaluation.inference, cfg.evaluation.small_object_area_cutoffs_px2)
        if not 0 <= float(cfg.evaluation.conf) <= 1 or not 0 < float(cfg.evaluation.match_iou) <= 1:
            raise ValueError("Invalid evaluation.conf or evaluation.match_iou")
        devices = _device_ids(cfg.evaluation.device)
        # Standalone Ultralytics validation selects one device. Divide the
        # requested total batch across GPUs; the custom prediction pass below
        # actually shards images and runs workers on every selected GPU.
        ultralytics_device = devices[0]
        native_batch_size = max(1, math.ceil(int(cfg.evaluation.batch_size) / len(devices)))
        data_yaml = prepare_analysis(cfg, expected)
        subset = str(cfg.evaluation.split)
        actual_split = read_json(Path(data_yaml).parent / "split.json")
        if not actual_split["splits"].get(subset):
            raise ValueError(f"Dataset has no requested evaluation split: {subset}")
        from ultralytics import YOLO, settings
        settings.update({"wandb": False})
        model = YOLO(str(checkpoint))
        # Native AP/curves are computed first; no training model exists in this process.
        native = model.val(
            split=subset,
            data=str(data_yaml), imgsz=int(getattr(cfg.evaluation, "imgsz", cfg.model.imgsz)), batch=native_batch_size,
            device=int(ultralytics_device) if ultralytics_device.isdigit() else ultralytics_device,
            half=bool(cfg.evaluation.amp) and ultralytics_device != "cpu",
            conf=0.001, iou=float(cfg.evaluation.inference.nms_iou), tile=cfg.evaluation.tile,
            max_det=int(cfg.evaluation.inference.max_detections), workers=int(cfg.evaluation.workers),
            plots=False, verbose=False, project=str(output), name="native", exist_ok=True,
        )
        _, _, names = _load_dataset(data_yaml, split=subset)
        native_scores = _save_native_metrics(native, names, output)
        # Run the two inference passes with independent GPU lifetimes. Ultralytics
        # validation can retain CUDA allocations until its predictor/results are
        # collected, leaving too little VRAM for the subsequent streamed pass.
        del native, model
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        prediction_confidence = min(0.001, float(cfg.evaluation.conf))
        if len(devices) > 1:
            records, names = collect_predictions_multi_gpu(
                str(checkpoint), data_yaml, cfg, prediction_confidence,
                cfg.evaluation.inference.nms_iou, cfg.evaluation,
                cfg.evaluation.inference.max_detections,
            )
        else:
            model = YOLO(str(checkpoint))
            records, names = collect_predictions(model, data_yaml, cfg, prediction_confidence,
                                                 cfg.evaluation.inference.nms_iou, cfg.evaluation,
                                                 cfg.evaluation.inference.max_detections)
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        totals, per_class, matrix, size_rows, gt_matches = operating_metrics(
            records, names, float(cfg.evaluation.conf), float(cfg.evaluation.match_iou),
            cfg.evaluation.small_object_area_cutoffs_px2)
        write_csv(output / "operating_metrics.csv", per_class)
        write_csv(output / "size_recall.csv", size_rows)
        write_csv(output / "ground_truth_matches.csv", gt_matches, ["image", "class_id", "area_px2", "detected"])
        labels = list(names.values()) + ["background"]
        write_csv(output / "confusion_matrix.csv", [{"ground_truth": label, **dict(zip(labels, values))}
                                                    for label, values in zip(labels, matrix)], ["ground_truth"] + labels)
        curve = []
        for confidence in sorted(set([i / 20 for i in range(1, 21)] + [float(cfg.evaluation.conf)])):
            scores, *_ = operating_metrics(records, names, confidence, float(cfg.evaluation.match_iou),
                                           cfg.evaluation.small_object_area_cutoffs_px2)
            curve.append({"confidence": confidence, **scores})
        write_csv(output / "confidence_metrics.csv", curve)
        dataset, _ = _load_validation_ground_truth(cfg.data.root, cfg.data.prepared_dir, subset=subset)
        image_ids = {row["file_name"]: row["id"] for row in dataset["images"]}
        coco_predictions = []
        for record in records:
            for prediction in record["predictions"]:
                if prediction["confidence"] < 0.001:
                    continue
                x1, y1, x2, y2 = prediction["box"]
                coco_predictions.append({"image_id": image_ids[record["image"]], "category_id": prediction["class_id"],
                                         "bbox": [x1, y1, x2 - x1, y2 - y1], "score": prediction["confidence"]})
        coco50, coco95 = evaluate_coco_predictions(dataset, coco_predictions)
        log_small_object_metrics(dataset, coco_predictions, output / "small_object_metrics.csv", None,
                                 cfg.evaluation.small_object_area_cutoffs_px2,
                                 recall_small=cumulative_small_recall(
                                     gt_matches, cfg.evaluation.small_object_area_cutoffs_px2))
        source = read_json(analysis_manifest_path(root, cfg))
        summary = {"run_name": source["run_name"], "artifact_uri": source["artifact_uri"],
                   "annotation_preparation": source.get("annotation_preparation", {}),
                   "source_run_id": source["run_id"], "source_wandb_url": source.get("wandb_url"),
                   "checkpoint_sha256": source["checkpoint_sha256"], "validation_split_sha256": source["validation_split_sha256"],
                   "evaluation_split": subset, "evaluation_images": len(records),
                   "evaluation_split_sha256": split_hash(actual_split, subset),
                   "source_validation_split_sha256": split_hash(expected) if expected is not None else None,
                   "train_membership_verified": source.get("train_membership_verified", False),
                   "previously_used_for_model_selection": (bool(
                       set(actual_split["splits"][subset]) & set(expected["splits"].get("val", [])))
                       if expected is not None else None),
                   "ultralytics": native_scores,
                   "coco": {"ap50": coco50, "ap50_95": coco95}, "operating": totals,
                   "confidence": float(cfg.evaluation.conf), "ap_confidence": 0.001,
                   "match_iou": float(cfg.evaluation.match_iou), "nms_iou": float(cfg.evaluation.inference.nms_iou),
                   "imgsz": int(getattr(cfg.evaluation, "imgsz", cfg.model.imgsz)), "tile": cfg.evaluation.tile,
                   "max_detections": int(cfg.evaluation.inference.max_detections),
                   "matching": "Same-class IoU matching first; class mistakes count as FP plus FN; operating scores are micro averages."}
        if subset == "val":
            summary["validation_images"] = len(records)  # Compatibility with existing val consumers.
        write_json(output / "metrics.json", summary)
        import wandb
        with wandb.init(project=source["project"], entity=source["entity"], mode=cfg.tracking.mode,
                        job_type="evaluate", group=source["run_id"], name=f"{source['run_name']}-eval-{subset}-{output.name}",
                        dir=str(output), config=summary) as run:
            if source["artifact_uri"]:
                run.use_artifact(source["artifact_uri"].removeprefix("wandb://"), type="model")
            values = {f"evaluation/{subset}/{key}": value for key, value in native_scores.items()}
            values.update({f"operating/{subset}/{key}": value for key, value in totals.items()})
            values.update({f"{subset}/{key}": value for key, value in
                           _small_object_wandb_metrics(output / "small_object_metrics.csv").items()})
            run.log(values)
    return output


def run_predictions(cfg):
    cfg, root, checkpoint, expected = resolve_analysis(cfg, "diagnostic")
    with analysis_stage(root, "predictions", cfg) as output:
        prepare_analysis(cfg, expected)
        from src.data import resolve_data_root
        source = resolve_data_root(cfg.data.root) / "traffic_public_test" / "images"
        images = sorted(path for path in source.glob("*") if path.suffix.lower() in {".png", ".jpg", ".jpeg"})
        if not images:
            raise ValueError(f"No public-test images found at {source}")
        from ultralytics import YOLO, settings
        settings.update({"wandb": False})
        model = YOLO(str(checkpoint))
        results = model.predict(
            source=[str(path) for path in images], stream=True, save=False, verbose=False,
            imgsz=int(getattr(cfg.diagnostic, "imgsz", cfg.model.imgsz)), conf=float(cfg.diagnostic.conf),
            iou=float(cfg.diagnostic.nms_iou), max_det=int(cfg.diagnostic.max_detections),
            device=cfg.diagnostic.device, batch=int(cfg.diagnostic.batch_size), tile=cfg.diagnostic.tile,
            half=bool(cfg.diagnostic.amp) and str(cfg.diagnostic.device) != "cpu",
        )
        for path, result in zip(images, results, strict=True):
            result.save(filename=str(output / f"{path.stem}.jpg"))
        write_json(output / "report.json", {"images": len(images), "source": str(source),
                                            "note": "Unlabeled public test: predictions only, no AP metrics."})
    return output
