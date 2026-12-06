"""Post-training evaluation and threshold tuning for Faster R-CNN checkpoints."""

import json
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

from src.analysis import (
    analysis_manifest_path,
    analysis_stage,
    prepare_analysis,
    read_json,
    write_csv,
    write_json,
)


def _value(config, key, default=None):
    from omegaconf import OmegaConf
    return OmegaConf.select(config, key, default=default)


def _resolve_device(value):
    import torch
    from omegaconf import OmegaConf

    if OmegaConf.is_list(value):
        values = OmegaConf.to_container(value, resolve=True)
    elif isinstance(value, (list, tuple)):
        values = list(value)
    else:
        text = str(value).strip().lower()
        values = [part.strip() for part in text.strip("[]").split(",")]
    values = [str(item).lower().replace("cuda:", "") for item in values if str(item).strip()]
    if len(values) != 1:
        raise ValueError("Faster R-CNN analysis currently supports one device; set evaluation.device=0 or cpu")
    selected = values[0]
    if selected in {"cpu", "mps"}:
        if selected == "mps":
            mps = getattr(torch.backends, "mps", None)
            if mps is None or not mps.is_available():
                raise ValueError("This PyTorch build does not provide MPS")
        return torch.device(selected)
    if not selected.isdigit():
        raise ValueError(f"Unsupported Faster R-CNN device: {selected}")
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {selected} was selected, but CUDA is unavailable")
    return torch.device(f"cuda:{selected}")


def _is_tiling_enabled(cfg, section):
    return bool(_value(section, "tile", False)) or bool(_value(cfg, "model.tiling.enabled", False))


def _tiling_params(cfg):
    tile_size = int(_value(cfg, "model.tiling.tile_size", 640))
    overlap = float(_value(cfg, "model.tiling.overlap", 0.2))
    return tile_size, overlap


def _load_validation_data(cfg, size):
    from src.data import prepared_annotation_csv, read_annotations
    from src.fasterrcnn import TrafficSignDataset, _make_train_transforms
    from src.preprocess import letterbox_geometry
    from src.small_object_metrics import _load_validation_ground_truth

    image_records, class_names = read_annotations(
        cfg.data.root,
        annotation_csv=prepared_annotation_csv(cfg.data.root, cfg.data.prepared_dir),
    )
    split_path = Path(cfg.data.prepared_dir).expanduser().resolve() / "split.json"
    split = read_json(split_path)
    validation_ids = {int(value) for value in split["splits"]["val"]}
    dataset_gt, image_map = _load_validation_ground_truth(cfg.data.root, cfg.data.prepared_dir)
    records = {
        image_id: {
            **record,
            "image_id": image_id,
            "subset": "val",
            "geometry": letterbox_geometry(record["width"], record["height"], size),
        }
        for image_id, record in image_records.items()
        if image_id in validation_ids
    }
    transforms = _make_train_transforms(cfg.model.augmentation, False, size)
    dataset = TrafficSignDataset(
        cfg.data.root, "val", records, size=size, transforms=transforms
    )
    dataset.record_by_id = {record["image_id"]: record for record in dataset.records}
    dataset.original_by_id = image_map
    return dataset, dataset_gt, image_map, class_names


def _load_model(checkpoint, cfg, section, score_threshold, nms_iou, max_detections, device, *, size_override=None):
    import torch
    from src.fasterrcnn import _build_model

    payload = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    anchor_sizes = payload.get("anchor_sizes") if isinstance(payload, dict) else None
    if anchor_sizes is None:
        anchor_sizes = _value(cfg, "model.anchor_sizes", None)
    size = int(size_override if size_override is not None else _value(section, "imgsz", cfg.model.imgsz))
    inference = {
        "score_threshold": float(score_threshold),
        "nms_iou": float(nms_iou),
        "max_detections": int(max_detections),
    }
    model = _build_model(
        size,
        str(cfg.model.weights),
        inference,
        use_pretrained=False,
        anchor_sizes=anchor_sizes,
    )
    state = payload.get("model") if isinstance(payload, dict) else None
    if state is None and isinstance(payload, dict) and payload and all(
        isinstance(key, str) for key in payload
    ):
        state = payload
    if not isinstance(state, dict):
        raise ValueError(f"Unsupported Faster R-CNN checkpoint format: {checkpoint}")
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, size


def collect_validation_predictions(
    cfg,
    checkpoint,
    section,
    *,
    score_threshold=None,
    nms_iou=None,
    max_detections=None,
):
    """Return CPU-only operating records and COCO predictions in original pixels."""
    import torch
    from torch.utils.data import DataLoader

    from src.preprocess import inverse_bbox_xyxy

    score_threshold = float(
        score_threshold if score_threshold is not None
        else _value(section, "inference.score_threshold", _value(section, "conf", 0.001))
    )
    nms_iou = float(
        nms_iou if nms_iou is not None
        else _value(section, "inference.nms_iou", _value(section, "nms_iou", 0.7))
    )
    max_detections = int(
        max_detections if max_detections is not None
        else _value(section, "inference.max_detections", _value(section, "max_detections", 300))
    )
    if not 0 <= score_threshold <= 1 or not 0 <= nms_iou <= 1 or max_detections < 1:
        raise ValueError("Invalid Faster R-CNN confidence, NMS IoU, or max detections")

    device = _resolve_device(_value(section, "device", cfg.model.device))
    tile_enabled = _is_tiling_enabled(cfg, section)
    tile_size, tile_overlap = _tiling_params(cfg)
    size = tile_size if tile_enabled else int(_value(section, "imgsz", cfg.model.imgsz))
    dataset, coco_gt, image_map, class_names = _load_validation_data(cfg, size)
    batch_size = int(_value(section, "batch_size", 1))
    workers = int(_value(section, "workers", 0))
    if batch_size < 1 or workers < 0:
        raise ValueError("batch_size must be positive and workers cannot be negative")
    model, _ = _load_model(
        checkpoint, cfg, section, score_threshold, nms_iou, max_detections, device,
        size_override=size,
    )
    amp = bool(_value(section, "amp", False)) and device.type == "cuda"
    names = {index: name for index, name in enumerate(class_names)}
    ground_truth_by_id = defaultdict(list)
    for annotation in coco_gt["annotations"]:
        x, y, width, height = map(float, annotation["bbox"])
        ground_truth_by_id[int(annotation["image_id"])].append({
            "class_id": int(annotation["category_id"]),
            "box": (x, y, x + width, y + height),
        })

    records_by_id = {}
    coco_predictions = []
    if tile_enabled:
        from src.fasterrcnn import _predict_tiled

        raw_predictions = _predict_tiled(
            model,
            dataset.records,
            cfg.data.root,
            image_map,
            device,
            tile_size=tile_size,
            overlap=tile_overlap,
            nms_iou=nms_iou,
            score_threshold=score_threshold,
            max_detections=max_detections,
            batch_size=batch_size,
            amp=amp,
        )
        preds_by_image = defaultdict(list)
        for item in raw_predictions:
            class_id = int(item["category_id"])
            if class_id not in names or float(item["score"]) < score_threshold:
                continue
            x, y, w, h = item["bbox"]
            x1, y1, x2, y2 = float(x), float(y), float(x + w), float(y + h)
            preds_by_image[int(item["image_id"])].append({
                "class_id": class_id,
                "box": (x1, y1, x2, y2),
                "confidence": float(item["score"]),
            })
            coco_predictions.append(item)
        for record in dataset.records:
            image_id = int(record["image_id"])
            original = image_map[image_id]
            records_by_id[image_id] = {
                "image": original["file_name"],
                "ground_truths": ground_truth_by_id[image_id],
                "predictions": preds_by_image[image_id],
            }
    else:
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=workers,
            collate_fn=_collate,
            pin_memory=device.type == "cuda",
        )
        with torch.inference_mode():
            for images, targets in loader:
                images = [image.to(device) for image in images]
                autocast = torch.autocast(device_type=device.type) if amp else nullcontext()
                with autocast:
                    outputs = model(images)
                for target, output in zip(targets, outputs):
                    image_id = int(target["image_id"])
                    record = dataset.record_by_id[image_id]
                    original = image_map[image_id]
                    predictions = []
                    for box, score, label in zip(
                        output["boxes"].detach().cpu().tolist(),
                        output["scores"].detach().cpu().tolist(),
                        output["labels"].detach().cpu().tolist(),
                    ):
                        class_id = int(label) - 1
                        if class_id not in names or float(score) < score_threshold:
                            continue
                        x1, y1, x2, y2 = inverse_bbox_xyxy(
                            box, record["geometry"], original["width"], original["height"]
                        )
                        if x2 <= x1 or y2 <= y1:
                            continue
                        prediction = {
                            "class_id": class_id,
                            "box": (x1, y1, x2, y2),
                            "confidence": float(score),
                        }
                        predictions.append(prediction)
                        coco_predictions.append({
                            "image_id": image_id,
                            "category_id": class_id,
                            "bbox": [x1, y1, x2 - x1, y2 - y1],
                            "score": float(score),
                        })
                    records_by_id[image_id] = {
                        "image": original["file_name"],
                        "ground_truths": ground_truth_by_id[image_id],
                        "predictions": predictions,
                    }

    records = [records_by_id[image["id"]] for image in coco_gt["images"]]
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return records, names, coco_gt, coco_predictions


def _coco_metrics(dataset, predictions):
    """Compute COCO AP50/AP50:95 and the same metrics for each class."""
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as error:
        raise RuntimeError("pycocotools is required for Faster R-CNN evaluation") from error

    coco_gt = COCO()
    coco_gt.dataset = dataset
    coco_gt.createIndex()
    if predictions:
        coco_dt = coco_gt.loadRes(predictions)
    else:
        coco_dt = COCO()
        coco_dt.dataset = {
            "images": dataset["images"],
            "categories": dataset["categories"],
            "annotations": [],
        }
        coco_dt.createIndex()
    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.params.imgIds = [image["id"] for image in dataset["images"]]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    precision = evaluator.eval["precision"]
    iou_thresholds = list(evaluator.params.iouThrs)
    ap50_index = min(range(len(iou_thresholds)), key=lambda i: abs(iou_thresholds[i] - 0.5))
    class_rows = []
    categories = {int(category["id"]): category["name"] for category in dataset["categories"]}
    for class_index, category_id in enumerate(evaluator.params.catIds):
        values = precision[:, :, class_index, 0, -1].reshape(-1)
        values = values[values >= 0]
        ap50_values = precision[ap50_index, :, class_index, 0, -1]
        ap50_values = ap50_values[ap50_values >= 0]
        class_rows.append({
            "class_id": int(category_id),
            "class_name": categories[int(category_id)],
            "ap50": float(ap50_values.mean()) if ap50_values.size else None,
            "ap50_95": float(values.mean()) if values.size else None,
        })
    return {"map50": float(evaluator.stats[1]), "map50_95": float(evaluator.stats[0])}, class_rows


def _records_to_coco(records, dataset, confidence=0.0):
    image_ids = {row["file_name"]: row["id"] for row in dataset["images"]}
    predictions = []
    for record in records:
        image_id = image_ids[record["image"]]
        for prediction in record["predictions"]:
            if prediction["confidence"] < confidence:
                continue
            x1, y1, x2, y2 = prediction["box"]
            predictions.append({
                "image_id": image_id,
                "category_id": prediction["class_id"],
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": prediction["confidence"],
            })
    return predictions


def evaluate(cfg, root, checkpoint, expected):
    """Run Faster R-CNN evaluation into the common run-report structure."""
    from src.evaluation import (
        _small_object_wandb_metrics,
        cumulative_small_recall,
        operating_metrics,
    )
    from src.small_object_metrics import (
        log_small_object_metrics,
        validate_evaluation_config,
    )

    with analysis_stage(root, "evaluation", cfg) as output:
        prepare_analysis(cfg, expected)
        cutoffs = validate_evaluation_config(
            cfg.evaluation.inference, cfg.evaluation.small_object_area_cutoffs_px2
        )
        if not 0 <= float(cfg.evaluation.conf) <= 1 or not 0 < float(cfg.evaluation.match_iou) <= 1:
            raise ValueError("Invalid evaluation.conf or evaluation.match_iou")
        ap_confidence = float(cfg.evaluation.inference.score_threshold)
        collection_confidence = min(ap_confidence, float(cfg.evaluation.conf))
        records, names, dataset, _ = collect_validation_predictions(
            cfg,
            checkpoint,
            cfg.evaluation,
            score_threshold=collection_confidence,
            nms_iou=float(cfg.evaluation.inference.nms_iou),
            max_detections=int(cfg.evaluation.inference.max_detections),
        )
        coco_predictions = _records_to_coco(records, dataset, ap_confidence)
        native_scores, class_ap = _coco_metrics(dataset, coco_predictions)
        ap_by_class = {row["class_id"]: row for row in class_ap}
        class_ap = [
            ap_by_class.get(class_id, {
                "class_id": class_id,
                "class_name": class_name,
                "ap50": None,
                "ap50_95": None,
            })
            for class_id, class_name in names.items()
        ]
        write_csv(output / "class_ap.csv", class_ap, ["class_id", "class_name", "ap50", "ap50_95"])
        write_csv(output / "native_curves.csv", [], ["curve", "class_name", "x", "y", "x_label", "y_label"])
        totals, per_class, matrix, size_rows, gt_matches = operating_metrics(
            records, names, float(cfg.evaluation.conf), float(cfg.evaluation.match_iou), cutoffs
        )
        write_csv(output / "operating_metrics.csv", per_class)
        write_csv(output / "size_recall.csv", size_rows)
        write_csv(output / "ground_truth_matches.csv", gt_matches,
                  ["image", "class_id", "area_px2", "detected"])
        labels = list(names.values()) + ["background"]
        write_csv(
            output / "confusion_matrix.csv",
            [{"ground_truth": label, **dict(zip(labels, values))}
             for label, values in zip(labels, matrix)],
            ["ground_truth"] + labels,
        )
        confidence_curve = []
        confidences = sorted(set([i / 20 for i in range(1, 21)] + [float(cfg.evaluation.conf)]))
        for confidence in confidences:
            scores, *_ = operating_metrics(
                records, names, confidence, float(cfg.evaluation.match_iou), cutoffs
            )
            confidence_curve.append({"confidence": confidence, **scores})
        write_csv(output / "confidence_metrics.csv", confidence_curve)
        log_small_object_metrics(
            dataset,
            coco_predictions,
            output / "small_object_metrics.csv",
            None,
            cutoffs,
            recall_small=cumulative_small_recall(gt_matches, cutoffs),
        )
        source = read_json(analysis_manifest_path(root, cfg))
        tile_enabled = _is_tiling_enabled(cfg, cfg.evaluation)
        tile_size, _ = _tiling_params(cfg)
        summary = {
            "backend": "fasterrcnn",
            "run_name": source["run_name"],
            "artifact_uri": source["artifact_uri"],
            "source_run_id": source["run_id"],
            "source_wandb_url": source.get("wandb_url"),
            "checkpoint_sha256": source["checkpoint_sha256"],
            "validation_split_sha256": source["validation_split_sha256"],
            "validation_images": len(records),
            "fasterrcnn": native_scores,
            "operating": totals,
            "confidence": float(cfg.evaluation.conf),
            "ap_confidence": ap_confidence,
            "match_iou": float(cfg.evaluation.match_iou),
            "nms_iou": float(cfg.evaluation.inference.nms_iou),
            "imgsz": tile_size if tile_enabled else int(cfg.evaluation.imgsz),
            "tile": tile_enabled,
            "max_detections": int(cfg.evaluation.inference.max_detections),
            "matching": "Same-class IoU matching first; class mistakes count as FP plus FN; operating scores are micro averages.",
        }
        write_json(output / "metrics.json", summary)
        import wandb
        with wandb.init(
            project=source["project"],
            entity=source["entity"],
            mode=cfg.tracking.mode,
            job_type="evaluate",
            group=source["run_id"],
            name=f"{source['run_name']}-eval-{output.name}",
            dir=str(output),
            config=summary,
        ) as run:
            if source["artifact_uri"]:
                run.use_artifact(source["artifact_uri"].removeprefix("wandb://"), type="model")
            values = {f"evaluation/{key}": value for key, value in native_scores.items()}
            values.update({f"operating/{key}": value for key, value in totals.items()})
            values.update(_small_object_wandb_metrics(output / "small_object_metrics.csv"))
            run.log(values)
    return output


def tune(cfg, root, checkpoint, expected):
    """Select Faster R-CNN score and NMS thresholds on validation only."""
    from src.evaluation import operating_metrics
    from src.tuning import METRICS, _validate_config

    _validate_config(cfg)
    if cfg.analysis.thresholds_file:
        raise ValueError("Do not supply analysis.thresholds_file when selecting new thresholds")
    with analysis_stage(root, "tuning", cfg) as output:
        prepare_analysis(cfg, expected)
        best = {
            "conf": float(cfg.tuning.fixed_conf),
            "nms_iou": float(cfg.tuning.fixed_nms_iou),
        }
        reports = {}
        for key in (item for item in ("nms_iou", "conf") if item in cfg.tuning.thresholds):
            section = cfg.tuning[key]
            values = list(map(float, section["values"]))
            cached = None
            if key == "conf":
                cached = collect_validation_predictions(
                    cfg,
                    checkpoint,
                    cfg.tuning,
                    score_threshold=min(values),
                    nms_iou=best["nms_iou"],
                    max_detections=int(cfg.tuning.max_detections),
                )
            rows = []
            for value in values:
                confidence = value if key == "conf" else best["conf"]
                nms_iou = value if key == "nms_iou" else best["nms_iou"]
                records, names, dataset, coco_predictions = cached or collect_validation_predictions(
                    cfg,
                    checkpoint,
                    cfg.tuning,
                    score_threshold=confidence,
                    nms_iou=nms_iou,
                    max_detections=int(cfg.tuning.max_detections),
                )
                if section.metric.startswith("map"):
                    scores, _ = _coco_metrics(
                        dataset,
                        _records_to_coco(records, dataset, confidence) if key == "conf" else coco_predictions,
                    )
                else:
                    scores, *_ = operating_metrics(
                        records, names, confidence, float(cfg.tuning.match_iou), []
                    )
                rows.append({
                    "threshold": value,
                    "conf": confidence,
                    "nms_iou": nms_iou,
                    **scores,
                    "selected": False,
                })
            if section.metric not in METRICS:
                raise ValueError(f"Unsupported tuning metric: {section.metric}")
            winner = max(rows, key=lambda row: (
                row[section.metric], -row["threshold"] if key == "nms_iou" else row["threshold"]
            ))
            winner["selected"] = True
            best[key] = winner["threshold"]
            reports[key] = {
                "metric": section.metric,
                "value": winner["threshold"],
                "score": winner[section.metric],
                "conf": winner["conf"],
                "nms_iou": winner["nms_iou"],
            }
            write_csv(output / f"{key}_results.csv", rows)

        source = read_json(analysis_manifest_path(root, cfg))
        tile_enabled = _is_tiling_enabled(cfg, cfg.tuning)
        tile_size, _ = _tiling_params(cfg)
        result = {
            key: source[key]
            for key in ("run_name", "run_id", "artifact_uri", "checkpoint_sha256", "validation_split_sha256")
        }
        result.update({
            "backend": "fasterrcnn",
            "selected_thresholds": best,
            "selection": reports,
            "metric_matching_iou": float(cfg.tuning.match_iou),
            "imgsz": tile_size if tile_enabled else int(cfg.tuning.imgsz),
            "tile": tile_enabled,
            "max_detections": int(cfg.tuning.max_detections),
        })
        write_json(output / "best_thresholds.json", result)
    print(f"Selected Faster R-CNN thresholds: confidence={best['conf']}, NMS IoU={best['nms_iou']}")
    print(f"Tuning results: {output}")
    return output


def predict_public_images(cfg, checkpoint, output):
    """Save Faster R-CNN overlays for the unlabeled public-test image set."""
    import numpy as np
    import torch
    import albumentations as A
    from PIL import Image, ImageDraw

    from src.data import read_annotations, resolve_data_root
    from src.diagnostics import _draw_box, _load_font
    from src.preprocess import inverse_bbox_xyxy, letterbox_geometry, online_geometry_transforms

    source = resolve_data_root(cfg.data.root) / "traffic_public_test" / "images"
    image_paths = sorted(
        path for path in source.iterdir()
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    ) if source.is_dir() else []
    if not image_paths:
        raise ValueError(f"No public-test images found at {source}")
    _, class_names = read_annotations(cfg.data.root)
    names = {index: name for index, name in enumerate(class_names)}
    section = cfg.diagnostic
    tile_enabled = _is_tiling_enabled(cfg, section)
    tile_size, tile_overlap = _tiling_params(cfg)
    size = tile_size if tile_enabled else int(_value(section, "imgsz", cfg.model.imgsz))
    confidence = float(section.conf)
    nms_iou = float(section.nms_iou)
    max_detections = int(section.max_detections)
    if not 0 <= confidence <= 1 or not 0 <= nms_iou <= 1 or max_detections < 1:
        raise ValueError("Invalid diagnostic confidence, NMS IoU, or max detections")
    device = _resolve_device(section.device)
    model, _ = _load_model(
        checkpoint, cfg, section, confidence, nms_iou, max_detections, device,
        size_override=size,
    )
    transform = A.Compose(online_geometry_transforms(size))
    batch_size = int(section.batch_size)
    if batch_size < 1:
        raise ValueError("diagnostic.batch_size must be positive")
    use_amp = bool(section.amp) and device.type == "cuda"
    image_dir = Path(output) / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    csv_rows = []

    if tile_enabled:
        from torchvision.transforms.functional import to_tensor
        from src.tiling import compute_tile_windows, crop_tile_image, merge_tile_predictions

        for path in image_paths:
            with Image.open(path) as opened:
                original = opened.convert("RGB")
                array = np.asarray(original)
            height, width = array.shape[:2]
            windows = compute_tile_windows(width, height, tile_size, tile_overlap)
            tile_tensors = [to_tensor(crop_tile_image(array, window, tile_size)) for window in windows]
            tile_outputs = []
            for start in range(0, len(tile_tensors), batch_size):
                batch = [tensor.to(device) for tensor in tile_tensors[start:start + batch_size]]
                autocast = torch.autocast(device_type=device.type) if use_amp else nullcontext()
                with torch.inference_mode(), autocast:
                    tile_outputs.extend(model(batch))
            boxes, scores, labels = merge_tile_predictions(
                tile_outputs, windows, width, height,
                nms_iou=nms_iou, score_threshold=confidence, max_detections=max_detections,
            )
            draw = ImageDraw.Draw(original)
            font = _load_font(original.size)
            for box, score, label in zip(boxes.tolist(), scores.tolist(), labels.tolist()):
                class_id = int(label) - 1
                if class_id not in names:
                    continue
                x1, y1, x2, y2 = box
                if x2 <= x1 or y2 <= y1:
                    continue
                _draw_box(
                    draw, (x1, y1, x2, y2), f"{names[class_id]} {float(score):.2f}",
                    (26, 160, 84), max(2, min(original.size) // 300), font, original.size,
                )
                csv_rows.append({
                    "image": path.name, "class_id": class_id, "class_name": names[class_id],
                    "confidence": float(score), "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                })
            original.save(image_dir / f"{path.stem}.jpg", quality=92)
    else:
        for start in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[start:start + batch_size]
            originals, tensors, geometries = [], [], []
            for path in batch_paths:
                with Image.open(path) as opened:
                    original = opened.convert("RGB")
                    array = np.asarray(original)
                height, width = array.shape[:2]
                geometry = letterbox_geometry(width, height, size)
                transformed = transform(image=array)["image"]
                tensor = torch.from_numpy(np.ascontiguousarray(transformed)).permute(2, 0, 1).float() / 255.0
                originals.append(original.copy())
                tensors.append(tensor.to(device))
                geometries.append((geometry, width, height))
            autocast = torch.autocast(device_type=device.type) if use_amp else nullcontext()
            with torch.inference_mode(), autocast:
                outputs = model(tensors)
            for path, original, geometry_data, result in zip(batch_paths, originals, geometries, outputs):
                geometry, width, height = geometry_data
                draw = ImageDraw.Draw(original)
                font = _load_font(original.size)
                for box, score, label in zip(
                    result["boxes"].detach().cpu().tolist(),
                    result["scores"].detach().cpu().tolist(),
                    result["labels"].detach().cpu().tolist(),
                ):
                    class_id = int(label) - 1
                    if class_id not in names:
                        continue
                    x1, y1, x2, y2 = inverse_bbox_xyxy(box, geometry, width, height)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    _draw_box(
                        draw, (x1, y1, x2, y2), f"{names[class_id]} {float(score):.2f}",
                        (26, 160, 84), max(2, min(original.size) // 300), font, original.size,
                    )
                    csv_rows.append({
                        "image": path.name,
                        "class_id": class_id,
                        "class_name": names[class_id],
                        "confidence": float(score),
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                    })
                original.save(image_dir / f"{path.stem}.jpg", quality=92)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    write_csv(
        Path(output) / "predictions.csv",
        csv_rows,
        ["image", "class_id", "class_name", "confidence", "x1", "y1", "x2", "y2"],
    )
    write_json(Path(output) / "report.json", {
        "backend": "fasterrcnn",
        "images": len(image_paths),
        "detections": len(csv_rows),
        "source": str(source),
        "confidence_threshold": confidence,
        "nms_iou_threshold": nms_iou,
        "max_detections": max_detections,
        "imgsz": size,
        "tile": tile_enabled,
        "note": "Unlabeled public-test predictions only; no AP metrics are available.",
    })
