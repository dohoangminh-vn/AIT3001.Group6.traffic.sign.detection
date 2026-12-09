"""Overall detection evaluation with shared CPU operating-point and COCO metrics."""

import math
from pathlib import Path

from src.analysis import analysis_manifest_path, analysis_stage, clean_evaluation_config, prepare_analysis, read_json, resolve_analysis, split_hash, write_csv, write_json
from src.diagnostics import _load_dataset
from src.evaluation_common import (
    _device_ids, _load_validation_ground_truth, collect_predictions, collect_predictions_multi_gpu,
    coco_predictions_from_records, evaluate_coco_predictions, operating_metrics, validate_inference_config,
)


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


def run_evaluation(cfg):
    cfg, root, checkpoint, expected = resolve_analysis(cfg)
    mode = cfg.evaluation.get("ground_truth", "artifact")
    if mode == "clean":
        source = read_json(analysis_manifest_path(root, cfg))
        cfg = clean_evaluation_config(cfg, source["checkpoint_sha256"])
    with analysis_stage(root, "evaluation", cfg) as output:
        validate_inference_config(cfg.evaluation.inference)
        if not 0 <= float(cfg.evaluation.conf) <= 1 or not 0 < float(cfg.evaluation.match_iou) <= 1:
            raise ValueError("Invalid evaluation.conf or evaluation.match_iou")
        ap_confidence = float(cfg.evaluation.inference.score_threshold)
        devices = _device_ids(cfg.evaluation.device)
        # Standalone Ultralytics validation selects one device. Divide the
        # requested total batch across GPUs; the custom prediction pass below
        # actually shards images and runs workers on every selected GPU.
        ultralytics_device = devices[0]
        native_batch_size = max(1, math.ceil(int(cfg.evaluation.batch_size) / len(devices)))
        data_yaml = prepare_analysis(cfg, expected, ground_truth=mode)
        subset = str(cfg.evaluation.split)
        actual_split = read_json(Path(data_yaml).parent / "split.json")
        if not actual_split["splits"].get(subset):
            raise ValueError(f"Dataset has no requested evaluation split: {subset}")
        from src.inference import load_model
        import gc
        import torch
        native_scores = None
        if cfg.model.backend == "yolo":
            from ultralytics import YOLO, settings
            settings.update({"wandb": False})
            model = YOLO(str(checkpoint))
            # Native AP/curves are computed first; no training model exists in this process.
            native = model.val(
                split=subset,
                data=str(data_yaml), imgsz=int(getattr(cfg.evaluation, "imgsz", cfg.model.imgsz)), batch=native_batch_size,
                device=int(ultralytics_device) if ultralytics_device.isdigit() else ultralytics_device,
                half=bool(cfg.evaluation.amp) and ultralytics_device != "cpu",
                conf=ap_confidence, iou=float(cfg.evaluation.inference.nms_iou), tile=cfg.evaluation.tile,
                max_det=int(cfg.evaluation.inference.max_detections), workers=int(cfg.evaluation.workers),
                plots=False, verbose=False, project=str(output), name="native", exist_ok=True,
            )
            _, _, names = _load_dataset(data_yaml, split=subset)
            native_scores = _save_native_metrics(native, names, output)
            # Run the two inference passes with independent GPU lifetimes. Ultralytics
            # validation can retain CUDA allocations until its predictor/results are
            # collected, leaving too little VRAM for the subsequent streamed pass.
            del native, model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        prediction_confidence = min(ap_confidence, float(cfg.evaluation.conf))
        if len(devices) > 1:
            records, names = collect_predictions_multi_gpu(
                str(checkpoint), data_yaml, cfg, prediction_confidence,
                cfg.evaluation.inference.nms_iou, cfg.evaluation,
                cfg.evaluation.inference.max_detections,
            )
        else:
            anchor_sizes = getattr(cfg.model, "anchor_sizes", None)
            model = (load_model(checkpoint, cfg.model.backend, anchor_sizes=list(anchor_sizes))
                     if anchor_sizes is not None else load_model(checkpoint, cfg.model.backend))
            records, names = collect_predictions(model, data_yaml, cfg, prediction_confidence,
                                                 cfg.evaluation.inference.nms_iou, cfg.evaluation,
                                                 cfg.evaluation.inference.max_detections)
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        totals, per_class, matrix, _, _ = operating_metrics(
            records, names, float(cfg.evaluation.conf), float(cfg.evaluation.match_iou),
            [])
        write_csv(output / "operating_metrics.csv", per_class)
        labels = list(names.values()) + ["background"]
        write_csv(output / "confusion_matrix.csv", [{"ground_truth": label, **dict(zip(labels, values))}
                                                    for label, values in zip(labels, matrix)], ["ground_truth"] + labels)
        curve = []
        for confidence in sorted(set([i / 20 for i in range(1, 21)] + [float(cfg.evaluation.conf)])):
            scores, *_ = operating_metrics(records, names, confidence, float(cfg.evaluation.match_iou),
                                           [])
            curve.append({"confidence": confidence, **scores})
        write_csv(output / "confidence_metrics.csv", curve)
        dataset, _ = _load_validation_ground_truth(cfg.data.root, cfg.data.prepared_dir, subset=subset)
        coco_predictions = coco_predictions_from_records(dataset, records, ap_confidence)
        if cfg.model.backend == "fasterrcnn":
            from src.evaluation_common import save_coco_metrics
            coco50, coco95 = save_coco_metrics(dataset, coco_predictions, names, output)
            native_scores = {"map50": coco50, "map50_95": coco95}
        else:
            coco50, coco95 = evaluate_coco_predictions(dataset, coco_predictions)
        source = read_json(analysis_manifest_path(root, cfg))
        summary = {"run_name": source["run_name"], "artifact_uri": source["artifact_uri"],
                   "ground_truth_source": mode,
                   "training_annotation_preparation": source.get("training_annotation_preparation",
                       expected.get("preparation", {}) if expected is not None else None),
                   "evaluation_annotation_preparation": source.get("evaluation_annotation_preparation",
                       source.get("annotation_preparation", {})),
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
                   "backend": cfg.model.backend, "ap_source": "coco" if cfg.model.backend == "fasterrcnn" else "ultralytics",
                   "ap": native_scores,
                   "coco": {"ap50": coco50, "ap50_95": coco95}, "operating": totals,
                   "confidence": float(cfg.evaluation.conf), "ap_confidence": ap_confidence,
                   "match_iou": float(cfg.evaluation.match_iou), "nms_iou": float(cfg.evaluation.inference.nms_iou),
                   "imgsz": int(getattr(cfg.evaluation, "imgsz", cfg.model.imgsz)), "tile": cfg.evaluation.tile,
                   "max_detections": int(cfg.evaluation.inference.max_detections),
                   "matching": "Same-class IoU matching first; class mistakes count as FP plus FN; operating scores are micro averages."}
        if cfg.model.backend == "yolo":
            summary["ultralytics"] = native_scores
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
        from src.inference import load_model
        anchor_sizes = getattr(cfg.model, "anchor_sizes", None)
        model = (load_model(checkpoint, cfg.model.backend, anchor_sizes=list(anchor_sizes))
                 if anchor_sizes is not None else load_model(checkpoint, cfg.model.backend))
        predict_kwargs = {}
        if cfg.model.backend == "fasterrcnn" and cfg.diagnostic.tile is not False:
            tiling_cfg = getattr(cfg.model, "tiling", None)
            if tiling_cfg is not None and getattr(tiling_cfg, "overlap", None) is not None:
                predict_kwargs["tile_overlap"] = float(tiling_cfg.overlap)
        results = model.predict(
            source=[str(path) for path in images], stream=True, save=False, verbose=False,
            imgsz=int(getattr(cfg.diagnostic, "imgsz", cfg.model.imgsz)), conf=float(cfg.diagnostic.conf),
            iou=float(cfg.diagnostic.nms_iou), max_det=int(cfg.diagnostic.max_detections),
            device=_device_ids(cfg.diagnostic.device)[0], batch=int(cfg.diagnostic.batch_size), tile=cfg.diagnostic.tile,
            half=bool(cfg.diagnostic.amp) and str(cfg.diagnostic.device) != "cpu",
            **predict_kwargs,
        )
        for path, result in zip(images, results, strict=True):
            result.save(filename=str(output / f"{path.stem}.jpg"))
        write_json(output / "report.json", {"images": len(images), "source": str(source),
                                            "note": "Unlabeled public test: predictions only, no AP metrics."})
    return output
