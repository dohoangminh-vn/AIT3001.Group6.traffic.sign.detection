"""Small-sign metrics and reproducible, offline error/comparison galleries."""

import hashlib
import html
import json
import math
import random
import textwrap
from collections import Counter
from pathlib import Path
from urllib.parse import quote

from PIL import Image, ImageDraw
from omegaconf import OmegaConf

from src.analysis import (
    analysis_manifest_path, analysis_stage, prepare_analysis, read_json,
    resolve_analysis, sha256, split_hash, write_csv, write_json,
)
from src.diagnostics import (
    ERROR_FIELDS, _draw_box_outline, _error_record, _load_font, box_iou, diagnose_detections,
)
from src.evaluation_common import (
    _device_ids, _load_validation_ground_truth, collect_predictions,
    collect_predictions_multi_gpu, coco_predictions_from_records, operating_metrics,
    validate_inference_config,
)
from src.small_object_metrics import log_small_object_metrics


ERROR_TYPES = (
    "false_negative", "misclassification", "localization",
    "localization_and_classification", "duplicate", "false_positive",
)
ERROR_LABELS = dict(zip(ERROR_TYPES, (
    "Missed / Bỏ sót", "Wrong class / Sai lớp", "Localization / Lệch bbox",
    "Localization + class / Lệch bbox + sai lớp", "Duplicate / Dự đoán trùng",
    "Extra prediction / Dự đoán thừa",
)))
EVENT_FIELDS = (*ERROR_FIELDS, "gt_index", "prediction_index", "matched_prediction_index", "pred_area_px2")


def _area(item):
    x1, y1, x2, y2 = item["box"]
    return (x2 - x1) * (y2 - y1)


def _validate(cfg):
    evaluation, small = cfg.evaluation, cfg.small_evaluation
    mode = small.get("ground_truth", "artifact")
    if mode not in {"artifact", "clean"}:
        raise ValueError("small_evaluation.ground_truth must be artifact or clean")
    if mode == "clean":
        split = OmegaConf.select(cfg, "data.split_manifest")
        if not split or not Path(str(split)).expanduser().is_file():
            raise ValueError("Clean ground truth requires an existing data.split_manifest")
        corrections = OmegaConf.select(cfg, "data.annotation_corrections")
        if cfg.data.same_class_merge_iou is None and corrections is None:
            raise ValueError("Clean ground truth requires a cleaning threshold or annotation corrections")
        if corrections is not None:
            from src.annotation_corrections import load_corrections
            load_corrections(corrections)
    validate_inference_config(evaluation.inference)
    if not 0 <= float(evaluation.conf) <= 1:
        raise ValueError("evaluation.conf must be in [0, 1]")
    if not 0 < float(small.localization_min_iou) < float(evaluation.match_iou) <= 1:
        raise ValueError("Require 0 < small_evaluation.localization_min_iou < evaluation.match_iou <= 1")
    values = [float(value) for value in small.area_cutoffs_px2]
    if not values or any(not math.isfinite(v) or v <= 0 or not v.is_integer() for v in values):
        raise ValueError("small_evaluation.area_cutoffs_px2 must contain positive integers")
    cutoffs = sorted(map(int, values))
    if len(set(cutoffs)) != len(cutoffs) or float(small.small_area_px2) != max(cutoffs):
        raise ValueError("Cutoffs must be unique; small_area_px2 must equal their maximum")
    for key in ("examples_per_error", "sample_count"):
        value = float(small[key])
        if not math.isfinite(value) or value < 0 or not value.is_integer():
            raise ValueError(f"small_evaluation.{key} must be a nonnegative integer")
    if int(evaluation.batch_size) < 1 or int(evaluation.imgsz) < 1:
        raise ValueError("evaluation.batch_size and imgsz must be positive")
    return cutoffs


def _clean_config(cfg, checkpoint_sha256):
    """Use a separate content-addressed cache; leave the requested/raw cache intact."""
    from src.annotation_corrections import load_corrections
    from src.data import resolve_data_root
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    corrections = cfg.data.annotation_corrections
    signature = {
        "checkpoint_sha256": checkpoint_sha256,
        "source_csv": sha256(resolve_data_root(cfg.data.root) / "traffic_train" / "annotation.csv"),
        "split": sha256(Path(str(cfg.data.split_manifest)).expanduser()),
        "same_class_merge_iou": cfg.data.same_class_merge_iou,
        "corrections": load_corrections(corrections)["identity"] if corrections else None,
        "seed": cfg.seed, "val_fraction": cfg.data.val_fraction,
    }
    base = Path(cfg.data.prepared_dir).expanduser().resolve()
    cfg.data.prepared_dir = str(base.with_name(f"{base.name}-small-clean-{_digest(signature)[:16]}"))
    return cfg


def small_error_events(records, names, confidence, match_iou, minimum_iou, cutoff):
    """Diagnose the full image first, then select small GT or unmatched small predictions."""
    events, contexts = [], {}
    for record in records:
        gt = record["ground_truths"]
        pred = [p for p in record["predictions"] if p["confidence"] >= confidence]
        matching = diagnose_detections(gt, pred, match_iou, minimum_iou)
        contexts[record["image"]] = ({**record, "predictions": pred}, matching)
        associated = {m["ground_truth_index"]: m for m in matching["matches"]}

        def add(kind, gi=None, pi=None, overlap=None, matched_pi=None):
            event = _error_record(record["image"], kind, gt[gi] if gi is not None else None,
                                  pred[pi] if pi is not None else None, overlap, names)
            event.update(gt_index=gi, prediction_index=pi, matched_prediction_index=matched_pi,
                         pred_area_px2=_area(pred[pi]) if pi is not None else None)
            if kind == "duplicate":
                event["prediction_subtype"] = "duplicate"
            events.append(event)

        for match in matching["matches"]:
            gi, pi = match["ground_truth_index"], match["prediction_index"]
            if _area(gt[gi]) < cutoff and match["error_type"] != "true_positive":
                add(match["error_type"], gi, pi, match["iou"])
        for gi in matching["unmatched_ground_truths"]:
            if _area(gt[gi]) < cutoff:
                add("false_negative", gi)
        for pi in matching["unmatched_predictions"]:
            candidates = [(box_iou(gt[gi]["box"], pred[pi]["box"]), gi) for gi in associated]
            overlap, gi = max(candidates, default=(0, None), key=lambda pair: (pair[0], -pair[1]))
            if overlap >= match_iou:
                if _area(gt[gi]) < cutoff:
                    add("duplicate", gi, pi, overlap, associated[gi]["prediction_index"])
            elif _area(pred[pi]) < cutoff:
                add("false_positive", pi=pi)
    return events, contexts


def select_error_examples(events, limit, seed):
    rng, examples = random.Random(seed), []
    for kind in ERROR_TYPES:
        images = sorted({e["image"] for e in events if e["error_type"] == kind})
        rng.shuffle(images)
        for image in images[:limit]:
            examples.append(next(e for e in events if e["error_type"] == kind and e["image"] == image))
    return examples


def _crop_box(box, size):
    x1, y1, x2, y2 = box
    width, height = max(80, (x2-x1)*2.5), max(80, (y2-y1)*2.5)
    cx, cy = (x1+x2)/2, (y1+y2)/2
    return [max(0, math.floor(cx-width/2)), max(0, math.floor(cy-height/2)),
            min(size[0], math.ceil(cx+width/2)), min(size[1], math.ceil(cy+height/2))]


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def sample_manifest(records, names, cutoffs, count, seed, identity, previous=None):
    """Select by GT coverage only; a supplied manifest freezes image IDs and crop geometry."""
    by_image = {r["image"]: r for r in records}
    cutoff = max(cutoffs)
    identity = {**identity, "small_area_px2": cutoff, "class_names": {str(k): v for k, v in names.items()}}
    if previous is not None:
        if previous["identity"] != identity:
            raise ValueError("Sample manifest has different split, ground truth, classes or size cutoff")
        seen = set()
        for sample in previous["samples"]:
            record = by_image.get(sample["image"])
            if record is None or sample["image"] in seen:
                raise ValueError("Sample manifest contains unknown or duplicate images")
            seen.add(sample["image"])
            if sha256(record["image_path"]) != sample["image_sha256"]:
                raise ValueError(f"Sample image changed: {sample['image']}")
            with Image.open(record["image_path"]) as image:
                size = image.size
            indices = [i for i, gt in enumerate(record["ground_truths"]) if _area(gt) < cutoff]
            if [t["gt_index"] for t in sample["targets"]] != indices:
                raise ValueError("Sample manifest targets differ from small ground truths")
            for target in sample["targets"]:
                gi = target["gt_index"]
                if target["box"] != list(record["ground_truths"][gi]["box"]):
                    raise ValueError("Sample manifest GT coordinates differ")
                x1, y1, x2, y2 = target["crop"]
                if not 0 <= x1 < x2 <= size[0] or not 0 <= y1 < y2 <= size[1]:
                    raise ValueError("Invalid sample crop")
        return previous

    candidates = []
    for record in sorted(records, key=lambda r: r["image"]):
        pairs = {(gt["class_id"], next(i for i, upper in enumerate(cutoffs) if _area(gt) < upper))
                 for gt in record["ground_truths"] if _area(gt) < cutoff}
        if pairs:
            candidates.append((record, pairs))
    random.Random(seed).shuffle(candidates)
    selected, covered = [], set()
    while candidates and len(selected) < count:
        index = max(range(len(candidates)), key=lambda i: len(candidates[i][1] - covered))
        record, pairs = candidates.pop(index)
        selected.append(record)
        covered.update(pairs)
    samples = []
    for record in selected:
        with Image.open(record["image_path"]) as image:
            size = image.size
        samples.append({"image": record["image"], "image_sha256": sha256(record["image_path"]),
                        "targets": [{"gt_index": i, "box": list(gt["box"]), "crop": _crop_box(gt["box"], size)}
                                    for i, gt in enumerate(record["ground_truths"]) if _area(gt) < cutoff]})
    return {"version": 1, "seed": seed, "identity": identity, "samples": samples}


def render_example(record, matching, names, destination, title, targets, prediction_indices=(), crops=None):
    """One overview plus fixed 4x zooms; reuse the existing box/font drawing primitives."""
    gt, pred = record["ground_truths"], record["predictions"]
    associated = {m["ground_truth_index"]: m for m in matching["matches"]}
    prediction_indices = set(prediction_indices)
    prediction_indices.update(associated[gi]["prediction_index"] for gi in targets if gi in associated)
    with Image.open(record["image_path"]) as opened:
        image = opened.convert("RGB")
    draw = ImageDraw.Draw(image)
    line_width = max(2, min(image.size)//250)
    for items, selected, color, dashed in (
        (gt, set(targets), "#00865a", False),
        (pred, prediction_indices, "#c02064", True),
    ):
        for i, item in enumerate(items):
            if i not in selected:
                _draw_box_outline(draw, item["box"], "#aaaaaa", max(1, line_width//2), dashed)
        for i in sorted(selected):
            box = items[i]["box"]
            _draw_box_outline(draw, box, color, line_width, dashed)
    notes = [title, "GT = solid green; prediction = dashed magenta; other boxes = gray."]
    for gi in targets:
        target, match = gt[gi], associated.get(gi)
        status = match["error_type"] if match else "MISSED (no associated prediction at this confidence)"
        note = f"GT#{gi+1}: {names[target['class_id']]} | area={_area(target):.3f} px² | {status}"
        if match:
            pi = match["prediction_index"]
            note += f" | P#{pi+1}: {names[pred[pi]['class_id']]} | conf={pred[pi]['confidence']:.3f} | IoU={match['iou']:.3f}"
        notes.append(note)
    for pi in sorted(prediction_indices):
        item = pred[pi]
        notes.append(f"P#{pi+1}: {names[item['class_id']]} | conf={item['confidence']:.3f} | area={_area(item):.3f} px²")
    notes = [line for note in notes for line in textwrap.wrap(note, width=100)]
    overview = image.copy()
    overview.thumbnail((1100, 800))
    # Put IDs on the overview only; zoomed labels would obscure tiny signs.
    overview_draw, overview_font = ImageDraw.Draw(overview), _load_font((800, 800))
    sx, sy = overview.width/image.width, overview.height/image.height
    for items, indices, prefix, color in ((gt, targets, "GT", "#00865a"),
                                           (pred, sorted(prediction_indices), "P", "#c02064")):
        for i in indices:
            x1, y1, _, y2 = items[i]["box"]
            y = max(0, y1*sy-20) if prefix == "GT" else min(overview.height-20, y2*sy+3)
            overview_draw.text((max(0, x1*sx), y), f"{prefix}#{i+1}", font=overview_font,
                               fill=color, stroke_width=1, stroke_fill="white")
    crops = crops or [_crop_box(gt[gi]["box"], image.size) for gi in targets]
    if not crops:
        crops = [_crop_box(pred[pi]["box"], image.size) for pi in sorted(prediction_indices)]
    zooms = [image.crop(tuple(box)).resize(((box[2]-box[0])*4, (box[3]-box[1])*4), Image.Resampling.NEAREST)
             for box in crops]
    # Stack zooms rather than shrinking them: each source pixel stays at least 4 pixels wide.
    width = max([1100, overview.width] + [im.width for im in zooms])
    header_height = 28 * len(notes) + 24
    canvas = Image.new("RGB", (width, header_height + overview.height + sum(im.height+34 for im in zooms)), "white")
    caption_font = _load_font((1100, 1100))
    panel = ImageDraw.Draw(canvas)
    for i, line in enumerate(notes):
        panel.text((12, 8+i*28), line, font=caption_font, fill="#182335")
    canvas.paste(overview, (0, header_height))
    y = header_height + overview.height
    for i, zoom in enumerate(zooms):
        label = f"GT#{targets[i]+1}" if targets else "Prediction"
        panel.text((12, y+3), f"{label} - 4x zoom", font=caption_font, fill="#182335")
        canvas.paste(zoom, (0, y+34))
        y += zoom.height + 34
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)


def _comparison(previous, current, destination, labels):
    with Image.open(previous) as left, Image.open(current) as right:
        lines = [textwrap.wrap(label, 85) for label in labels]
        header = max(map(len, lines))*28 + 16
        canvas = Image.new("RGB", (left.width+right.width, max(left.height, right.height)+header), "white")
        canvas.paste(left, (0, header))
        canvas.paste(right, (left.width, header))
        draw, font = ImageDraw.Draw(canvas), _load_font((1100, 1100))
        for x, wrapped in ((12, lines[0]), (left.width+12, lines[1])):
            for i, line in enumerate(wrapped):
                draw.text((x, 5+i*28), line, font=font, fill="black")
        destination.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(destination)


def render_small_report(output, summary, metrics, events, examples, samples):
    esc = lambda value: html.escape(str(value))
    score = lambda value: "N/A" if value is None else f"{value:.3f}"
    content = f"<h1>Small traffic signs — {esc(summary['run_name'])}</h1>"
    content += f"<p>Split: {esc(summary['evaluation_split'])}; images: {summary['evaluation_images']}; confidence: {summary['confidence']}; matching IoU: {summary['match_iou']}</p>"
    content += f"<p>Ground truth source: {esc(summary.get('ground_truth_source', 'artifact'))}</p>"
    if summary.get("train_membership_verified") is False:
        content += "<p>Training membership could not be verified from this artifact.</p>"
    content += "<p>Metrics use the full split. Areas are GT pixels in original images. Low-IoU associations are diagnostic only. Missed means no associated prediction at this confidence.</p>"
    if summary.get("previously_used_for_model_selection"):
        content += "<p>This split was used for model selection; these are not independent test results.</p>"
    content += '<table><tr><th>Area &lt; px²</th><th>GT</th><th>TP</th><th>FN</th><th>mAP50</th><th>mAP50–95</th><th>Recall</th></tr>'
    for row in metrics:
        content += "<tr>" + "".join(f"<td>{esc(value)}</td>" for value in (
            row["area_cutoff_px2_exclusive"], row["gt_bbox_count"], row["tp"], row["fn"],
            score(row["ap50"]), score(row["ap50_95"]), score(row["recall_small"]))) + "</tr>"
    content += "</table>"

    def figure(path, caption):
        path = quote(path)
        return f'<figure><a href="{path}"><img loading="lazy" src="{path}"></a><figcaption>{esc(caption)}</figcaption></figure>'

    for path in sorted(output.glob("*.png")):
        content += figure(path.name, path.stem)
    counts = Counter(e["error_type"] for e in events)
    content += "<h2>Error examples</h2><p>Extra predictions use prediction area; duplicates are associated with small GT. Diagnostic groups do not replace metric TP/FN counts.</p>"
    for kind in ERROR_TYPES:
        selected = [e for e in examples if e["error_type"] == kind]
        content += f"<h3>{esc(ERROR_LABELS[kind])}: {counts[kind]} events, {len(selected)} examples</h3>"
        for event in selected:
            caption = f"{event['image']} | GT: {event['ground_truth_class'] or 'N/A'} → PRED: {event['predicted_class'] or 'N/A'} | IoU={event['iou'] if event['iou'] != '' else 'N/A'}"
            content += figure(event["overlay"], caption)
    content += "<h2>Fixed images for model comparison</h2><p>Selected from ground truth only. Reuse sample_manifest.json for subsequent models.</p>"
    for sample in samples:
        content += figure(sample.get("comparison", sample["overlay"]), sample["image"])
    content += "<h2>Settings and provenance</h2><pre>" + esc(json.dumps(summary, ensure_ascii=False, indent=2)) + "</pre><h2>Files</h2><ul>"
    for path in sorted(output.iterdir()):
        if path.is_file() and path.suffix in {".csv", ".json", ".yaml"}:
            content += f'<li><a href="{quote(path.name)}">{esc(path.name)}</a></li>'
    document = '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Small-sign evaluation</title><style>body{font:16px system-ui;max-width:1200px;margin:auto;padding:24px;color:#182335}table{border-collapse:collapse}th,td{padding:10px;border:1px solid #ddd}figure{margin:20px 0}img{max-width:100%;height:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere}figcaption{padding:8px}</style>'
    (output / "index.html").write_text(document + content + "</ul></html>", encoding="utf-8")


def run_small_evaluation(cfg):
    cutoffs = _validate(cfg)
    cfg, root, checkpoint, expected = resolve_analysis(cfg, "small_evaluation")
    mode = cfg.small_evaluation.get("ground_truth", "artifact")
    if mode == "clean":
        source = read_json(analysis_manifest_path(root, cfg))
        cfg = _clean_config(cfg, source["checkpoint_sha256"])
    evaluation, small = cfg.evaluation, cfg.small_evaluation
    with analysis_stage(root, "small_evaluation", cfg) as output:
        data_yaml = prepare_analysis(cfg, expected, ground_truth=mode)
        subset = str(evaluation.split)
        actual_split = read_json(Path(data_yaml).parent / "split.json")
        dataset, _ = _load_validation_ground_truth(cfg.data.root, cfg.data.prepared_dir, subset)
        devices = _device_ids(evaluation.device)
        ap_confidence = float(evaluation.inference.score_threshold)
        confidence = min(ap_confidence, float(evaluation.conf))
        if len(devices) > 1:
            records, names = collect_predictions_multi_gpu(checkpoint, data_yaml, cfg, confidence,
                evaluation.inference.nms_iou, evaluation, evaluation.inference.max_detections)
        else:
            from src.inference import load_model
            model = load_model(checkpoint, cfg.model.backend)
            records, names = collect_predictions(model, data_yaml, cfg, confidence,
                evaluation.inference.nms_iou, evaluation, evaluation.inference.max_detections)
            del model
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        # Use source pixel boxes, not rounded YOLO labels, for exact area boundaries.
        gt_by_image = {image["id"]: [] for image in dataset["images"]}
        for annotation in dataset["annotations"]:
            x, y, w, h = annotation["bbox"]
            gt_by_image[annotation["image_id"]].append({"class_id": annotation["category_id"], "box": [x, y, x+w, y+h]})
        image_ids = {image["file_name"]: image["id"] for image in dataset["images"]}
        for record in records:
            record["ground_truths"] = gt_by_image[image_ids[record["image"]]]
        _, _, _, size_rows, gt_matches = operating_metrics(records, names, float(evaluation.conf), float(evaluation.match_iou), cutoffs)
        recall = {cutoff: (sum(t["detected"] for t in gt_matches if t["area_px2"] < cutoff) /
                          sum(t["area_px2"] < cutoff for t in gt_matches))
                  if any(t["area_px2"] < cutoff for t in gt_matches) else None for cutoff in cutoffs}
        predictions = coco_predictions_from_records(dataset, records, ap_confidence)
        metrics = log_small_object_metrics(dataset, predictions, output / "small_object_metrics.csv", None, cutoffs, recall)
        for row in metrics:
            row["tp"] = sum(t["detected"] for t in gt_matches if t["area_px2"] < row["area_cutoff_px2_exclusive"])
            row["fn"] = row["gt_bbox_count"] - row["tp"]
        write_csv(output / "small_object_metrics.csv", metrics)
        write_csv(output / "size_recall.csv", [r for r in size_rows if r["area_max_px2_exclusive"] is not None])
        write_csv(output / "ground_truth_matches.csv", gt_matches, ["image", "class_id", "area_px2", "detected"])
        events, contexts = small_error_events(records, names, float(evaluation.conf), float(evaluation.match_iou),
                                             float(small.localization_min_iou), int(small.small_area_px2))
        write_csv(output / "errors.csv", events, EVENT_FIELDS)
        examples = select_error_examples(events, int(small.examples_per_error), int(small.sample_seed))
        for i, event in enumerate(examples):
            record, matching = contexts[event["image"]]
            targets = [event["gt_index"]] if event["gt_index"] is not None else []
            indices = [p for p in (event["prediction_index"], event["matched_prediction_index"]) if p is not None]
            event = dict(event)
            event["overlay"] = f"errors/{event['error_type']}/{i+1:02d}.png"
            render_example(record, matching, names, output / event["overlay"],
                           f"{ERROR_LABELS[event['error_type']]} | {event['image']} | IoU={event['iou'] if event['iou'] != '' else 'N/A'}", targets, indices)
            examples[i] = event
        write_csv(output / "error_examples.csv", examples, (*EVENT_FIELDS, "overlay"))
        identity = {"evaluation_split": subset, "evaluation_split_sha256": split_hash(actual_split, subset),
                    "ground_truth_sha256": _digest({"images": dataset["images"], "annotations": dataset["annotations"], "categories": dataset["categories"]})}
        reference = Path(str(small.compare_to)).expanduser().resolve() if small.compare_to else None
        previous = read_json(Path(str(small.sample_manifest))) if small.sample_manifest else None
        if reference:
            baseline_manifest = read_json(reference / "sample_manifest.json")
            if previous is not None and previous != baseline_manifest:
                raise ValueError("sample_manifest and compare_to must select the same samples")
            previous = baseline_manifest
        manifest = sample_manifest(records, names, cutoffs, int(small.sample_count), int(small.sample_seed), identity, previous)
        write_json(output / "sample_manifest.json", manifest)
        source = read_json(analysis_manifest_path(root, cfg))
        summary = {**identity, "run_name": source["run_name"], "artifact_uri": source["artifact_uri"],
                   "source_run_id": source["run_id"], "checkpoint_sha256": source["checkpoint_sha256"],
                   "ground_truth_source": mode,
                   "training_annotation_preparation": source.get("training_annotation_preparation",
                       expected.get("preparation", {}) if expected is not None else None),
                   "evaluation_annotation_preparation": actual_split["preparation"],
                   "annotation_preparation": actual_split["preparation"],
                   "train_membership_verified": source.get("train_membership_verified", False),
                   "previously_used_for_model_selection": bool(set(actual_split["splits"][subset]) & set(expected["splits"].get("val", []))) if expected else None,
                   "evaluation_images": len(records), "confidence": float(evaluation.conf), "match_iou": float(evaluation.match_iou),
                   "ap_confidence": ap_confidence, "coco_max_detections": 100, "max_detections": int(evaluation.inference.max_detections),
                   "imgsz": int(evaluation.imgsz), "tile": evaluation.tile, "nms_iou": float(evaluation.inference.nms_iou),
                   "localization_min_iou": float(small.localization_min_iou), "small_area_px2": int(small.small_area_px2),
                   "map50_small": metrics[-1]["ap50"], "map50_95_small": metrics[-1]["ap50_95"], "recall_small": metrics[-1]["recall_small"],
                   "error_counts": {kind: sum(e["error_type"] == kind for e in events) for kind in ERROR_TYPES},
                   "sample_count": len(manifest["samples"]), "compare_to": str(reference) if reference else None}
        samples = []
        baseline = read_json(reference / "metrics.json") if reference else None
        if baseline and any(baseline.get(key) != value for key, value in identity.items()):
            raise ValueError("Comparison report has different split or ground truth")
        for i, sample in enumerate(manifest["samples"]):
            record, matching = contexts[sample["image"]]
            overlay = f"samples/{i+1:02d}.png"
            render_example(record, matching, names, output / overlay, f"{source['run_name']} | {sample['image']}",
                           [t["gt_index"] for t in sample["targets"]], crops=[t["crop"] for t in sample["targets"]])
            entry = {"image": sample["image"], "overlay": overlay}
            if reference:
                entry["comparison"] = f"comparisons/{i+1:02d}.png"
                labels = [f"{s['run_name']} | {s['artifact_uri']} | imgsz={s['imgsz']}, tile={s['tile']}, conf={s['confidence']}, IoU={s['match_iou']}, NMS={s['nms_iou']}" for s in (baseline, summary)]
                _comparison(reference / overlay, output / overlay, output / entry["comparison"], labels)
            samples.append(entry)
        write_csv(output / "fixed_samples.csv", samples, ["image", "overlay", "comparison"])
        write_json(output / "metrics.json", summary)
        from src.reporting import _evaluation_plots
        _evaluation_plots(output)
        render_small_report(output, summary, metrics, events, examples, samples)
        import wandb
        with wandb.init(project=source["project"], entity=source["entity"], mode=cfg.tracking.mode,
                        job_type="small-evaluate", group=source["run_id"], name=f"{source['run_name']}-small-{subset}-{output.name}",
                        dir=str(output), config=summary) as run:
            if source["artifact_uri"]:
                run.use_artifact(source["artifact_uri"].removeprefix("wandb://"), type="model")
            prefix = f"small_evaluation/{subset}/{cfg.analysis.variant}"
            values = {}
            for row in metrics:
                for field, key in (("ap50", "mAP50"), ("ap50_95", "mAP50-95"), ("recall_small", "Recall_small"),
                                   ("gt_bbox_count", "gt_count"), ("tp", "tp"), ("fn", "fn")):
                    if row[field] is not None:
                        values[f"{prefix}/area_lt_{row['area_cutoff_px2_exclusive']}/{key}"] = row[field]
            values.update({f"{prefix}/errors/{kind}": count for kind, count in summary["error_counts"].items()})
            if str(cfg.tracking.mode) != "disabled":
                values[f"{prefix}/error_examples"] = [wandb.Image(str(output / e["overlay"]), caption=e["error_type"]) for e in examples]
                values[f"{prefix}/fixed_samples"] = [wandb.Image(str(output / s.get("comparison", s["overlay"])), caption=s["image"]) for s in samples]
            run.log(values)
    print(f"Small-sign report: {output / 'index.html'}")
    return output
