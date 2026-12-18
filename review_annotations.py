"""Export cross-class overlap images and a portable CSV for human decisions."""

import argparse
import csv
import hashlib
import html
import io
import json
import math
import textwrap
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from src.annotation_cleaning import csv_text
from src.annotation_corrections import (
    CORRECTION_POLICY, DECISION_FIELDS, load_corrections, normalize_additional_pairs,
    record_key, review_pairs, review_records, text_hash,
)
from src.annotation_inspection import bbox_pair_metrics
from src.data import _read_annotation_data, _reuse_split, prepared_annotation_csv, resolve_data_root
from visualize_image import COLORS, _font


def _render_pair(image, first, second, output):
    """Use the same crop/scale in all three panels, including coincident boxes."""
    from PIL import ImageFont

    boxes = [record["bbox"] for record in (first, second)]
    left, top = min(box[0] for box in boxes), min(box[1] for box in boxes)
    right, bottom = max(box[0] + box[2] for box in boxes), max(box[1] + box[3] for box in boxes)
    margin = max(20, (right - left) * 0.5, (bottom - top) * 0.5)
    roi = (max(0, math.floor(left - margin)), max(0, math.floor(top - margin)),
           min(image.width, math.ceil(right + margin)), min(image.height, math.ceil(bottom + margin)))
    crop = image.crop(roi)
    thumbnail = ImageOps.contain(crop, (460, 400), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (1440, 510), "white")
    draw = ImageDraw.Draw(canvas)
    font = _font(17, ImageFont)
    for index, record in enumerate((None, first, second)):
        offset_x = index * 480 + (480 - thumbnail.width) // 2
        offset_y = 105 + (400 - thumbnail.height) // 2
        canvas.paste(thumbnail, (offset_x, offset_y))
        if record is None:
            draw.text((10, 10), "Original crop (no boxes)", fill="black", font=font)
            continue
        box_id = record["row"]["box_id"]
        draw.text((index * 480 + 10, 10), f"box_id={box_id} | category_id={record['category_id']}",
                  fill="black", font=font)
        # Wrap class names without shortening the stable ID or category.
        draw.multiline_text((index * 480 + 10, 36),
                            "\n".join(textwrap.wrap(record["row"]["supercategory"], width=43)),
                            fill="black", font=font)
        x, y, width, height = record["bbox"]
        scale_x, scale_y = thumbnail.width / crop.width, thumbnail.height / crop.height
        rectangle = (offset_x + (x - roi[0]) * scale_x, offset_y + (y - roi[1]) * scale_y,
                     offset_x + (x + width - roi[0]) * scale_x,
                     offset_y + (y + height - roi[1]) * scale_y)
        draw.rectangle(rectangle, outline=COLORS[index - 1], width=3)
    canvas.save(output)


def export_review(data_root, prepared_dir, patch_dir, output_dir, iou=0.5, *, refresh_report=False,
                  add_pairs=None):
    """Export, refresh, or extend a review while preserving existing human decisions."""
    from PIL import ImageFont

    root, prepared_dir = resolve_data_root(data_root), Path(prepared_dir).resolve()
    patch_dir, output_dir = Path(patch_dir).resolve(), Path(output_dir).resolve()
    requested_pairs = normalize_additional_pairs(add_pairs or [])
    if refresh_report and requested_pairs:
        raise ValueError("Use --add-pair to extend a review, or --refresh-report to refresh it")
    extending = bool(requested_pairs) and (patch_dir / "decisions.csv").is_file()
    if any(path == root or root in path.parents for path in (patch_dir, output_dir)):
        raise ValueError("Review outputs must be outside the source dataset")
    if patch_dir == output_dir or patch_dir in output_dir.parents or output_dir in patch_dir.parents:
        raise ValueError("Keep the portable patch directory separate from generated review images")
    for path in (patch_dir, output_dir):
        if not refresh_report and not extending and path.exists() and any(path.iterdir()):
            raise ValueError(f"Review destination is not empty; choose a new directory: {path}")
    existing_patch = load_corrections(patch_dir / "decisions.csv") if refresh_report or extending else None
    prepared = json.loads((prepared_dir / "split.json").read_text(encoding="utf-8"))
    preparation = prepared["preparation"]
    if preparation.get("annotation_corrections_policy"):
        raise ValueError("Export the review from the base dataset before manual corrections")
    source_hash = hashlib.sha256((root / "traffic_train" / "annotation.csv").read_bytes()).hexdigest()
    if source_hash != preparation["csv_sha256"]:
        raise ValueError("Prepared source CSV hash differs from the local dataset")
    images, names, _, raw, fields = _read_annotation_data(root)
    _reuse_split(images, prepared, source_hash)
    threshold = preparation.get("same_class_merge_iou")
    records = review_records(raw, threshold)
    base_hash = text_hash(csv_text(fields, [record["row"] for record in records]))
    if preparation.get("effective_csv_sha256"):
        prepared_annotation_csv(root, prepared_dir)
        if base_hash != preparation["effective_csv_sha256"]:
            raise ValueError("Prepared snapshot does not match the current cleaning policy")
    previous_pairs = existing_patch["manifest"].get("additional_review_pairs", []) if existing_patch else []
    additional_pairs = normalize_additional_pairs(previous_pairs + requested_pairs)
    pairs = review_pairs(records, iou, additional_pairs)
    candidates = {record_key(record): record for _, first, second, _ in pairs for record in (first, second)}
    manifest = {
        "policy": CORRECTION_POLICY, "source_csv_sha256": source_hash,
        "base_effective_csv_sha256": base_hash, "same_class_merge_iou": threshold,
        "review_iou": float(iou), "review_box_keys": [list(key) for key in sorted(candidates)],
        "split_manifest": {"preparation": {"csv_sha256": source_hash}, "splits": prepared["splits"]},
    }
    if additional_pairs:
        manifest["additional_review_pairs"] = additional_pairs
    previous_decisions = []
    if existing_patch is not None:
        old_pairs = review_pairs(records, iou, previous_pairs)
        old_candidates = {record_key(record): record for _, first, second, _ in old_pairs for record in (first, second)}
        expected_previous = {**manifest, "review_box_keys": [list(key) for key in sorted(old_candidates)]}
        if previous_pairs:
            expected_previous["additional_review_pairs"] = previous_pairs
        else:
            expected_previous.pop("additional_review_pairs", None)
        if existing_patch["manifest"] != expected_previous:
            raise ValueError("Cannot refresh a report for a different review; export a new decision package")
        reader = csv.DictReader(io.StringIO(existing_patch["csv_bytes"].decode("utf-8-sig"), newline=""))
        if reader.fieldnames != DECISION_FIELDS:
            raise ValueError("Existing decisions have unexpected columns")
        previous_decisions = list(reader)
        seen = set()
        for row in previous_decisions:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("Malformed existing decision row")
            key = int(row["image_id"]), int(row["box_id"])
            if key in seen or key not in old_candidates:
                raise ValueError("Existing decisions have duplicate or unknown box IDs")
            record = old_candidates[key]
            if int(row["category_id"]) != record["category_id"] or row["class_name"] != record["row"]["supercategory"]:
                raise ValueError("Existing decision original class differs from the base snapshot")
            seen.add(key)
        if seen != set(old_candidates):
            raise ValueError("Existing decisions must cover every previous review box")
    decisions = [dict(image_id=key[0], box_id=key[1], category_id=record["category_id"],
                      class_name=record["row"]["supercategory"], action="pending", new_category_id="", note="")
                 for key, record in sorted(candidates.items())]
    if previous_decisions:
        old_keys = {(int(row["image_id"]), int(row["box_id"])) for row in previous_decisions}
        decisions = previous_decisions + [row for row in decisions if (row["image_id"], row["box_id"]) not in old_keys]
    patch_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not refresh_report:
        decision_path = patch_dir / "decisions.csv"
        if existing_patch is None:
            decision_path.write_bytes(csv_text(DECISION_FIELDS, decisions).encode("utf-8-sig"))
        elif len(decisions) > len(previous_decisions):
            added_rows = decisions[len(previous_decisions):]
            added_csv = csv_text(DECISION_FIELDS, added_rows).split("\n", 1)[1].encode("utf-8")
            original = existing_patch["csv_bytes"]
            separator = b"" if original.endswith((b"\r", b"\n")) else b"\n"
            decision_path.write_bytes(original + separator + added_csv)
        if existing_patch is None or existing_patch["manifest"] != manifest:
            (patch_dir / "decisions.manifest.json").write_bytes(
                (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))

    by_image = defaultdict(list)
    for pair in pairs:
        by_image[pair[0]].append(pair)
    strong_image_ids = {image_id for image_id, _, _, overlap in pairs if overlap >= 0.75}
    lower_pairs = [pair for pair in pairs if float(iou) <= pair[3] < 0.75]
    below_threshold_pairs = [pair for pair in pairs if pair[3] < float(iou)]
    lower_image_ids = {pair[0] for pair in lower_pairs}
    selected_keys = {tuple(pair) for pair in additional_pairs}
    pair_rows = [dict(image_id=image_id, first_box_id=first["row"]["box_id"],
                      second_box_id=second["row"]["box_id"], iou=overlap,
                      iou_band="ge_075" if overlap >= 0.75 else "below_075" if overlap >= float(iou) else "additional",
                      image_has_strong_overlap=image_id in strong_image_ids,
                      explicitly_selected=(image_id, *sorted((record_key(first)[1], record_key(second)[1]))) in selected_keys,
                      class_relation="same" if first["category_id"] == second["category_id"] else "cross",
                      **bbox_pair_metrics(first["bbox"], second["bbox"]))
                 for image_id, first, second, overlap in pairs]
    (output_dir / "pairs.csv").write_bytes(csv_text(
        ["image_id", "first_box_id", "second_box_id", "iou", "iou_band", "image_has_strong_overlap",
         "explicitly_selected", "class_relation", "ios", "center_distance", "width_ratio", "height_ratio"],
        pair_rows).encode("utf-8-sig"))
    sections = []
    # Prioritize the highest-IoU images, while retaining stable IDs in every view.
    for image_id, image_pairs in by_image.items():
        with Image.open(root / "traffic_train" / "images" / images[image_id]["file_name"]) as opened:
            image = opened.convert("RGB")
        if image.size != (images[image_id]["width"], images[image_id]["height"]):
            raise ValueError(f"Image dimensions disagree with CSV for image {image_id}")
        overview = ImageOps.contain(image, (1600, 1000), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(overview)
        font = _font(16, ImageFont)
        for index, (key, record) in enumerate(sorted(candidates.items())):
            if key[0] != image_id:
                continue
            x, y, width, height = record["bbox"]
            sx, sy = overview.width / image.width, overview.height / image.height
            rectangle = (x * sx, y * sy, (x + width) * sx, (y + height) * sy)
            color = COLORS[index % len(COLORS)]
            draw.rectangle(rectangle, outline=color, width=2)
            draw.text((rectangle[0], max(0, rectangle[1] - 20)), str(key[1]), fill=color, font=font,
                      stroke_width=1, stroke_fill="white")
        overview_name = f"image_{image_id}.png"
        overview.save(output_dir / overview_name)
        strong_count = sum(pair[3] >= 0.75 for pair in image_pairs)
        lower_count = sum(float(iou) <= pair[3] < 0.75 for pair in image_pairs)
        extra_count = sum(pair[3] < float(iou) for pair in image_pairs)
        sections.append(f'<section id="image_{image_id}"><h2>Image {image_id}</h2>'
                        f'<p>{len(image_pairs)} pairs: {strong_count} with IoU &gt;= 0.75; '
                        f'{lower_count} with {float(iou):g} &lt;= IoU &lt; 0.75; '
                        f'{extra_count} explicitly selected below IoU {float(iou):g}.</p>'
                        f'<img src="{overview_name}" alt="Image {image_id} overview">')
        for _, first, second, overlap in image_pairs:
            pair_name = f"image_{image_id}_boxes_{first['row']['box_id']}_{second['row']['box_id']}.png"
            _render_pair(image, first, second, output_dir / pair_name)
            band = ("Explicitly selected pair" if overlap < float(iou) else "IoU &gt;= 0.75"
                    if overlap >= 0.75 else f"{float(iou):g} &lt;= IoU &lt; 0.75")
            css_class = "strong" if overlap >= 0.75 else "lower"
            metrics = bbox_pair_metrics(first["bbox"], second["bbox"])
            sections.append(f'<p class="{css_class}">Boxes {first["row"]["box_id"]} / '
                            f'{second["row"]["box_id"]} | IoU={overlap:.6f} | '
                            f'IoS={metrics["ios"]:.6f} | center_distance={metrics["center_distance"]:.6f} | {band}</p>'
                            f'<img src="{pair_name}" alt="Separate box comparison">')
        sections.append("</section>")
    categories = "".join(f"<li>{i}: {html.escape(name)}</li>" for i, name in enumerate(names, 1))
    lower_rows = "".join(
        f'<tr><td><a href="#image_{image_id}">{image_id}</a></td><td>{first["row"]["box_id"]}</td>'
        f'<td>{second["row"]["box_id"]}</td><td>{overlap:.6f}</td>'
        f'<td>{"yes" if image_id in strong_image_ids else "no"}</td></tr>'
        for image_id, first, second, overlap in lower_pairs)
    band_summary = (
        "<h2>Review coverage by pair IoU</h2><p>Every pair meeting the review threshold is included. "
        "Having a strong pair does not exclude lower-IoU pairs from that image. "
        '<a href="pairs.csv">Download the complete pair list</a>.</p>'
        "<table><tr><th>Band</th><th>Pairs</th><th>Images</th></tr>"
        f"<tr><td>IoU &gt;= 0.75</td><td>{sum(p[3] >= 0.75 for p in pairs)}</td><td>{len(strong_image_ids)}</td></tr>"
        f"<tr><td>{float(iou):g} &lt;= IoU &lt; 0.75</td><td>{len(lower_pairs)}</td><td>{len(lower_image_ids)}</td></tr>"
        f"<tr><td>Explicit selection below IoU {float(iou):g}</td><td>{len(below_threshold_pairs)}</td>"
        f"<td>{len({p[0] for p in below_threshold_pairs})}</td></tr>"
        f"<tr><td>All review pairs</td><td>{len(pairs)}</td><td>{len(by_image)}</td></tr></table>"
        f"<p>Images in both bands: {len(strong_image_ids & lower_image_ids)}. Image counts overlap.</p>"
        "<h3>Lower-IoU pairs, including images with a strong pair</h3>"
        "<table><tr><th>Image ID</th><th>First box ID</th><th>Second box ID</th><th>IoU</th>"
        f"<th>Image also has strong overlap</th></tr>{lower_rows}</table>")
    if additional_pairs:
        selected_rows = "".join(
            f'<tr><td><a href="#image_{row["image_id"]}">{row["image_id"]}</a></td>'
            f'<td>{row["first_box_id"]} / {row["second_box_id"]}</td><td>{row["class_relation"]}</td>'
            f'<td>{row["iou"]:.6f}</td><td>{row["ios"]:.6f}</td><td>{row["center_distance"]:.6f}</td></tr>'
            for row in pair_rows if row["explicitly_selected"])
        band_summary += (
            '<h2>Additional selected pairs</h2><p>Explicit selections can have low IoU or the same class. '
            'They use the same keep/delete/relabel decision workflow as the automatic candidates.</p>'
            '<table><tr><th>Image ID</th><th>Boxes</th><th>Class relation</th><th>IoU</th><th>IoS</th>'
            f'<th>center_distance</th></tr>{selected_rows}</table>')
    page = ("<!doctype html><html><head><meta charset='utf-8'><title>Annotation review</title>"
            "<style>body{font:16px sans-serif;max-width:1500px;margin:24px auto;padding:16px}"
            "img{max-width:100%;height:auto;border:1px solid #ddd}section{margin:40px 0}"
            "table{border-collapse:collapse}td,th{padding:8px;border:1px solid #bbb;text-align:left}"
            ".lower{background:#fff0cc;padding:10px}</style></head><body>"
            f"<h1>Annotation review</h1><p>{len(pairs)} pairs / {len(by_image)} images / "
            f"{len(candidates)} boxes; automatic cross-class IoU &gt;= {float(iou):g}, "
            f"plus {len(additional_pairs)} explicit pair selections.</p>"
            "<p>Edit decisions.csv in the separate patch directory. Match image_id and box_id. "
            "Each box has one decision even if shown in several pairs. Choose keep, delete, or relabel; "
            "only relabel uses new_category_id. Complete all pending rows before preparation. "
            "If two boxes describe one sign, delete the redundant annotation explicitly.</p>"
            + band_summary + f"<h2>Category IDs (source IDs, 1–7)</h2><ul>{categories}</ul>"
            + "\n".join(sections) + "</body></html>")
    (output_dir / "index.html").write_text(page, encoding="utf-8")
    print(f"Review: {len(pairs)} pairs / {len(by_image)} images; open {output_dir / 'index.html'}")
    print(f"Decisions: {patch_dir / 'decisions.csv'}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="archive/za_traffic_2020")
    parser.add_argument("--prepared-dir", required=True)
    parser.add_argument("--patch-dir", default="annotation_patches/cross_class_v1")
    parser.add_argument("--output-dir", default="outputs/annotation_review/cross_class_v1")
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--refresh-report", action="store_true",
                        help="Refresh images, pairs.csv and HTML for the same review; preserve decisions and manifest")
    parser.add_argument("--add-pair", type=int, nargs=3, action="append", metavar=("IMAGE_ID", "BOX_A", "BOX_B"),
                        help="Add an explicit pair, including same-class/low-IoU boxes; preserve previous decisions")
    args = parser.parse_args()
    export_review(args.data_root, args.prepared_dir, args.patch_dir, args.output_dir, args.iou,
                  refresh_report=args.refresh_report, add_pairs=args.add_pair)
