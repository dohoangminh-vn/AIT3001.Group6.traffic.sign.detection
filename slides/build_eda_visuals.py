"""Rebuild slide illustrations from original annotations and EDA pair reports."""
import ast
import csv
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EDA = ROOT / "outputs" / "eda"
ASSETS = HERE / "assets"
COLORS = ("#0369a1", "#be185d")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def iou(a, b):
    x, y, w, h = a
    u, v, s, t = b
    intersection = max(0, min(x + w, u + s) - max(x, u)) * max(0, min(y + h, v + t) - max(y, v))
    return intersection / (w * h + s * t - intersection)


def dashed(draw, box, color, width=4, dash=15):
    x1, y1, x2, y2 = box
    for start, end in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)),
                       ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        distance = math.dist(start, end)
        for n in range(0, math.ceil(distance), dash * 2):
            points = [tuple(start[k] + (end[k] - start[k]) * min(z / distance, 1) for k in (0, 1))
                      for z in (n, n + dash)] if distance else [start, end]
            draw.line(points, fill=color, width=width)


def render(case, annotations, annotation_source="archive/za_traffic_2020/traffic_train/annotation.csv", filename_prefix="eda"):
    rows = []
    for prefix in ("first", "second"):
        row = annotations[int(case[f"{prefix}_source_row"]) - 2]
        expected = ast.literal_eval(case[f"{prefix}_bbox_xywh"])
        assert row["image_id"] == case["image_id"]
        assert int(row["category_id"]) == int(case[f"{prefix}_source_category_id"])
        assert tuple(ast.literal_eval(row["bbox"])) == tuple(expected)
        assert row["box_id"] == case[f"{prefix}_box_id"]
        rows.append(row)
    boxes = [tuple(map(float, ast.literal_eval(row["bbox"]))) for row in rows]
    assert abs(iou(*boxes) - float(case["iou"])) < 1e-10
    image_path = ROOT / "archive" / "za_traffic_2020" / "traffic_train" / "images" / rows[0]["file_name"]
    image = Image.open(image_path).convert("RGB")
    canvas = Image.new("RGB", (1000, 760), "#ffffff")
    top_height = round(1000 * image.height / image.width)
    canvas.paste(image.resize((1000, top_height), Image.Resampling.LANCZOS), (0, 0))
    left = min(b[0] for b in boxes)
    top = min(b[1] for b in boxes)
    right = max(b[0] + b[2] for b in boxes)
    bottom = max(b[1] + b[3] for b in boxes)
    zoom_y = top_height + 20
    zoom_h = 760 - zoom_y
    crop_h = max((bottom - top) * 1.9, (right - left) * 1.9 * zoom_h / 1000, 26)
    crop_w = crop_h * 1000 / zoom_h
    cx, cy = (left + right) / 2, (top + bottom) / 2
    x1 = max(0, min(image.width - crop_w, cx - crop_w / 2))
    y1 = max(0, min(image.height - crop_h, cy - crop_h / 2))
    crop = (math.floor(x1), math.floor(y1), math.ceil(x1 + crop_w), math.ceil(y1 + crop_h))
    canvas.paste(image.crop(crop).resize((1000, zoom_h), Image.Resampling.NEAREST), (0, zoom_y))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 26)
    dashed(draw, tuple(crop[k] * 1000 / image.width for k in range(4)), "#ffffff", 3, 9)

    def label(text, xy, color):
        x, y = xy
        bounds = draw.textbbox((x, y), text, font=font)
        draw.rectangle((x - 7, y - 4, bounds[2] + 8, bounds[3] + 5), fill=color)
        draw.text(xy, text, font=font, fill="white")

    label("Ảnh gốc, khung trắng: vùng phóng to", (16, 10), "#0f172a")
    label("Phóng to vùng kiểm tra", (16, zoom_y + 10), "#0f172a")
    for index, (x, y, w, h) in enumerate(boxes):
        scale = 1000 / image.width
        overview = (x * scale, y * scale, (x + w) * scale, (y + h) * scale)
        if index:
            dashed(draw, overview, COLORS[index], 2, 4)
        else:
            draw.rectangle(overview, outline=COLORS[index], width=3)
        sx, sy = 1000 / (crop[2] - crop[0]), zoom_h / (crop[3] - crop[1])
        zoom = ((x - crop[0]) * sx, zoom_y + (y - crop[1]) * sy,
                (x + w - crop[0]) * sx, zoom_y + (y + h - crop[1]) * sy)
        if index:
            dashed(draw, zoom, COLORS[index], 4, 16)
            label("B", (min(950, zoom[2] + 10), min(715, zoom[3] - 35)), COLORS[index])
        else:
            draw.rectangle(zoom, outline=COLORS[index], width=7)
            label("A", (max(10, zoom[0] - 40), max(zoom_y + 55, zoom[1] - 42)), COLORS[index])
    kind = "same" if rows[0]["category_id"] == rows[1]["category_id"] else "cross"
    filename = f"{filename_prefix}_{kind}_class_{case['image_id']}.png"
    canvas.save(ASSETS / filename, optimize=True)
    return dict(case, asset=f"assets/{filename}", image_file=rows[0]["file_name"],
                annotation_source=annotation_source,
                crop_xyxy=crop)


def main():
    same = read_csv(EDA / "same_class_overlap_pairs.csv") + read_csv(EDA / "same_class_overlap_050_to_075_pairs.csv")
    cross = read_csv(EDA / "cross_class_overlap_ge_050_pairs.csv")
    assert (len(same), len({r['image_id'] for r in same})) == (2487, 726)
    assert (len(cross), len({r['image_id'] for r in cross})) == (18, 13)
    annotations = read_csv(ROOT / "archive" / "za_traffic_2020" / "traffic_train" / "annotation.csv")
    selected = [next(r for r in source if r["image_id"] == str(image_id))
                for source, image_id in ((same, 10011), (same, 9023), (cross, 9738), (cross, 8887))]
    cases = [render(case, annotations) for case in selected]
    (ASSETS / "eda_overlap_cases.json").write_text(json.dumps({
        "scope": "Original annotations after exact same-class deduplication",
        "threshold": "IoU >= 0.50", "same_class": {"pairs": 2487, "images": 726},
        "cross_class": {"pairs": 18, "images": 13}, "cases": cases,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    for case in cases:
        print(case["asset"], "IoU=", case["iou"])

    low = read_csv(ROOT / "outputs/eda_low_iou_v1/low_iou_candidate_pairs.csv")
    assert len(low) == 14 and len({r['image_id'] for r in low}) == 12
    assert sum(r['tier'] == 'priority' for r in low) == 3
    assert sum(r['class_relation'] == 'same' for r in low) == 4
    source = "data/za_traffic_clean_iou050/effective_annotations.csv"
    cleaned = read_csv(ROOT / source)
    low_cases = [render(next(r for r in low if r['image_id'] == str(image_id)), cleaned, source, 'eda_low')
                 for image_id in (10342, 10168, 12149, 7146)]
    (ASSETS / "eda_low_iou_cases.json").write_text(json.dumps({
        "scope": "Cleaned snapshot, 9080 boxes / 4500 images", "threshold": "IoU < 0.50",
        "pairs": 14, "images": 12, "priority_pairs": 3, "extended_pairs": 11,
        "same_class_pairs": 4, "cross_class_pairs": 10, "cases": low_cases,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    for case in low_cases:
        print(case["asset"], "IoU=", case["iou"])


if __name__ == "__main__":
    main()
