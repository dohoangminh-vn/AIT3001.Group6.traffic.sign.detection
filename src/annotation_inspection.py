"""Read-only, low-IoU annotation candidate metrics and visual inspection export."""

import hashlib
import html
import json
import math
from collections import Counter, defaultdict

from src.annotation_cleaning import csv_text


POLICY = "low_iou_candidates_v1"
THRESHOLDS = {
    "iou_max_exclusive": 0.5,
    "ios_min_inclusive": 0.8,
    "priority_center_max_inclusive": 0.5,
    "extended_center_max_inclusive": 0.75,
    "dimension_ratio_max_inclusive": 2.0,
}
PAIR_FIELDS = [
    "image_id", "street_id", "iou", "ios", "center_distance", "width_ratio", "height_ratio",
    "tier", "reasons", "class_relation",
] + [f"{prefix}_{field}" for prefix in ("first", "second") for field in (
    "source_category_id", "class_name", "bbox_xywh", "box_id", "source_row",
)]
IMAGE_FIELDS = [
    "image_id", "street_id", "pair_count", "priority_pairs", "extended_pairs",
    "same_class_pairs", "cross_class_pairs", "iou_min", "iou_max", "ios_min", "ios_max",
    "center_distance_min", "center_distance_max",
]


def bbox_pair_metrics(first, second):
    """Return overlap and normalized center/size metrics for valid xywh boxes."""
    x, y, width, height = first
    u, v, other_width, other_height = second
    intersection = (max(0.0, min(x + width, u + other_width) - max(x, u))
                    * max(0.0, min(y + height, v + other_height) - max(y, v)))
    ios = intersection / min(width * height, other_width * other_height)
    distance = math.hypot(
        (x + width / 2 - u - other_width / 2) / min(width, other_width),
        (y + height / 2 - v - other_height / 2) / min(height, other_height),
    )
    width_ratio = max(width, other_width) / min(width, other_width)
    height_ratio = max(height, other_height) / min(height, other_height)
    return {"ios": ios, "center_distance": distance, "width_ratio": width_ratio, "height_ratio": height_ratio}


def candidate_metrics(first, second, iou):
    """Return metrics/reasons for a low-IoU xywh pair, or None when excluded."""
    if iou >= THRESHOLDS["iou_max_exclusive"]:
        return None
    metrics = bbox_pair_metrics(first, second)
    ios, distance = metrics["ios"], metrics["center_distance"]
    width_ratio, height_ratio = metrics["width_ratio"], metrics["height_ratio"]
    similar_size = max(width_ratio, height_ratio) <= THRESHOLDS["dimension_ratio_max_inclusive"]
    reasons = []
    if ios >= THRESHOLDS["ios_min_inclusive"]:
        reasons.append("high_ios")
    if similar_size and distance <= THRESHOLDS["priority_center_max_inclusive"]:
        reasons.append("close_center")
    tier = "priority" if reasons else "extended"
    if similar_size and distance <= THRESHOLDS["extended_center_max_inclusive"]:
        reasons.append("near_center")
    if not reasons:
        return None
    return {
        **metrics, "tier": tier, "reasons": ";".join(reasons),
    }


def candidate_detail_lines(pairs):
    """List every inspection pair in Markdown, with containment called out explicitly."""
    nested = [p for p in pairs if "high_ios" in p["reasons"].split(";")]
    close = [p for p in pairs if p["tier"] == "priority" and p not in nested]
    extended = [p for p in pairs if p["tier"] == "extended"]
    fully_contained = sum(p["ios"] == 1.0 for p in nested)
    lines = [
        "### Ưu tiên 1 — Box lồng / gần lồng nhau (IoS >= 0.8)", "",
        f"{len(nested)} pairs across {len({p['image_id'] for p in nested})} images; "
        f"{fully_contained} fully contained pairs (IoS = 1) within the IoU < 0.5 scope.", "",
        "IoS = 1 means the smaller box is fully inside the larger box. "
        "0.8 <= IoS < 1 means at least 80% of the smaller box is covered; "
        "it does not mean full containment. All rows below use the selected cleaned/input CSV.", "",
    ]
    for title, selected in ((None, nested), ("### Ưu tiên 2 — Box lệch tâm, center_distance <= 0.5", close),
                            ("### Ưu tiên 3 — Box lệch tâm mở rộng, center_distance <= 0.75", extended)):
        if title:
            lines.extend([title, "", f"{len(selected)} pairs.", ""])
        if not selected:
            lines.extend(["No qualifying pairs.", ""])
            continue
        lines.extend([
            "| Image ID | Box A / B | IoU | IoS | center_distance |",
            "|---:|---|---:|---:|---:|",
        ])
        for p in selected:
            lines.append(
                f"| {p['image_id']} | {p['first_box_id']} / {p['second_box_id']} | "
                f"{p['iou']:.6f} | {p['ios']:.6f} | {p['center_distance']:.6f} |")
        lines.append("")
    return lines


def _image_rows(pairs):
    grouped = defaultdict(list)
    for pair in pairs:
        grouped[pair["image_id"]].append(pair)
    rows = []
    for image_id, members in sorted(grouped.items(), key=lambda item: (int(item[0]), item[0])):
        row = {
            "image_id": image_id, "street_id": members[0]["street_id"], "pair_count": len(members),
            "priority_pairs": sum(p["tier"] == "priority" for p in members),
            "extended_pairs": sum(p["tier"] == "extended" for p in members),
            "same_class_pairs": sum(p["class_relation"] == "same" for p in members),
            "cross_class_pairs": sum(p["class_relation"] == "cross" for p in members),
        }
        for metric in ("iou", "ios", "center_distance"):
            row[f"{metric}_min"] = min(p[metric] for p in members)
            row[f"{metric}_max"] = max(p[metric] for p in members)
        rows.append(row)
    return rows


def _render_gallery(root, directory, images, pairs):
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    from review_annotations import _render_pair
    from visualize_image import _font

    by_image = defaultdict(list)
    for pair in pairs:
        by_image[pair["image_id"]].append(pair)
    font = _font(16, ImageFont)
    # Asset filenames use CSV row numbers, independent of user-supplied box IDs.
    for image_id, members in by_image.items():
        annotations = images[image_id]["annotations"]
        metadata = {(a["file_name"], a["width"], a["height"]) for a in annotations}
        if len(metadata) != 1 or not annotations[0]["file_name"]:
            raise ValueError(f"Inspection requires consistent file_name and image dimensions for image {image_id}")
        file_name, width, height = next(iter(metadata))
        image_path = root / "traffic_train" / "images" / file_name
        with Image.open(image_path) as opened:
            image = opened.convert("RGB")
        if image.size != (width, height):
            raise ValueError(f"Image dimensions disagree with CSV for image {image_id}")
        overview = ImageOps.contain(image, (1600, 1000), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(overview)
        candidate_rows = {p[f"{prefix}_source_row"] for p in members for prefix in ("first", "second")}
        for record in sorted(annotations, key=lambda a: a["source_row"] in candidate_rows):
            x, y, w, h = record["bbox"]
            sx, sy = overview.width / width, overview.height / height
            rectangle = (x * sx, y * sy, (x + w) * sx, (y + h) * sy)
            selected = record["source_row"] in candidate_rows
            color = "#d02040" if selected else "#888888"
            draw.rectangle(rectangle, outline=color, width=3 if selected else 1)
            if selected:
                draw.text((rectangle[0], max(0, rectangle[1] - 20)),
                          f"{record['box_id']} (row {record['source_row']})", fill=color, font=font,
                          stroke_width=1, stroke_fill="white")
        overview.save(directory / f"overview_{annotations[0]['source_row']}.png")
        records = {a["source_row"]: a for a in annotations}
        for pair in members:
            adapted = []
            for prefix in ("first", "second"):
                record = records[pair[f"{prefix}_source_row"]]
                adapted.append({**record, "row": {
                    "box_id": record["box_id"], "supercategory": record["class_name"],
                }})
            _render_pair(image, *adapted, directory / _pair_filename(pair))


def _pair_filename(pair):
    return f"pair_{pair['first_source_row']}_{pair['second_source_row']}.png"


def export_inspection(root, source, output_dir, images, pairs):
    """Write a standalone gallery and candidate tables; never generate decisions."""
    pairs.sort(key=lambda p: (p["tier"] != "priority", -p["ios"], p["center_distance"],
                             int(p["image_id"]), p["image_id"], p["first_source_row"], p["second_source_row"]))
    image_rows = _image_rows(pairs)
    counts = {
        "low_iou_candidate_pairs": len(pairs), "low_iou_candidate_images": len(image_rows),
        "low_iou_priority_pairs": sum(p["tier"] == "priority" for p in pairs),
        "low_iou_extended_pairs": sum(p["tier"] == "extended" for p in pairs),
        "low_iou_same_class_pairs": sum(p["class_relation"] == "same" for p in pairs),
        "low_iou_cross_class_pairs": sum(p["class_relation"] == "cross" for p in pairs),
    }
    for name, fields, rows in (("pairs", PAIR_FIELDS, pairs), ("images", IMAGE_FIELDS, image_rows)):
        (output_dir / f"low_iou_candidate_{name}.csv").write_text(csv_text(fields, rows), encoding="utf-8-sig")
    directory = output_dir / "inspection"
    directory.mkdir()
    metadata = {
        "policy": POLICY, "annotation_csv": str(source),
        "annotation_csv_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "data_root": str(root), "thresholds": THRESHOLDS, "counts": counts,
        "source_row_reference": "1-based input CSV line number, including the header",
        "center_distance_formula": "sqrt((dx/min(widths))^2 + (dy/min(heights))^2)",
        "dedup_policy": "exact image_id, category_id, xywh; keep first input row",
    }
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _render_gallery(root, directory, images, pairs)
    cards = []
    for pair in pairs:
        esc = lambda value: html.escape(str(value), quote=True)
        image_id = esc(pair["image_id"])
        overview_row = images[pair["image_id"]]["annotations"][0]["source_row"]
        labels = []
        for label, prefix in (("A", "first"), ("B", "second")):
            labels.append(
                f"{label}: box {esc(pair[prefix + '_box_id'])} · "
                f"class {pair[prefix + '_source_category_id']} — {esc(pair[prefix + '_class_name'])} · "
                f"row {pair[prefix + '_source_row']} · {esc(pair[prefix + '_bbox_xywh'])}")
        metrics = " · ".join(f"{name}={pair[name]:.6f}" for name in (
            "iou", "ios", "center_distance", "width_ratio", "height_ratio"))
        cards.append(
            f'<article data-tier="{pair["tier"]}" data-relation="{pair["class_relation"]}" '
            f'data-image="{image_id}"><h2>Ảnh {image_id} · '
            f'{"Ưu tiên" if pair["tier"] == "priority" else "Mở rộng"} · '
            f'{"Cùng class" if pair["class_relation"] == "same" else "Khác class"}</h2>'
            f'<p>{labels[0]}<br>{labels[1]}</p><p class="metrics">{metrics}</p>'
            f'<p>Lý do: {esc(pair["reasons"])}</p>'
            f'<a href="{_pair_filename(pair)}"><img loading="lazy" src="{_pair_filename(pair)}" '
            f'alt="Ảnh {image_id}: crop gốc, box A màu đỏ, box B màu xanh"></a>'
            '<details><summary>Xem toàn cảnh — box ứng viên màu đỏ, box khác màu xám</summary>'
            f'<a href="overview_{overview_row}.png"><img loading="lazy" src="overview_{overview_row}.png" '
            f'alt="Toàn cảnh ảnh {image_id}"></a></details></article>')
    table_rows = []
    for tier, label in (("priority", "Ưu tiên"), ("extended", "Mở rộng")):
        selected = [p for p in pairs if p["tier"] == tier]
        relations = Counter(p["class_relation"] for p in selected)
        table_rows.append(f"<tr><td>{label}</td><td>{len(selected)}</td>"
                          f"<td>{len({p['image_id'] for p in selected})}</td>"
                          f"<td>{relations['same']}</td><td>{relations['cross']}</td></tr>")
    page = '''<!doctype html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Inspect box có IoU thấp</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;max-width:1480px;margin:auto;padding:24px;color:#192333;background:#f5f7fa}
article,header{background:white;border:1px solid #dce1e8;border-radius:10px;padding:20px;margin-bottom:24px}
h1,h2{line-height:1.25}img{max-width:100%;height:auto}p{overflow-wrap:anywhere}
table{border-collapse:collapse}td,th{padding:8px 14px;border:1px solid #dce1e8;text-align:left}
.filters{position:sticky;top:0;background:#eaf0f7;padding:14px;display:flex;gap:16px;flex-wrap:wrap;z-index:1}
select,input{font:inherit;padding:6px;max-width:100%}summary{cursor:pointer;padding:12px 0}
.metrics{font-family:monospace}a{color:#164eac}[hidden]{display:none!important}
</style></head><body><header><h1>Inspect box nghi trùng có IoU thấp</h1>
'''
    page += (
        f'<p><strong>{len(pairs)} cặp / {len(image_rows)} ảnh</strong>. '
        'Ứng viên cần kiểm tra bằng ảnh; các chỉ số chưa xác nhận hai box là cùng một biển. '
        'Báo cáo không sửa annotation hoặc quyết định đã lưu.</p>'
        '<p>IoU &lt; 0.5. Ưu tiên: IoS ≥ 0.8 hoặc khoảng cách tâm ≤ 0.5 và tỷ lệ từng chiều ≤ 2. '
        'Mở rộng: các cặp còn lại có khoảng cách tâm ≤ 0.75 và tỷ lệ từng chiều ≤ 2. '
        'Nhánh IoS không giới hạn tỷ lệ kích thước.</p>'
        '<p>Khoảng cách tâm = sqrt((dx/min(widths))² + (dy/min(heights))²). '
        'IoS = intersection/min(areas). Dòng CSV tham chiếu file đầu vào, tính cả header.</p>'
        f'<p>Nguồn: {html.escape(str(source))}<br>SHA-256: '
        f'<code>{metadata["annotation_csv_sha256"]}</code></p>'
        '<p><a href="../low_iou_candidate_pairs.csv">CSV từng cặp</a> · '
        '<a href="../low_iou_candidate_images.csv">CSV từng ảnh</a> · '
        '<a href="metadata.json">Metadata</a> · <a href="../summary.md">EDA summary</a></p>'
        '<table><tr><th>Mức</th><th>Cặp</th><th>Ảnh</th><th>Cùng class</th><th>Khác class</th></tr>'
        + "".join(table_rows)
        + '</table><p>Số ảnh giữa các mức có thể trùng nhau.</p></header>'
        '<div class="filters"><label>Mức <select id="tier"><option value="">Tất cả</option>'
        '<option value="priority">Ưu tiên</option><option value="extended">Mở rộng</option></select></label>'
        '<label>Class <select id="relation"><option value="">Tất cả</option>'
        '<option value="same">Cùng class</option><option value="cross">Khác class</option></select></label>'
        '<label>Image ID <input id="image" type="search" placeholder="Nhập image ID"></label>'
        '<span id="visible" role="status" aria-live="polite"></span></div>'
        '<p id="empty" hidden>Không có cặp phù hợp bộ lọc.</p>'
        + "\n".join(cards)
    )
    page += '''<script>
const tier=document.getElementById('tier'), relation=document.getElementById('relation');
const image=document.getElementById('image'), cards=[...document.querySelectorAll('article')];
function filter(){
  const query=image.value.trim(); let count=0;
  for(const card of cards){
    const show=(!tier.value||card.dataset.tier===tier.value)
      &&(!relation.value||card.dataset.relation===relation.value)
      &&(!query||card.dataset.image.includes(query));
    card.hidden=!show; if(show)count++;
  }
  document.getElementById('visible').textContent=`Hiển thị ${count} / ${cards.length} cặp`;
  document.getElementById('empty').hidden=count!==0;
}
tier.addEventListener('change',filter); relation.addEventListener('change',filter);
image.addEventListener('input',filter); filter();
</script></body></html>'''
    (directory / "index.html").write_text(page, encoding="utf-8")
    return counts
