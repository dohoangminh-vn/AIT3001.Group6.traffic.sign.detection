"""Image tiling and prediction merging helpers for small-object detection."""


def compute_tile_windows(width, height, tile_size=640, overlap=0.2):
    """Return overlapping (x1, y1, x2, y2) crop windows covering the full image."""
    width = int(width)
    height = int(height)
    tile_size = int(tile_size)
    overlap = float(overlap)
    if width <= 0 or height <= 0 or tile_size <= 0:
        raise ValueError("Image dimensions and tile_size must be positive")
    if not 0.0 <= overlap < 1.0:
        raise ValueError("Tiling overlap must be in [0, 1)")

    stride = max(1, int(round(tile_size * (1.0 - overlap))))

    def _axis_starts(length):
        if length <= tile_size:
            return [(0, length)]
        starts = list(range(0, length - tile_size + 1, stride))
        last_start = length - tile_size
        if not starts or starts[-1] != last_start:
            starts.append(last_start)
        return [(start, start + tile_size) for start in starts]

    windows = []
    for y1, y2 in _axis_starts(height):
        for x1, x2 in _axis_starts(width):
            windows.append((x1, y1, x2, y2))
    return windows


def crop_tile_image(image_np, window, tile_size=640, fill=(114, 114, 114)):
    """Crop one window and pad bottom/right to (tile_size, tile_size) if needed."""
    import numpy as np

    x1, y1, x2, y2 = window
    tile_size = int(tile_size)
    crop = image_np[y1:y2, x1:x2]
    crop_h, crop_w = crop.shape[:2]
    if crop_h == tile_size and crop_w == tile_size:
        return np.ascontiguousarray(crop)
    canvas = np.empty((tile_size, tile_size, crop.shape[2]), dtype=crop.dtype)
    canvas[:, :] = fill
    canvas[:crop_h, :crop_w] = crop
    return canvas


def crop_tile_boxes(boxes_xyxy, labels, window, min_visibility=0.2):
    """Clip xyxy boxes to a tile window and translate to tile-local coordinates."""
    wx1, wy1, wx2, wy2 = map(float, window)
    min_visibility = float(min_visibility)
    kept_boxes = []
    kept_labels = []
    for box, label in zip(boxes_xyxy, labels):
        bx1, by1, bx2, by2 = map(float, box)
        orig_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        if orig_area <= 0.0:
            continue
        cx1 = max(wx1, min(wx2, bx1))
        cy1 = max(wy1, min(wy2, by1))
        cx2 = max(wx1, min(wx2, bx2))
        cy2 = max(wy1, min(wy2, by2))
        inter_w = cx2 - cx1
        inter_h = cy2 - cy1
        if inter_w <= 1.0 or inter_h <= 1.0:
            continue
        if (inter_w * inter_h) / orig_area < min_visibility:
            continue
        kept_boxes.append([cx1 - wx1, cy1 - wy1, cx2 - wx1, cy2 - wy1])
        kept_labels.append(int(label))
    return kept_boxes, kept_labels


def merge_tile_predictions(
    tile_outputs,
    windows,
    orig_width,
    orig_height,
    *,
    nms_iou=0.75,
    score_threshold=0.001,
    max_detections=300,
):
    """Map tile detections to original coordinates and run class-wise NMS."""
    import torch
    from torchvision.ops import batched_nms

    all_boxes = []
    all_scores = []
    all_labels = []
    orig_width = float(orig_width)
    orig_height = float(orig_height)
    score_threshold = float(score_threshold)

    for output, (wx1, wy1, _, _) in zip(tile_outputs, windows):
        boxes = output["boxes"].detach().cpu()
        scores = output["scores"].detach().cpu()
        labels = output["labels"].detach().cpu()
        if boxes.numel() == 0:
            continue
        keep = scores >= score_threshold
        if not torch.any(keep):
            continue
        boxes = boxes[keep].clone()
        scores = scores[keep]
        labels = labels[keep]

        boxes[:, [0, 2]] = (boxes[:, [0, 2]] + float(wx1)).clamp(0.0, orig_width)
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] + float(wy1)).clamp(0.0, orig_height)
        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        if not torch.any(valid):
            continue
        all_boxes.append(boxes[valid])
        all_scores.append(scores[valid])
        all_labels.append(labels[valid])

    if not all_boxes:
        return (
            torch.zeros((0, 4), dtype=torch.float32),
            torch.zeros((0,), dtype=torch.float32),
            torch.zeros((0,), dtype=torch.int64),
        )

    merged_boxes = torch.cat(all_boxes, dim=0)
    merged_scores = torch.cat(all_scores, dim=0)
    merged_labels = torch.cat(all_labels, dim=0)
    keep_idx = batched_nms(merged_boxes, merged_scores, merged_labels, float(nms_iou))
    keep_idx = keep_idx[: int(max_detections)]
    return merged_boxes[keep_idx], merged_scores[keep_idx], merged_labels[keep_idx]

