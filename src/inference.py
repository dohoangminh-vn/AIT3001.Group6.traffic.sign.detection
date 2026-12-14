"""Backend selection and streamed Faster R-CNN inference in source coordinates."""

from pathlib import Path


def load_model(checkpoint, backend="yolo"):
    if backend == "fasterrcnn":
        return FasterRCNNPredictor(checkpoint)
    if backend != "yolo":
        raise ValueError(f"Unsupported inference backend: {backend}")
    import ultralytics
    settings = getattr(ultralytics, "settings", None)
    if settings is not None:
        settings.update({"wandb": False})
    return ultralytics.YOLO(str(checkpoint))


class FasterRCNNPredictor:
    """Expose the prediction interface consumed by the existing analysis stages."""

    def __init__(self, checkpoint):
        import torch
        from src.fasterrcnn import _build_model
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = _build_model(weights_name=None, anchor_sizes=state.get("anchor_sizes"))
        self.model.load_state_dict(state["model"])
        self.names = dict(enumerate(state.get("names", [str(index) for index in range(7)])))
        self.model.eval()

    def predict(self, source, imgsz=640, conf=0.001, iou=0.75, max_det=300,
                batch=1, device=0, half=False, tile=False, **kwargs):
        import cv2
        import numpy as np
        import torch
        from PIL import Image
        from torchvision.transforms.functional import to_tensor
        from ultralytics.engine.results import Results
        from src.preprocess import make_online_transform, letterbox_geometry, inverse_bbox_xyxy

        if tile is not False:
            raise ValueError("Faster R-CNN supports tile=false only")
        if int(batch) < 1 or int(imgsz) < 1:
            raise ValueError("batch and imgsz must be positive")
        selected = str(device)
        target = torch.device(selected if selected in {"cpu", "mps"} or selected.startswith("cuda:")
                              else f"cuda:{selected}")
        self.model.to(target)
        self.model.transform.min_size = (int(imgsz),)
        self.model.transform.max_size = int(imgsz)
        self.model.roi_heads.score_thresh = float(conf)
        self.model.roi_heads.nms_thresh = float(iou)
        self.model.roi_heads.detections_per_img = int(max_det)
        transform = make_online_transform(int(imgsz))
        paths = list(source)
        with torch.inference_mode():
            for offset in range(0, len(paths), int(batch)):
                originals, tensors, geometries = [], [], []
                for path in paths[offset:offset + int(batch)]:
                    with Image.open(path) as opened:
                        rgb = np.array(opened.convert("RGB"))
                    originals.append(rgb)
                    geometries.append(letterbox_geometry(rgb.shape[1], rgb.shape[0], int(imgsz)))
                    tensors.append(to_tensor(transform(image=rgb)["image"]).to(target))
                with torch.autocast(device_type=target.type, enabled=bool(half) and target.type == "cuda"):
                    outputs = self.model(tensors)
                for path, rgb, geometry, output in zip(paths[offset:offset + int(batch)], originals,
                                                       geometries, outputs, strict=True):
                    rows = []
                    for box, score, label in zip(output["boxes"].cpu().tolist(),
                                                  output["scores"].cpu().tolist(),
                                                  output["labels"].cpu().tolist(), strict=True):
                        if not 1 <= int(label) <= 7 or score < float(conf):
                            continue
                        x1, y1, x2, y2 = inverse_bbox_xyxy(box, geometry, rgb.shape[1], rgb.shape[0])
                        if x2 > x1 and y2 > y1:
                            rows.append([x1, y1, x2, y2, score, int(label) - 1])
                    yield Results(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), str(Path(path)),
                                  self.names,
                                  boxes=torch.tensor(rows, dtype=torch.float32).reshape(-1, 6))
