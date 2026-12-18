"""Prepare a reusable FP32 or calibrated INT8 model before launching the demo."""

import argparse

from src.demo_model import prepare_openvino


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="outputs/demo/model/best.pt")
    parser.add_argument("--imgsz", type=int, choices=(320, 640, 960, 1280), default=640)
    parser.add_argument("--precision", choices=("fp32", "int8"), default="fp32")
    parser.add_argument("--data", help="Prepared data.yaml; INT8 calibration uses train only")
    parser.add_argument("--calibration-count", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(prepare_openvino(args.checkpoint, args.imgsz, precision=args.precision, data=args.data,
                           calibration_count=args.calibration_count, seed=args.seed))


if __name__ == "__main__":
    main()
