"""Prepare a reusable FP32 model before launching the local video demo."""

import argparse

from src.demo_model import prepare_openvino


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="outputs/demo/model/best.pt")
    parser.add_argument("--imgsz", type=int, choices=(320, 640, 960, 1280), default=640)
    args = parser.parse_args()
    print(prepare_openvino(args.checkpoint, args.imgsz))


if __name__ == "__main__":
    main()
