"""Download a W&B best-model artifact before running the offline demo."""

import argparse

from src.video_demo import download_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", help="entity/project/run_<run_id>_model:best (or :vN)")
    parser.add_argument("--output", default="outputs/demo/model")
    args = parser.parse_args()
    print(f"Demo checkpoint: {download_model(args.artifact, args.output)}")


if __name__ == "__main__":
    main()
