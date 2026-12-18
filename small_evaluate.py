"""Evaluate small traffic signs and render reproducible comparison/error galleries."""

import hydra
from omegaconf import DictConfig

from src.small_evaluation import run_small_evaluation


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run_small_evaluation(cfg)


if __name__ == "__main__":
    main()
