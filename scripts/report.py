"""Gather every finished evaluation into the report's table and figures."""

from __future__ import annotations

from pathlib import Path

import hydra
from omegaconf import DictConfig

from cbm_quality_faithfulness.paths import REPORT
from cbm_quality_faithfulness.report import (
    plot_every_compactness_curve,
    summarize_every_metric,
)


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(config: DictConfig) -> None:
    """Write the report over again from the finished evaluations.

    Args:
        config: The config Hydra composed.
    """
    output_root = Path(config.output_root)
    directory = output_root / REPORT
    directory.mkdir(parents=True, exist_ok=True)
    metrics = summarize_every_metric(output_root)
    metrics.to_csv(directory / "metrics.csv", index=False)
    plot_every_compactness_curve(output_root, directory)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
