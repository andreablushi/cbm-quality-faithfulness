"""Gather every finished run into the report's tables and figures."""

from __future__ import annotations

from pathlib import Path

import hydra
from omegaconf import DictConfig

from cbm_quality_faithfulness.report.summary import (
    plot_every_compactness_curve,
    summarize_every_explanation_size,
    summarize_every_score,
)
from cbm_quality_faithfulness.runs.stage import REPORT


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(config: DictConfig) -> None:
    """Write the report over again from the finished runs.

    Args:
        config: The config Hydra composed.
    """
    output_root = Path(config.output_root)
    directory = output_root / REPORT
    directory.mkdir(parents=True, exist_ok=True)
    scores = summarize_every_score(output_root)
    sizes = summarize_every_explanation_size(output_root)
    scores.to_csv(directory / "scores.csv", index=False)
    sizes.to_csv(directory / "explanation_sizes.csv", index=False)
    plot_every_compactness_curve(output_root, directory)
    print(scores.to_string(index=False), sizes.to_string(index=False), sep="\n\n")


if __name__ == "__main__":
    main()
