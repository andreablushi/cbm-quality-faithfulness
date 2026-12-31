"""Gather every finished run into the report's tables and figures."""

from __future__ import annotations

from pathlib import Path

import hydra
from omegaconf import DictConfig

from cbm_quality_faithfulness.evaluation.report import write_report


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(config: DictConfig) -> None:
    """Write the report over again from the finished runs.

    Args:
        config: The config Hydra composed.
    """
    write_report(Path(config.output_root))


if __name__ == "__main__":
    main()
