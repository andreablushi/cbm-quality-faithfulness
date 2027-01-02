"""Gather the finished runs of each experiment into its report's tables and figures."""

from __future__ import annotations

from pathlib import Path

import hydra
from omegaconf import DictConfig

from cbm_quality_faithfulness.evaluation.report import write_report
from cbm_quality_faithfulness.paths import EVALUATE


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(config: DictConfig) -> None:
    """Write the report of each experiment over again from its finished runs.

    Args:
        config: The config Hydra composed.
    """
    for runs in sorted(Path(config.output_root).glob(f"*/{EVALUATE}")):
        write_report(runs.parent)


if __name__ == "__main__":
    main()
