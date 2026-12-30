"""Gathering what the finished runs measured into tables and curves."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from ccbm.cdf import plot_cdf

from cbm_quality_faithfulness.architecture.cbm import ConceptBottleneckModel
from cbm_quality_faithfulness.explanation.sizes import ALGORITHMS, SIZES_FILE
from cbm_quality_faithfulness.runs.stage import EXPLAIN, RECORD_FILE, TRAIN
from cbm_quality_faithfulness.training.score import SCORES_FILE


def list_finished_runs(output_root: Path, stage: str) -> list[Path]:
    """Return the folder of every finished run of a stage.

    Args:
        output_root: Where every stage writes its runs.
        stage: The stage.

    Returns:
        runs: The folders, sorted by name.
    """
    return sorted(
        record.parent
        for record in (output_root / stage).glob(f"*/{RECORD_FILE}")
        if record.parent.suffix != ".partial"
    )


def summarize_every_score(output_root: Path) -> pd.DataFrame:
    """Return the scores of every trained model.

    Args:
        output_root: Where every stage writes its runs.

    Returns:
        scores: One row per model, one column per score.
    """
    return pd.DataFrame(
        {"model": run.name, **json.loads((run / SCORES_FILE).read_text())}
        for run in list_finished_runs(output_root, TRAIN)
    )


def summarize_every_explanation_size(output_root: Path) -> pd.DataFrame:
    """Return the mean explanation size of every model and algorithm.

    Args:
        output_root: Where every stage writes its runs.

    Returns:
        sizes: One row per model, set of images and algorithm, the smaller set being
            the one EA also explains.
    """
    rows = []
    for run in list_finished_runs(output_root, EXPLAIN):
        sizes = pd.read_csv(run / SIZES_FILE, index_col="instance")
        for explained in (sizes.drop(columns="ea"), sizes.dropna()):
            rows += [
                {
                    "model": run.name,
                    "instances": len(explained),
                    "algorithm": ALGORITHMS[name],
                    "mean_size": explained[name].mean(),
                    "std_size": explained[name].std(),
                }
                for name in explained
            ]
    return pd.DataFrame(rows)


def plot_every_compactness_curve(output_root: Path, directory: Path) -> None:
    """Draw the share of images explained within each size, one figure per model.

    Args:
        output_root: Where every stage writes its runs.
        directory: Where the figures are written.
    """
    for run in list_finished_runs(output_root, EXPLAIN):
        model = ConceptBottleneckModel.load(output_root / TRAIN / run.name)
        plot_cdf(
            pd.read_csv(run / SIZES_FILE),
            model.probe.k,
            directory / f"compactness_curve_{run.name}.pdf",
        )
