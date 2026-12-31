"""The report: the tables and the figures of every finished run."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

from cbm_quality_faithfulness.evaluation.correlation import (
    MINIMUM_RUNS,
    correlate_quality_with_compactness,
    list_comparable_runs,
)
from cbm_quality_faithfulness.evaluation.visualization.compactness_curve import (
    plot_compactness_curves,
)
from cbm_quality_faithfulness.evaluation.visualization.correlation_grid import (
    plot_correlation_grids,
)
from cbm_quality_faithfulness.evaluation.visualization.quality_scatter import (
    plot_quality_scatters,
)
from cbm_quality_faithfulness.explanation.artifacts import Explanations
from cbm_quality_faithfulness.paths import (
    COMPACTNESS_FILE,
    CONFIG_FILE,
    EVALUATE,
    EXPLAIN,
    EXPLANATIONS_FILE,
    QUALITY_FILE,
    REPORT,
)


def load_explanations(output_root: Path) -> dict[tuple[str, str], Explanations]:
    """Return the explanations of every model.

    Args:
        output_root: Where every stage writes its runs.

    Returns:
        explanations: The explanations, by model and explainer.
    """
    return {
        (file.parent.parent.name, file.parent.name): Explanations.load(file.parent)
        for file in sorted((output_root / EXPLAIN).glob(f"*/*/{EXPLANATIONS_FILE}"))
    }


def load_scores(output_root: Path) -> pd.DataFrame:
    """Return the scores of every evaluated run.

    Args:
        output_root: Where every stage writes its runs.

    Returns:
        scores: One row per model and explainer, one column per metric.
    """
    rows = []
    for file in sorted((output_root / EVALUATE).glob(f"*/*/{COMPACTNESS_FILE}")):
        model = file.parent.parent
        config = OmegaConf.load(model / CONFIG_FILE)
        rows.append(
            {
                "setting": f"{config.dataset.name}-{config.model.activation}"
                f"-l2_{config.model.training.l2_strength}",
                "explainer": file.parent.name,
                **config.corruption,
                **json.loads((model / QUALITY_FILE).read_text()),
                **json.loads(file.read_text()),
            }
        )
    return pd.DataFrame(rows)


def write_report(output_root: Path) -> None:
    """Write the report over again from the finished runs.

    Args:
        output_root: Where every stage writes its runs.
    """
    directory = output_root / REPORT
    directory.mkdir(parents=True, exist_ok=True)
    plot_compactness_curves(load_explanations(output_root), directory)
    scores = load_scores(output_root)
    if scores.empty:
        print("no evaluated run yet")
        return
    scores.to_csv(directory / "metrics.csv", index=False)
    print(scores.to_string(index=False))
    comparable = list_comparable_runs(scores)
    if not comparable:
        print(f"no correlation yet: it needs {MINIMUM_RUNS} runs, clean and corrupted")
        return
    correlations = correlate_quality_with_compactness(comparable)
    correlations.to_csv(directory / "correlations.csv", index=False)
    print(correlations.to_string(index=False))
    plot_quality_scatters(comparable, correlations, directory)
    plot_correlation_grids(comparable, correlations, directory)
