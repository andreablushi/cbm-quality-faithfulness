"""The report: the tables and the figures of the finished runs of an experiment."""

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
from cbm_quality_faithfulness.evaluation.visualization.confidence_scatter import (
    plot_confidence_scatters,
)
from cbm_quality_faithfulness.evaluation.visualization.quality_scatter import (
    plot_quality_scatters,
)
from cbm_quality_faithfulness.evaluation.visualization.regularization_table import (
    plot_regularization_table,
)
from cbm_quality_faithfulness.paths import (
    COMPACTNESS_FILE,
    CONFIG_FILE,
    EVALUATE,
    QUALITY_FILE,
    REPORT,
)


def load_scores(experiment: Path) -> pd.DataFrame:
    """Return the scores of the evaluated runs of an experiment.

    Args:
        experiment: The folder of the experiment.

    Returns:
        scores: One row per model, one column per metric.
    """
    rows = []
    for file in sorted((experiment / EVALUATE).glob(f"*/{COMPACTNESS_FILE}")):
        config = OmegaConf.load(file.with_name(CONFIG_FILE))
        model = config.model
        rows.append(
            {
                "setting": f"{config.dataset.name}-{model.activation}"
                f"-l2_{model.l2_strength}-probe_l2_{model.probe_l2_strength}",
                "probe_l2_strength": model.probe_l2_strength,
                "corruption_rate": config.corruption_rate,
                "seed": config.seed,
                **json.loads(file.with_name(QUALITY_FILE).read_text()),
                **json.loads(file.read_text()),
            }
        )
    return pd.DataFrame(rows)


def write_report(experiment: Path) -> None:
    """Write the report of an experiment over again from its finished runs.

    Args:
        experiment: The folder of the experiment.
    """
    directory = experiment / REPORT
    directory.mkdir(parents=True, exist_ok=True)
    scores = load_scores(experiment)
    if scores.empty:
        print("no evaluated run yet")
        return
    scores.to_csv(directory / "metrics.csv", index=False)
    print(scores.to_string(index=False))
    if scores["probe_l2_strength"].nunique() > 1:
        plot_regularization_table(scores, directory)
    comparable = list_comparable_runs(scores)
    if not comparable:
        print(f"no correlation yet: it needs {MINIMUM_RUNS} runs at different rates")
        return
    correlations = correlate_quality_with_compactness(comparable)
    correlations.to_csv(directory / "correlations.csv", index=False)
    print(correlations.to_string(index=False))
    plot_quality_scatters(comparable, correlations, directory)
    plot_confidence_scatters(comparable, correlations, directory)
