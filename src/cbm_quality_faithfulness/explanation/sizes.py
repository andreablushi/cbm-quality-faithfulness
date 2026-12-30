"""Measuring how large the faithful explanations of a model are."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from ccbm.cdf import per_instance_kstar, sample_idx
from ccbm.oracle import shrink
from ccbm.parallel import init_single_threaded_worker

from cbm_quality_faithfulness.architecture.cbm import ConceptBottleneckModel
from cbm_quality_faithfulness.configs.schema import ExplanationConfig

SIZES_FILE = "sizes.csv"

ALGORITHMS = {
    "activation": "TopK-Act",
    "weight": "TopK-Wei",
    "product": "TopK-Prod",
    "gs": "EA+",
    "ea": "EA",
}


def measure_ea_explanation_size(
    model: ConceptBottleneckModel, activations: np.ndarray, predicted: int
) -> int:
    """Return the size of the explanation EA finds from the full concept set.

    Args:
        model: The explained model.
        activations: The concept activations of one image.
        predicted: The class the model predicts for it.

    Returns:
        size: How many concepts the explanation holds.
    """
    return len(
        shrink(
            range(model.probe.k),
            model.weights,
            model.bias,
            predicted,
            activations,
            *model.activation_box,
            model.probe.groups,
        )
    )


def measure_every_explanation_size(
    model: ConceptBottleneckModel,
    activations: np.ndarray,
    explanation_config: ExplanationConfig,
) -> pd.DataFrame:
    """Return the explanation size every algorithm needs on drawn test images.

    Args:
        model: The explained model.
        activations: The concept activations of the test images.
        explanation_config: Which images are explained.

    Returns:
        sizes: One row per image, one column per key of `ALGORITHMS`, `ea` empty
            past its own images.
    """
    drawn = sample_idx(
        len(activations), explanation_config.instances, explanation_config.seed
    )
    activations = activations[drawn]
    predicted = model.predict_classes(activations)
    sizes = pd.DataFrame(
        per_instance_kstar(
            model.weights,
            model.bias,
            activations,
            predicted,
            model.probe.groups,
            model.activation_box,
            workers=explanation_config.workers,
        ),
        index=pd.Index(drawn, name="instance"),
    )
    with ProcessPoolExecutor(
        explanation_config.workers, initializer=init_single_threaded_worker
    ) as executor:
        ea_sizes = executor.map(
            partial(measure_ea_explanation_size, model),
            activations[: explanation_config.ea_instances],
            predicted[: explanation_config.ea_instances],
        )
        sizes["ea"] = pd.Series(
            list(ea_sizes), index=sizes.index[: explanation_config.ea_instances]
        ).astype("Int64")
    return sizes[list(ALGORITHMS)]
