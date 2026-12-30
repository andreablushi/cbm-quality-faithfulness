"""The explainer: which concepts are enough to guarantee a prediction."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from ccbm.cdf import sample_idx
from ccbm.experiments import minimal_heuristic_k, seed_orders
from ccbm.oracle import shrink
from ccbm.parallel import init_single_threaded_worker

from cbm_quality_faithfulness.configs import EvaluationConfig, ExplainerConfig
from cbm_quality_faithfulness.models.cbm import ConceptBottleneckModel


class Explainer:
    """An algorithm that grows an explanation from concept rankings, then shrinks it."""

    def __init__(self, explainer_config: ExplainerConfig) -> None:
        """Keep the steps the algorithm is made of.

        Args:
            explainer_config: Which algorithm explains the predictions.
        """
        self.rankings = explainer_config.rankings
        self.shrink = explainer_config.shrink

    def explain(
        self, model: ConceptBottleneckModel, activations: np.ndarray, predicted: int
    ) -> list[int]:
        """Return the smallest faithful explanation the algorithm finds.

        Args:
            model: The explained model.
            activations: The concept activations of one image.
            predicted: The class the model predicts for it.

        Returns:
            concepts: The indices of the concepts that guarantee the prediction.
        """
        size = model.probe.k
        problem = (
            model.weights,
            model.bias,
            predicted,
            activations,
            *model.box,
            model.probe.groups,
        )
        orders = seed_orders(model.weights, predicted, activations)
        explanations = [
            order[: minimal_heuristic_k(lambda k: frozenset(order[:k]), *problem, size)]
            for order in (orders[ranking] for ranking in self.rankings)
        ] or [range(size)]
        if self.shrink:
            explanations = [shrink(concepts, *problem) for concepts in explanations]
        return sorted(int(concept) for concept in min(explanations, key=len))

    def extract(
        self,
        model: ConceptBottleneckModel,
        activations: np.ndarray,
        evaluation_config: EvaluationConfig,
    ) -> pd.DataFrame:
        """Return the explanations of the predictions on drawn test images.

        Args:
            model: The explained model.
            activations: The concept activations of the test images.
            evaluation_config: Which images are explained.

        Returns:
            explanations: One row per image: its class, the size and the concepts.
        """
        drawn = sample_idx(
            len(activations), evaluation_config.instances, evaluation_config.seed
        )
        activations = activations[drawn]
        predicted = model.predict_classes(activations)
        with ProcessPoolExecutor(
            evaluation_config.workers, initializer=init_single_threaded_worker
        ) as executor:
            explanations = list(
                executor.map(
                    partial(self.explain, model), activations, predicted, chunksize=8
                )
            )
        return pd.DataFrame(
            {
                "predicted": predicted,
                "size": [len(concepts) for concepts in explanations],
                "concepts": [" ".join(map(str, concepts)) for concepts in explanations],
            },
            index=pd.Index(drawn, name="instance"),
        )
