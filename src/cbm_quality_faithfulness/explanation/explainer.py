"""The explainer: which concepts are enough to guarantee a prediction."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from ccbm.cdf import sample_idx
from ccbm.experiments import minimal_heuristic_k, seed_orders
from ccbm.oracle import shrink
from ccbm.parallel import init_single_threaded_worker

from cbm_quality_faithfulness.configs import ExplainerConfig, ExplanationConfig
from cbm_quality_faithfulness.explanation.artifacts import Explanations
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

    def extract_explanations(
        self,
        model: ConceptBottleneckModel,
        activations: np.ndarray,
        groups: list[np.ndarray],
        explanation_config: ExplanationConfig,
    ) -> Explanations:
        """Return the explanations of the predictions on drawn test images.

        Args:
            model: The explained model.
            activations: The concept activations of the test images.
            groups: The mutually exclusive concepts of the dataset.
            explanation_config: Which images are explained.

        Returns:
            explanations: The concepts that guarantee each prediction.
        """
        drawn = sample_idx(
            len(activations), explanation_config.instances, explanation_config.seed
        )
        activations = activations[drawn]
        predicted = model.predict_classes(activations)
        with ProcessPoolExecutor(
            explanation_config.workers, initializer=init_single_threaded_worker
        ) as executor:
            concepts = list(
                executor.map(
                    partial(self.explain, model), activations, predicted, chunksize=8
                )
            )
        return Explanations(
            instances=drawn.tolist(),
            predicted=predicted.tolist(),
            concepts=concepts,
            concept_count=model.probe.k,
            groups=[group.tolist() for group in groups],
        )
