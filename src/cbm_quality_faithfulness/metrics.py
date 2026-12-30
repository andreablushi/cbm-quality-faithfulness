"""What is measured on a model, and how: concept quality and explanation size."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ccbm.tables import concept_micro_f1, micro_f1
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.svm import LinearSVC


@dataclass(frozen=True)
class Inference:
    """What a model says of the test images, beside the truth.

    Attributes:
        groups: The mutually exclusive concepts of the dataset.
        concept_labels: The true concepts, one column per concept.
        concept_probabilities: The probabilities the model gives them.
        activations: The concept activations its linear layer reads.
        labels: The true classes.
        predicted_labels: The classes the model predicts.
        explanation_sizes: How many concepts each explanation holds.
        train_concept_labels: The true concepts of the training images.
        train_activations: Their concept activations.
        train_labels: Their true classes.
        learned_relevance: How much each learned concept (row) tells of a true one.
        true_relevance: How much each true concept (row) tells of another true one.
    """

    groups: list[np.ndarray]
    concept_labels: np.ndarray
    concept_probabilities: np.ndarray
    activations: np.ndarray
    labels: np.ndarray
    predicted_labels: np.ndarray
    explanation_sizes: np.ndarray
    train_concept_labels: np.ndarray
    train_activations: np.ndarray
    train_labels: np.ndarray
    learned_relevance: np.ndarray
    true_relevance: np.ndarray


def measure_concept_relevance(
    concepts: np.ndarray, concept_labels: np.ndarray, seed: int
) -> np.ndarray:
    """Return how much each concept helps a random forest predict each true one.

    Args:
        concepts: The concepts the forests read, one column per concept.
        concept_labels: The true concepts they predict, those that never vary left out.
        seed: The seed that grows the forests.

    Returns:
        relevance: One row per concept read, one column per concept predicted.
    """
    varying = np.ptp(concept_labels, axis=0) > 0
    return np.column_stack(
        [
            RandomForestClassifier(random_state=seed)
            .fit(concepts[:, varying], concept_label)
            .feature_importances_
            for concept_label in concept_labels[:, varying].T
        ]
    )


def measure_svm_label_f1(
    train_concepts: np.ndarray,
    train_labels: np.ndarray,
    concepts: np.ndarray,
    labels: np.ndarray,
) -> float:
    """Return the macro F1 of a linear SVM that predicts classes from concepts.

    Args:
        train_concepts: The concepts it is fitted on, equal rows merged into one.
        train_labels: Their classes.
        concepts: The concepts it is scored on.
        labels: Their classes.

    Returns:
        f1: The macro F1.
    """
    rows, counts = np.unique(
        np.column_stack([train_concepts, train_labels]), axis=0, return_counts=True
    )
    svm = LinearSVC().fit(rows[:, :-1], rows[:, -1], sample_weight=counts)
    return f1_score(labels, svm.predict(concepts), average="macro", zero_division=0)


def measure_concept_f1(inference: Inference) -> float:
    """Return the micro F1 of the concepts, the likeliest of each group predicted.

    Args:
        inference: What the model says of the test images.

    Returns:
        f1: The micro F1.
    """
    return concept_micro_f1(
        inference.concept_labels, inference.concept_probabilities, inference.groups
    )


def measure_label_f1(inference: Inference) -> float:
    """Return the micro F1 of the classes.

    Args:
        inference: What the model says of the test images.

    Returns:
        f1: The micro F1.
    """
    return micro_f1(inference.labels, inference.predicted_labels)


def measure_concept_auc(inference: Inference) -> float:
    """Return the area under the ROC curve, averaged over the concepts that vary.

    Args:
        inference: What the model says of the test images.

    Returns:
        auc: The mean area, 0.5 for random concepts.
    """
    varying = np.ptp(inference.concept_labels, axis=0) > 0
    return roc_auc_score(
        inference.concept_labels[:, varying],
        inference.concept_probabilities[:, varying],
    )


def measure_leakage(inference: Inference) -> float:
    """Return LEAK, how much more the learned concepts tell of the class than true ones.

    Args:
        inference: What the model says of the test images.

    Returns:
        leakage: 0 without leakage, 1 at most.
    """
    varying = np.flatnonzero(np.ptp(inference.train_concept_labels, axis=0) > 0)
    correlations = np.corrcoef(
        inference.train_concept_labels[:, varying].T, inference.train_labels
    )[-1, :-1]
    order = varying[np.argsort(np.abs(correlations), kind="stable")]
    f1 = Parallel()(
        delayed(measure_svm_label_f1)(
            train_concepts[:, order[:count]],
            inference.train_labels,
            concepts[:, order[:count]],
            inference.labels,
        )
        for train_concepts, concepts in (
            (inference.train_activations, inference.activations),
            (inference.train_concept_labels, inference.concept_labels),
        )
        for count in range(1, len(order) + 1)
    )
    learned_f1, true_f1 = np.reshape(f1, (2, -1))
    return np.maximum(learned_f1 - true_f1, 0).mean() / (1 - true_f1.mean())


def measure_disentanglement(inference: Inference) -> float:
    """Return DIS, how close each learned concept is to telling of one true concept.

    Args:
        inference: What the model says of the test images.

    Returns:
        disentanglement: 0 when all tell of every concept equally, 1 at most.
    """
    relevance = inference.learned_relevance[inference.learned_relevance.any(axis=1)]
    shares = relevance / relevance.sum(axis=1, keepdims=True)
    logarithms = np.log(shares, where=shares > 0, out=np.zeros_like(shares))
    scores = 1 + (shares * logarithms).sum(axis=1) / np.log(shares.shape[1])
    return np.average(scores, weights=relevance.sum(axis=1))


def measure_impurity(inference: Inference) -> float:
    """Return OIS, how far the learned concepts correlate unlike the true ones.

    Args:
        inference: What the model says of the test images.

    Returns:
        impurity: 0 when the correlations are those of the data.
    """
    gaps = inference.learned_relevance - inference.true_relevance
    return 2 / len(gaps) * np.square(gaps).sum()


def measure_mean_explanation_size(inference: Inference) -> float:
    """Return how many concepts an explanation holds on average.

    Args:
        inference: What the model says of the test images.

    Returns:
        size: The mean size.
    """
    return inference.explanation_sizes.mean()


def measure_explanation_size_deviation(inference: Inference) -> float:
    """Return how much the explanations vary in size.

    Args:
        inference: What the model says of the test images.

    Returns:
        deviation: The standard deviation of the sizes.
    """
    return inference.explanation_sizes.std(ddof=1)


METRICS = {
    "concept_f1": measure_concept_f1,
    "label_f1": measure_label_f1,
    "concept_auc": measure_concept_auc,
    "leakage": measure_leakage,
    "disentanglement": measure_disentanglement,
    "impurity": measure_impurity,
    "explanation_size": measure_mean_explanation_size,
    "explanation_size_deviation": measure_explanation_size_deviation,
}
