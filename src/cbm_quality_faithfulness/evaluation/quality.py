"""What is measured on a model, and how: the quality of its concepts and classes."""

from __future__ import annotations

import numpy as np
from ccbm.tables import concept_micro_f1, micro_f1
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.svm import LinearSVC

from cbm_quality_faithfulness.infer import Predictions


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
    seed: int,
) -> float:
    """Return the macro F1 of a linear SVM that predicts classes from concepts.

    Args:
        train_concepts: The concepts it is fitted on, equal rows merged into one.
        train_labels: Their classes.
        concepts: The concepts it is scored on.
        labels: Their classes.
        seed: The seed that fits the SVM.

    Returns:
        f1: The macro F1.
    """
    rows, counts = np.unique(
        np.column_stack([train_concepts, train_labels]), axis=0, return_counts=True
    )
    svm = LinearSVC(random_state=seed).fit(
        rows[:, :-1], rows[:, -1], sample_weight=counts
    )
    return f1_score(labels, svm.predict(concepts), average="macro", zero_division=0)


def measure_concept_f1(predictions: Predictions) -> float:
    """Return the micro F1 of the concepts, the likeliest of each group predicted.

    Args:
        predictions: What the model says of the images.

    Returns:
        f1: The micro F1.
    """
    return concept_micro_f1(
        predictions.concept_labels,
        predictions.concept_probabilities,
        predictions.groups,
    )


def measure_label_f1(predictions: Predictions) -> float:
    """Return the micro F1 of the classes.

    Args:
        predictions: What the model says of the images.

    Returns:
        f1: The micro F1.
    """
    return micro_f1(predictions.labels, predictions.predicted_labels)


def measure_concept_auc(predictions: Predictions) -> float:
    """Return the area under the ROC curve, averaged over the concepts that vary.

    Args:
        predictions: What the model says of the images.

    Returns:
        auc: The mean area, 0.5 for random concepts.
    """
    varying = np.ptp(predictions.concept_labels, axis=0) > 0
    return roc_auc_score(
        predictions.concept_labels[:, varying],
        predictions.concept_probabilities[:, varying],
    )


def measure_leakage(predictions: Predictions, seed: int) -> float:
    """Return LEAK, how much more the learned concepts tell of the class than true ones.

    Args:
        predictions: What the model says of the images.
        seed: The seed that fits the SVMs.

    Returns:
        leakage: 0 without leakage, 1 at most.
    """
    varying = np.flatnonzero(np.ptp(predictions.train_concept_labels, axis=0) > 0)
    correlations = np.corrcoef(
        predictions.train_concept_labels[:, varying].T, predictions.train_labels
    )[-1, :-1]
    order = varying[np.argsort(np.abs(correlations), kind="stable")]
    f1 = Parallel()(
        delayed(measure_svm_label_f1)(
            train_concepts[:, order[:count]],
            predictions.train_labels,
            concepts[:, order[:count]],
            predictions.labels,
            seed,
        )
        for train_concepts, concepts in (
            (predictions.train_activations, predictions.activations),
            (predictions.train_concept_labels, predictions.concept_labels),
        )
        for count in range(1, len(order) + 1)
    )
    learned_f1, true_f1 = np.reshape(f1, (2, -1))
    return np.maximum(learned_f1 - true_f1, 0).mean() / (1 - true_f1.mean())


def measure_disentanglement(learned_relevance: np.ndarray) -> float:
    """Return DIS, how close each learned concept is to telling of one true concept.

    Args:
        learned_relevance: How much each learned concept (row) tells of a true one.

    Returns:
        disentanglement: 0 when all tell of every concept equally, 1 at most.
    """
    relevance = learned_relevance[learned_relevance.any(axis=1)]
    shares = relevance / relevance.sum(axis=1, keepdims=True)
    logarithms = np.log(shares, where=shares > 0, out=np.zeros_like(shares))
    scores = 1 + (shares * logarithms).sum(axis=1) / np.log(shares.shape[1])
    return np.average(scores, weights=relevance.sum(axis=1))


def measure_impurity(
    learned_relevance: np.ndarray, true_relevance: np.ndarray
) -> float:
    """Return OIS, how far the learned concepts correlate unlike the true ones.

    Args:
        learned_relevance: How much each learned concept (row) tells of a true one.
        true_relevance: How much each true concept (row) tells of another true one.

    Returns:
        impurity: 0 when the correlations are those of the data.
    """
    gaps = learned_relevance - true_relevance
    return 2 / len(gaps) * np.square(gaps).sum()
