"""What is measured on a model, and how: the quality of its concepts and classes."""

from __future__ import annotations

import numpy as np
from ccbm.tables import concept_micro_f1, micro_f1
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

from cbm_quality_faithfulness.infer import Predictions

TARGETS_PER_FOREST = 40


def measure_svm_label_f1(
    train_concepts: np.ndarray,
    train_labels: np.ndarray,
    concepts: np.ndarray,
    labels: np.ndarray,
    seed: int,
) -> float:
    """Return the macro F1 of a balanced linear SVM that predicts classes from concepts.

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
    svm = LinearSVC(class_weight="balanced", random_state=seed).fit(
        rows[:, :-1], rows[:, -1], sample_weight=counts
    )
    return f1_score(labels, svm.predict(concepts), average="macro", zero_division=0)


def measure_forest_aucs(
    train_concept: np.ndarray,
    train_targets: np.ndarray,
    concept: np.ndarray,
    targets: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Return how well a random forest predicts true concepts from a single concept.

    Args:
        train_concept: The concept it is fitted on, a single column.
        train_targets: The true concepts it predicts, one column per concept.
        concept: The concept it is scored on.
        targets: The true concepts beside it.
        seed: The seed that grows the forest.

    Returns:
        aucs: The area under the ROC curve of each true concept.
    """
    forest = RandomForestClassifier(random_state=seed).fit(train_concept, train_targets)
    probabilities = np.column_stack(
        [column[:, 1] for column in forest.predict_proba(concept)]
    )
    return roc_auc_score(targets, probabilities, average=None)


def measure_concept_purity(
    concepts: np.ndarray, concept_labels: np.ndarray, labels: np.ndarray, seed: int
) -> np.ndarray:
    """Return how well each concept, on its own, predicts each true one.

    Args:
        concepts: The concepts the forests read, one column per concept.
        concept_labels: The true concepts they predict.
        labels: The classes of the images, each split alike.
        seed: The seed that splits the images and grows the forests.

    Returns:
        purity: One row per concept read, one column per concept predicted.
    """
    train, test = train_test_split(
        np.arange(len(labels)), test_size=0.2, random_state=seed, stratify=labels
    )
    chunks = np.array_split(
        concept_labels, -(-concept_labels.shape[1] // TARGETS_PER_FOREST), axis=1
    )
    aucs = Parallel()(
        delayed(measure_forest_aucs)(
            concept[train, None],
            chunk[train],
            concept[test, None],
            chunk[test],
            seed,
        )
        for concept in concepts.T
        for chunk in chunks
    )
    return np.concatenate(aucs).reshape(concepts.shape[1], -1)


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


def measure_concept_confidence(predictions: Predictions) -> float:
    """Return how sure the model is of its concepts, a group or a yes or no each.

    Args:
        predictions: What the model says of the images.

    Returns:
        confidence: The mean probability of the likeliest value, 1 at most.
    """
    probabilities = predictions.concept_probabilities
    grouped = [concept for group in predictions.groups for concept in group]
    ungrouped = np.delete(probabilities, grouped, axis=1)
    return np.mean(
        [
            *(
                probabilities[:, group].max(axis=1).mean()
                for group in predictions.groups
                if len(group) > 1
            ),
            *np.maximum(ungrouped, 1 - ungrouped).mean(axis=0),
        ]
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
        seed: The seed that splits the test images and fits the SVMs.

    Returns:
        leakage: 0 without leakage, 1 at most.
    """
    varying = np.flatnonzero(np.ptp(predictions.train_concept_labels, axis=0) > 0)
    correlations = np.corrcoef(
        predictions.train_concept_labels[:, varying].T, predictions.train_labels
    )[-1, :-1]
    order = varying[np.argsort(np.abs(correlations), kind="stable")]
    labels = predictions.labels
    train, test = train_test_split(
        np.arange(len(labels)), train_size=0.7, random_state=seed, stratify=labels
    )
    f1 = Parallel()(
        delayed(measure_svm_label_f1)(
            concepts[np.ix_(train, order[:count])],
            labels[train],
            concepts[np.ix_(test, order[:count])],
            labels[test],
            seed,
        )
        for concepts in (predictions.activations, predictions.concept_labels)
        for count in range(1, len(order) + 1)
    )
    learned_f1, true_f1 = np.reshape(f1, (2, -1))
    return np.maximum(learned_f1 - true_f1, 0).mean() / (1 - true_f1.mean())


def measure_disentanglement(predictions: Predictions, seed: int) -> float:
    """Return DIS, how close each learned concept is to telling of one true concept.

    Args:
        predictions: What the model says of the images.
        seed: The seed that draws the images and grows the boosted trees.

    Returns:
        disentanglement: 0 when all tell of every concept equally, 1 at most.
    """
    activations, _, concept_labels, _ = train_test_split(
        predictions.activations,
        predictions.concept_labels,
        train_size=0.7,
        random_state=seed,
        stratify=predictions.labels,
    )
    models = Parallel()(
        delayed(GradientBoostingClassifier(random_state=seed).fit)(activations, target)
        for target in concept_labels.T
        if np.ptp(target) > 0
    )
    relevance = np.column_stack([model.feature_importances_ for model in models])
    relevance = relevance[relevance.any(axis=1)]
    shares = relevance / relevance.sum(axis=1, keepdims=True)
    logarithms = np.log(shares, where=shares > 0, out=np.zeros_like(shares))
    scores = 1 + (shares * logarithms).sum(axis=1) / np.log(shares.shape[1])
    return np.average(scores, weights=relevance.sum(axis=1))


def measure_impurity(predictions: Predictions, seed: int) -> float:
    """Return OIS, how far the learned concepts tell of each other unlike the true ones.

    Args:
        predictions: What the model says of the images.
        seed: The seed that splits the images and grows the forests.

    Returns:
        impurity: 0 when they tell of each other as the true ones do, 1 at most.
    """
    varying = np.ptp(predictions.concept_labels, axis=0) > 0
    concept_labels = predictions.concept_labels[:, varying]
    learned, true = (
        measure_concept_purity(concepts, concept_labels, predictions.labels, seed)
        for concepts in (predictions.activations[:, varying], concept_labels)
    )
    return 2 / len(true) * np.linalg.norm(learned - true)
