"""
Uncertainty & Confidence Metrics Module
=========================================
Computes classification entropy, novelty scores, and feature
contribution explanations for probabilistic categorization.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from .features import PhysicsFeatures
from .reference import ReferenceComparison


@dataclass
class UncertaintyMetrics:
    """Uncertainty metrics for a single object."""
    object_id: str
    classification_entropy: float
    novelty_score: float
    explanation: Dict[str, float]  # feature_name -> contribution
    does_not_fit: bool  # True if high entropy


class UncertaintyEstimator:
    """
    Computes uncertainty and interpretability metrics for
    probabilistic categorization.

    Metrics:
    - Classification entropy: Shannon entropy of probability vector.
    - Novelty score: minimum sigma-distance to any reference population.
    - Explanation vector: feature importance for each hypothesis.
    - Unknown flagging: if entropy > threshold, flag as not fitting
      existing categories.
    """

    def __init__(
        self,
        entropy_threshold: float = 0.8,
    ):
        """
        Initialize uncertainty estimator.

        Args:
            entropy_threshold: Normalized entropy (0-1) above which
                object is flagged as not fitting existing categories.
                0.8 means 80% of maximum possible entropy.
        """
        self.entropy_threshold = entropy_threshold

    def compute(
        self,
        probabilities: Dict[str, float],
        comparison: ReferenceComparison,
        features: PhysicsFeatures,
        object_id: str,
    ) -> UncertaintyMetrics:
        """
        Compute all uncertainty metrics for one object.

        Args:
            probabilities: P(class) dict from soft classifier
            comparison: Reference distance comparison
            features: Physics features
            object_id: Object identifier

        Returns:
            UncertaintyMetrics for the object
        """
        entropy = self._classification_entropy(probabilities)
        novelty = self._novelty_score(comparison)
        explanation = self._explanation_vector(features, probabilities)
        does_not_fit = entropy > self.entropy_threshold

        return UncertaintyMetrics(
            object_id=object_id,
            classification_entropy=entropy,
            novelty_score=novelty,
            explanation=explanation,
            does_not_fit=does_not_fit,
        )

    def compute_all(
        self,
        probabilities_list: List[Dict[str, float]],
        comparisons: List[ReferenceComparison],
        features_list: List[PhysicsFeatures],
        object_ids: List[str],
    ) -> List[UncertaintyMetrics]:
        """
        Compute uncertainty metrics for all objects.

        Args:
            probabilities_list: Probability dicts per object
            comparisons: Reference comparisons per object
            features_list: Physics features per object
            object_ids: Object identifiers

        Returns:
            List of UncertaintyMetrics
        """
        results = []
        for probs, comp, feat, oid in zip(
            probabilities_list, comparisons, features_list, object_ids
        ):
            metrics = self.compute(probs, comp, feat, oid)
            results.append(metrics)
        return results

    @staticmethod
    def _classification_entropy(probabilities: Dict[str, float]) -> float:
        """
        Normalized Shannon entropy of the probability distribution.

        H_norm = H / H_max, where H_max = log(K) for K classes.

        Returns value in [0, 1]:
        - 0 = complete certainty (one class has all probability)
        - 1 = maximum uncertainty (uniform distribution)

        High entropy = genuine indecision about classification.
        """
        probs = np.array(list(probabilities.values()))
        # Filter out zero probabilities to avoid log(0)
        probs = probs[probs > 0]

        if len(probs) <= 1:
            return 0.0

        entropy = -np.sum(probs * np.log(probs))
        # Normalize by max possible entropy
        max_entropy = np.log(len(probabilities))
        if max_entropy > 0:
            entropy = entropy / max_entropy

        return float(np.clip(entropy, 0.0, 1.0))

    @staticmethod
    def _novelty_score(comparison: ReferenceComparison) -> float:
        """
        Novelty score based on minimum sigma-distance to any
        reference population.

        Higher = more novel (further from all known populations).
        Normalized via sigmoid to [0, 1] range.
        Avoids all-zeros by using a floor.
        """
        if not comparison.distances:
            return 0.5  # Unknown -> moderate novelty

        min_sigma = min(d.sigma_distance for d in comparison.distances)

        # Sigmoid normalization: maps [0, inf) -> [0, 1)
        # At sigma=3, novelty ~ 0.95; at sigma=1, novelty ~ 0.73
        novelty = 1.0 - np.exp(-min_sigma / 2.0)

        # Floor to avoid exact zero
        return float(max(novelty, 0.01))

    def _explanation_vector(
        self,
        features: PhysicsFeatures,
        probabilities: Dict[str, float],
    ) -> Dict[str, float]:
        """
        Compute feature importance / explanation vector.

        For each feature, computes how much it contributes to the
        dominant hypothesis by comparing the feature value to the
        profiles of the top vs runner-up hypotheses.

        Returns normalized importances (sum to 1 for top features).
        """
        feat_dict = features.to_dict()
        feat_names = PhysicsFeatures.feature_names()

        # Get top 2 hypotheses
        sorted_probs = sorted(
            probabilities.items(), key=lambda x: x[1], reverse=True
        )

        if len(sorted_probs) < 2:
            return {name: 0.0 for name in feat_names}

        top_class = sorted_probs[0][0]
        top_prob = sorted_probs[0][1]
        runner_prob = sorted_probs[1][1]

        # Probability gap: if classes are close, features are less decisive
        prob_gap = top_prob - runner_prob

        # Compute per-feature importance based on deviation from mean
        importances = {}
        feat_values = np.array([feat_dict.get(n, 0.0) for n in feat_names])

        # Use absolute z-score-like measure
        feat_mean = np.mean(np.abs(feat_values))
        feat_std = np.std(feat_values) + 1e-10

        for name in feat_names:
            val = feat_dict.get(name, 0.0)
            # How unusual is this feature value?
            z = abs(val - feat_mean) / feat_std
            importances[name] = float(z * prob_gap)

        # Normalize to sum to 1
        total = sum(importances.values())
        if total > 0:
            importances = {k: v / total for k, v in importances.items()}

        return importances
