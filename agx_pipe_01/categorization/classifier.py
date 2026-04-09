"""
Soft Probabilistic Classification & Meta-Category Module
==========================================================
Produces probability distributions over hypothesis categories
and assigns behavior-based descriptive meta-categories.

No supervised training — uses distance-based softmax and
feature-threshold rules.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

from .features import PhysicsFeatures
from .reference import ReferenceComparison


# Hypothesis categories
HYPOTHESIS_CATEGORIES = [
    'AGN-like',
    'Variable-star-like',
    'Transient-like',
    'Extragalactic-irregular',
    'Instrumental/artifact-like',
    'Unclassified',
]

# Behavioral meta-categories
META_CATEGORIES = [
    'Persistent irregular variable',
    'High-amplitude IR-only transient',
    'Cross-band lagged emitter',
    'Periodic-but-drifting oscillator',
    'Non-repeating stochastic anomaly',
]


class SoftProbabilisticClassifier:
    """
    Produces P(class | features, latent_position) for each
    high-level hypothesis category.

    Uses softmax over negative distances from reference populations,
    optionally combined with feature-based priors.
    No supervised training is performed.
    """

    def __init__(
        self,
        temperature: float = 1.0,
        feature_weight: float = 0.7,
        distance_weight: float = 0.3,
    ):
        """
        Initialize soft classifier.

        Args:
            temperature: Softmax temperature (higher = more uniform)
            feature_weight: Weight for feature-based probabilities
            distance_weight: Weight for distance-based probabilities
        """
        self.temperature = max(temperature, 0.01)
        self.feature_weight = feature_weight
        self.distance_weight = distance_weight

        # Feature-to-category mapping weights
        # Each category has a profile of expected feature ranges
        self._category_profiles = self._build_category_profiles()

    @staticmethod
    def _build_category_profiles() -> Dict[str, Dict[str, Tuple[float, float, float]]]:
        """
        Build feature profile for each category.

        Returns dict of category -> feature -> (ideal_value, weight, tolerance).
        Higher weight = more important for this category.
        """
        # Features that are always 0.0 when missing (not genuinely zero)
        # These should be skipped in scoring if the value is exactly 0.0
        MISSING_WHEN_ZERO = {
            'stetson_j', 'von_neumann_eta', 'cross_band_correlation',
            'lomb_scargle_power', 'autocorr_peak', 'beyond_1sigma_frac',
            'color_slope', 'cross_band_lag',
            'g_amplitude', 'r_amplitude', 'i_amplitude',
            'g_std', 'r_std', 'i_std',
            'gp_amplitude', 'gp_timescale'
        }

        return {
            'AGN-like': {
                'stetson_j': (0.5, 1.0, 0.3),
                'von_neumann_eta': (1.5, 0.8, 0.5),
                'cross_band_correlation': (0.7, 1.0, 0.3),
                'beyond_1sigma_frac': (0.4, 0.6, 0.2),
                'lomb_scargle_power': (0.2, 0.5, 0.3),
                'mean_color': (0.5, 0.4, 0.5),
                'w1_amplitude': (0.3, 0.6, 0.3),  # Moderate variability
                'w2_amplitude': (0.3, 0.6, 0.3),
                'g_amplitude': (0.4, 0.6, 0.4),   # Optical AGN variability
                'r_amplitude': (0.4, 0.6, 0.4),
            },
            'Variable-star-like': {
                'lomb_scargle_power': (0.8, 1.5, 0.2),
                'autocorr_peak': (0.6, 1.0, 0.3),
                'w1_std': (0.3, 0.5, 0.2),
                'cross_band_correlation': (0.8, 0.8, 0.2),
                'mean_color': (0.1, 0.3, 0.4),
                'w1_amplitude': (0.5, 0.7, 0.4),  # Regular amplitude
                'g_amplitude': (0.6, 0.8, 0.5),   # Stellar variables show optical variation
            },
            'Transient-like': {
                'w1_amplitude': (1.0, 1.2, 0.5),
                'w2_amplitude': (1.0, 1.2, 0.5),
                'peak_to_median_ratio': (3.0, 1.0, 1.0),
                'max_consecutive_rise': (3.0, 0.8, 2.0),
                'lomb_scargle_power': (0.1, 0.5, 0.2),
                'color_slope': (0.1, 0.6, 0.1),
                'g_amplitude': (2.0, 1.5, 1.5),   # Massive optical transient flares
                'r_amplitude': (2.0, 1.5, 1.5),
                'gp_amplitude': (1.0, 1.5, 0.5),  # Smooth GP amplitude
                'gp_timescale': (50.0, 100.0, 30.0), # Characteristic fade time
            },
            'Extragalactic-irregular': {
                'stetson_j': (0.3, 0.8, 0.3),
                'von_neumann_eta': (2.0, 0.7, 0.5),
                'galactic_latitude': (30.0, 0.6, 20.0),
                'cross_band_correlation': (0.3, 0.5, 0.3),
                'w1_amplitude': (0.2, 0.4, 0.3),
            },
            'Instrumental/artifact-like': {
                'cross_band_correlation': (0.0, 1.5, 0.2),
                'isolation_score': (0.8, 1.0, 0.2),
                'von_neumann_eta': (2.5, 0.8, 0.5),
                'beyond_1sigma_frac': (0.1, 0.5, 0.1),
                'w1_amplitude': (0.0, 0.5, 0.1),  # Low/no real variability
            },
            'Unclassified': {},
        }

    def classify(
        self,
        features_list: List[PhysicsFeatures],
        comparisons: List[ReferenceComparison],
    ) -> List[Dict[str, float]]:
        """
        Compute P(class | features, distances) for each object.

        Uses proper softmax over physics-informed features as the
        primary signal, with reference distances as secondary.
        'Unclassified' is computed as a residual category — it only
        gets high probability when no physical category matches well.

        Args:
            features_list: Physics features per object
            comparisons: Reference distance comparisons per object

        Returns:
            List of probability dicts, one per object
        """
        # Physical categories (exclude Unclassified from scoring)
        physical_cats = [c for c in HYPOTHESIS_CATEGORIES if c != 'Unclassified']

        results = []
        for features, comparison in zip(features_list, comparisons):
            # Feature-based scores (primary signal)
            feat_scores = self._feature_scores(features, physical_cats)

            # Distance-based scores (secondary signal)
            dist_scores = self._distance_scores(comparison, physical_cats)

            # Combine scores
            combined = {}
            for cat in physical_cats:
                combined[cat] = (
                    self.feature_weight * feat_scores.get(cat, 0.0)
                    + self.distance_weight * dist_scores.get(cat, 0.0)
                )

            # Softmax ONLY over physical categories (relative match)
            phys_probs = self._softmax_dict(combined, smoothing=0.005)

            # --- Robust Unclassified Residual Logic ---
            # 1. Start with relative confidence (already implemented)
            max_phys = max(phys_probs.values()) if phys_probs else 0.0
            unclass_base = max(0.02, 1.0 - max_phys * 1.5) # Gentler scaling

            # 2. Add absolute fit penalty (log-likelihood goodness of fit)
            # If the best match is still very poor, boost Unclassified.
            max_log_likelihood = max(feat_scores.values()) if feat_scores else -5.0
            # Normalize LL: -1.0 is decent, -5.0 is very poor
            ll_penalty = np.clip((-max_log_likelihood - 0.5) / 4.0, 0.0, 1.0)
            
            # 3. Sparse data penalty
            sparse_penalty = 0.0
            if hasattr(features, 'n_valid'):
                if features.n_valid < 4:
                    sparse_penalty = 0.8  # Very sparse, can't classify
                elif features.n_valid < 8:
                    sparse_penalty = 0.4  # Somewhat sparse

            # 4. Reference distance penalty
            dist_penalty = 0.0
            if comparison.nearest_sigma > 5.0:
                dist_penalty = min(0.6, (comparison.nearest_sigma - 5.0) / 10.0)

            # Combine penalties to determine the final Unclassified score
            unclass_score = max(unclass_base, ll_penalty * 0.7, sparse_penalty, dist_penalty)
            unclass_score = min(unclass_score, 0.98) # Always leave 2% for science!

            # Build final probability vector
            final = {}
            scale = (1.0 - unclass_score)
            for cat in physical_cats:
                final[cat] = phys_probs[cat] * scale
            final['Unclassified'] = unclass_score

            # Normalize to ensure sum = 1
            total = sum(final.values())
            if total > 0 and np.isfinite(total):
                final = {k: v / total for k, v in final.items()}
            else:
                # Degenerate case (model diverged) — use feature-only uniform
                n = len(HYPOTHESIS_CATEGORIES)
                final = {k: 1.0 / n for k in HYPOTHESIS_CATEGORIES}

            # Final NaN cleanup
            final = {
                k: (v if np.isfinite(v) else 1.0 / len(HYPOTHESIS_CATEGORIES))
                for k, v in final.items()
            }

            results.append(final)

        return results

    def _distance_scores(
        self,
        comparison: ReferenceComparison,
        physical_cats: List[str],
    ) -> Dict[str, float]:
        """
        Compute log-scores from reference distances for physical categories.
        Excludes 'Unclassified' from distance-based scoring.
        """
        scores = {}
        for dist in comparison.distances:
            if dist.population_name in physical_cats:
                scores[dist.population_name] = -dist.sigma_distance / self.temperature

        # Fill missing categories with a penalty
        for cat in physical_cats:
            if cat not in scores:
                scores[cat] = -3.0  # Far from reference

        return scores

    def _feature_scores(
        self,
        features: PhysicsFeatures,
        physical_cats: List[str],
    ) -> Dict[str, float]:
        """
        Compute log-likelihood scores from physics features.
        Uses Gaussian match for each feature against category profiles.
        """
        feat_dict = features.to_dict()
        scores = {}

        # Features that read as 0.0 when not computed (missing data)
        missing_when_zero = getattr(self, '_MISSING_WHEN_ZERO', {
            'stetson_j', 'von_neumann_eta', 'cross_band_correlation',
            'lomb_scargle_power', 'autocorr_peak', 'beyond_1sigma_frac',
            'color_slope', 'cross_band_lag',
        })

        for cat in physical_cats:
            profile = self._category_profiles.get(cat, {})
            if not profile:
                scores[cat] = -3.0
                continue

            total_weight = 0.0
            log_likelihood = 0.0

            for feat_name, (ideal, weight, tolerance) in profile.items():
                if feat_name in feat_dict:
                    value = feat_dict[feat_name]
                    
                    # Skip features that are likely missing (0.0 sentinel)
                    if value == 0.0 and feat_name in missing_when_zero:
                        continue
                    
                    diff = abs(value - ideal)
                    ll = -0.5 * (diff / (tolerance + 1e-10)) ** 2
                    log_likelihood += weight * ll
                    total_weight += weight

            if total_weight > 0:
                scores[cat] = log_likelihood / total_weight
            else:
                scores[cat] = -3.0

        return scores

    @staticmethod
    def _softmax_dict(
        scores: Dict[str, float],
        smoothing: float = 0.005,
    ) -> Dict[str, float]:
        """
        Apply softmax to a dict of scores, with Laplace smoothing.
        Handles NaN/Inf input gracefully.
        """
        if not scores:
            return {}

        # Sanitize inputs
        clean = {k: (v if np.isfinite(v) else -5.0) for k, v in scores.items()}

        max_score = max(clean.values())
        exp_scores = {k: np.exp(v - max_score) for k, v in clean.items()}
        smoothed = {k: v + smoothing for k, v in exp_scores.items()}
        total = sum(smoothed.values())
        if total > 0 and np.isfinite(total):
            return {k: v / total for k, v in smoothed.items()}
        else:
            n = len(scores)
            return {k: 1.0 / n for k in scores}

    def get_top_hypotheses(
        self,
        probabilities: Dict[str, float],
        k: int = 3,
    ) -> List[Tuple[str, float]]:
        """Get top-k hypothesis categories by probability."""
        sorted_probs = sorted(
            probabilities.items(),
            key=lambda x: x[1],
            reverse=True,
        )
        return sorted_probs[:k]


class MetaCategoryAssigner:
    """
    Assigns behavior-based descriptive meta-categories to objects
    based on their extracted physics features.

    These are descriptive labels, not physical claims.
    """

    def __init__(
        self,
        irregularity_threshold: float = 0.3,
        amplitude_threshold: float = 0.8,
        lag_threshold: float = 2.0,
        periodicity_threshold: float = 0.5,
        persistence_threshold: float = 0.5,
    ):
        """
        Initialize meta-category assigner.

        Args:
            irregularity_threshold: Min stetson_j for 'irregular'
            amplitude_threshold: Min amplitude for 'high-amplitude'
            lag_threshold: Min cross-band lag for 'lagged emitter'
            periodicity_threshold: Min LS power for 'periodic'
            persistence_threshold: Min persistence for 'persistent'
        """
        self.irregularity_threshold = irregularity_threshold
        self.amplitude_threshold = amplitude_threshold
        self.lag_threshold = lag_threshold
        self.periodicity_threshold = periodicity_threshold
        self.persistence_threshold = persistence_threshold

    def assign(
        self,
        features: PhysicsFeatures,
        epoch_persistence: float = 0.0,
    ) -> List[str]:
        """
        Assign meta-categories based on feature values.

        Args:
            features: Physics features for the object
            epoch_persistence: Multi-epoch persistence score (from anomaly detector)

        Returns:
            List of applicable meta-category labels
        """
        cats = []

        # 1. Persistent irregular variable
        if (features.stetson_j > self.irregularity_threshold
                and epoch_persistence > self.persistence_threshold):
            cats.append('Persistent irregular variable')

        # 2. High-amplitude IR-only transient
        max_amp = max(features.w1_amplitude, features.w2_amplitude)
        if (max_amp > self.amplitude_threshold
                and features.max_consecutive_rise >= 2
                and features.peak_to_median_ratio > 2.0):
            cats.append('High-amplitude IR-only transient')

        # 3. Cross-band lagged emitter
        if abs(features.cross_band_lag) > self.lag_threshold:
            cats.append('Cross-band lagged emitter')

        # 4. Periodic-but-drifting oscillator
        if (features.lomb_scargle_power > self.periodicity_threshold
                and features.von_neumann_eta > 1.0):
            cats.append('Periodic-but-drifting oscillator')

        # 5. Non-repeating stochastic anomaly
        if (features.von_neumann_eta > 1.5
                and features.lomb_scargle_power < 0.3
                and features.autocorr_peak < 0.3):
            cats.append('Non-repeating stochastic anomaly')

        return cats

    def assign_all(
        self,
        features_list: List[PhysicsFeatures],
        persistence_scores: Optional[np.ndarray] = None,
    ) -> List[List[str]]:
        """
        Assign meta-categories for all objects.

        Args:
            features_list: Physics features per object
            persistence_scores: Multi-epoch persistence scores

        Returns:
            List of meta-category lists
        """
        results = []
        for i, feat in enumerate(features_list):
            persistence = float(persistence_scores[i]) if persistence_scores is not None else 0.0
            cats = self.assign(feat, epoch_persistence=persistence)
            results.append(cats)
        return results
