"""
Anomaly Detection Module
=========================
Ensemble anomaly detection using HDBSCAN and Isolation Forest.
Computes multi-factor discovery confidence scores.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Any
from dataclasses import dataclass
import warnings

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import hdbscan


@dataclass
class AnomalyScores:
    """Container for anomaly detection scores."""
    object_ids: List[str]
    hdbscan_anomaly: np.ndarray
    iforest_anomaly: np.ndarray
    multi_survey_agreement: np.ndarray
    multi_epoch_persistence: np.ndarray
    catalog_novelty: np.ndarray
    final_confidence: np.ndarray


class HDBSCANAnomalyDetector:
    """
    HDBSCAN-based anomaly detector.
    
    Uses a weighted combination of outlier_scores_ and inverted
    membership probabilities_ to produce continuous anomaly scores.
    
    HDBSCAN is a density-based clusterer, NOT a binary anomaly detector.
    Noise points retain graded anomaly information via outlier_scores_
    and probabilities_.
    """
    
    # Weights for combining HDBSCAN signals
    OUTLIER_WEIGHT = 0.7     # Weight for normalized outlier_scores_
    PROB_WEIGHT = 0.3        # Weight for inverted probabilities_
    
    def __init__(
        self,
        min_cluster_size: int = 15,
        min_samples: int = 5,
        metric: str = 'euclidean',
        cluster_selection_epsilon: float = 0.0,
    ):
        """
        Initialize HDBSCAN detector.
        
        Args:
            min_cluster_size: Minimum cluster size (>= 15 recommended)
            min_samples: Minimum samples for core point (>= 5 recommended)
            metric: Distance metric
            cluster_selection_epsilon: Max cluster radius (>= 0.0)
        """
        self.min_cluster_size = max(min_cluster_size, 2)
        self.min_samples = max(min_samples, 2)
        self.metric = metric
        self.cluster_selection_epsilon = cluster_selection_epsilon
        
        self.model = None
        self._scaler = StandardScaler()
        self._n_samples = 0
        
    def _dynamic_params(self, n_samples: int) -> Tuple[int, int]:
        """
        Compute dataset-size-aware HDBSCAN parameters.
        
        For small datasets (< 200), uses conservative values so HDBSCAN
        can still produce meaningful outlier_scores_ even with few/no clusters.
        """
        if n_samples < 30:
            mcs = max(2, n_samples // 3)
            ms = max(2, n_samples // 5)
        elif n_samples < 200:
            mcs = max(5, min(self.min_cluster_size, n_samples // 4))
            ms = max(3, min(self.min_samples, n_samples // 6))
        else:
            # Use configured defaults for larger datasets
            mcs = self.min_cluster_size
            ms = self.min_samples
        return mcs, ms
        
    def fit(self, embeddings: np.ndarray) -> 'HDBSCANAnomalyDetector':
        """
        Fit HDBSCAN model with prediction_data=True to ensure
        outlier_scores_ and probabilities_ are available.
        
        Args:
            embeddings: Input embeddings (N, D)
            
        Returns:
            Self
        """
        if embeddings.size == 0 or embeddings.shape[0] < 2:
            print("    [Warning] < 2 embeddings provided to HDBSCAN. Skipping fit.")
            return self

        self._n_samples = len(embeddings)

        # Handle NaNs: replace with 0.0 for scaling/fitting stability
        if np.isnan(embeddings).any():
            embeddings = np.nan_to_num(embeddings, nan=0.0, posinf=0.0, neginf=0.0)
            
        # Scale embeddings
        embeddings_scaled = self._scaler.fit_transform(embeddings)
        
        # Dynamic parameter selection based on dataset size
        mcs, ms = self._dynamic_params(self._n_samples)
        
        # Fit HDBSCAN with prediction_data=True for outlier_scores_
        self.model = hdbscan.HDBSCAN(
            min_cluster_size=mcs,
            min_samples=ms,
            metric=self.metric,
            cluster_selection_epsilon=self.cluster_selection_epsilon,
            prediction_data=True,
        )
        
        self.model.fit(embeddings_scaled)
        
        return self
    
    def predict(self, embeddings: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict cluster labels and continuous anomaly scores.
        
        Anomaly score = 0.7 * normalized(outlier_scores_)
                      + 0.3 * (1 - probabilities_)
        
        This ensures:
        - Noise points get graded scores (NOT a fixed constant)
        - Clustered points with low membership also get elevated scores
        - Scores are continuous in [0, 1] with meaningful variance
        
        Args:
            embeddings: Input embeddings (N, D)
            
        Returns:
            Tuple of (labels, anomaly_scores)
            - labels: Cluster assignments (-1 for noise)
            - anomaly_scores: Continuous anomaly scores in [0, 1]
        """
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        labels = getattr(self.model, "labels_", None)
        if labels is None:
            raise ValueError("HDBSCAN model has no labels_. Fit may have failed.")
        labels = np.asarray(labels)
        
        # --- Signal 1: Continuous outlier scores ---
        outlier_scores = self.model.outlier_scores_
        os_min, os_max = outlier_scores.min(), outlier_scores.max()
        eps = 1e-10
        if (os_max - os_min) > eps:
            outlier_norm = (outlier_scores - os_min) / (os_max - os_min)
        else:
            # All scores identical — fall back to uniform mid-range
            outlier_norm = np.full_like(outlier_scores, 0.5)
        
        # --- Signal 2: Inverted membership probability ---
        probabilities = self.model.probabilities_
        prob_anomaly = 1.0 - probabilities  # Low membership = more anomalous
        
        # --- Combined continuous score ---
        anomaly_scores = (
            self.OUTLIER_WEIGHT * outlier_norm +
            self.PROB_WEIGHT * prob_anomaly
        )
        
        # Ensure [0, 1] range
        anomaly_scores = np.clip(anomaly_scores, 0.0, 1.0)
        
        return labels, anomaly_scores
    
    def get_cluster_probabilities(self) -> Optional[np.ndarray]:
        """Get cluster membership probabilities."""
        if self.model is not None:
            return self.model.probabilities_
        return None
    
    def get_outlier_scores(self) -> Optional[np.ndarray]:
        """Get raw HDBSCAN outlier scores."""
        if self.model is not None:
            return self.model.outlier_scores_
        return None


class IsolationForestDetector:
    """
    Isolation Forest anomaly detector.
    
    Efficient for high-dimensional data and provides
    continuous anomaly scores.
    """
    
    def __init__(
        self,
        n_estimators: int = 150,
        contamination: float = 0.05,
        max_samples: float = 0.8,
        max_features: float = 1.0,
        bootstrap: bool = False,
        random_state: int = 42,
    ):
        """
        Initialize Isolation Forest.
        
        Args:
            n_estimators: Number of trees
            contamination: Expected proportion of anomalies
            max_samples: Samples per tree
            max_features: Features per tree
            bootstrap: Use bootstrap samples
            random_state: Random seed
        """
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.max_samples = max_samples
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state
        
        self.model = None
        self._scaler = StandardScaler()
        
    def fit(self, embeddings: np.ndarray) -> 'IsolationForestDetector':
        """
        Fit Isolation Forest.
        
        Args:
            embeddings: Input embeddings (N, D)
            
        Returns:
            Self
        """
        if embeddings.size == 0:
            print("    [Warning] Empty embeddings provided to Isolation Forest. Skipping fit.")
            return self

        # Handle NaNs
        if np.isnan(embeddings).any():
            embeddings = np.nan_to_num(embeddings, nan=0.0, posinf=0.0, neginf=0.0)
            
        # Scale embeddings
        embeddings_scaled = self._scaler.fit_transform(embeddings)
        
        # Fit model
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            max_samples=min(self.max_samples, len(embeddings)) if isinstance(self.max_samples, int) else self.max_samples,
            max_features=self.max_features,
            bootstrap=self.bootstrap,
            random_state=self.random_state,
            n_jobs=-1,
        )
        
        self.model.fit(embeddings_scaled)
        
        return self
    
    def predict(self, embeddings: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict anomaly labels and scores.
        
        Args:
            embeddings: Input embeddings (N, D)
            
        Returns:
            Tuple of (labels, anomaly_scores)
            - labels: -1 for anomaly, 1 for normal
            - anomaly_scores: Anomaly scores (0-1, higher = more anomalous)
        """
        if self.model is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        embeddings_scaled = self._scaler.transform(embeddings)
        
        # Get predictions (-1 = anomaly, 1 = normal)
        labels = self.model.predict(embeddings_scaled)
        
        # Get anomaly scores (negative = more anomalous)
        raw_scores = self.model.score_samples(embeddings_scaled)
        
        # Convert to 0-1 range (higher = more anomalous)
        # score_samples returns log-likelihood, so negate and normalize
        neg_scores = -raw_scores
        score_range = neg_scores.max() - neg_scores.min()
        if score_range < 1e-10:
            # All scores identical (e.g. NaN-filled embeddings) → neutral
            anomaly_scores = np.full(len(neg_scores), 0.5)
        else:
            anomaly_scores = (neg_scores - neg_scores.min()) / score_range
        
        return labels, anomaly_scores


class EnsembleAnomalyDetector:
    """
    Ensemble anomaly detector combining HDBSCAN and Isolation Forest.
    
    Computes final discovery confidence as weighted average of:
    - HDBSCAN anomaly score
    - Isolation Forest anomaly score
    - Multi-survey agreement
    - Multi-epoch persistence
    - Catalog novelty
    """
    
    def __init__(
        self,
        hdbscan_min_cluster_size: int = 15,
        hdbscan_min_samples: int = 5,
        iforest_n_estimators: int = 150,
        iforest_contamination: float = 0.05,
        weights: Optional[Dict[str, float]] = None,
    ):
        """
        Initialize ensemble detector.
        
        Args:
            hdbscan_min_cluster_size: HDBSCAN min cluster size
            hdbscan_min_samples: HDBSCAN min samples
            iforest_n_estimators: IForest n_estimators
            iforest_contamination: IForest contamination
            weights: Score weights
        """
        self.hdbscan = HDBSCANAnomalyDetector(
            min_cluster_size=hdbscan_min_cluster_size,
            min_samples=hdbscan_min_samples,
        )
        
        self.iforest = IsolationForestDetector(
            n_estimators=iforest_n_estimators,
            contamination=iforest_contamination,
        )
        
        # Default weights
        self.weights = weights or {
            'hdbscan_anomaly': 0.25,
            'iforest_anomaly': 0.25,
            'multi_survey_agreement': 0.20,
            'multi_epoch_persistence': 0.15,
            'catalog_novelty': 0.15,
        }
        
        # Normalize weights
        total = sum(self.weights.values())
        self.weights = {k: v / total for k, v in self.weights.items()}
        
        self._fitted = False
        
    def fit(
        self,
        embeddings: np.ndarray,
    ) -> 'EnsembleAnomalyDetector':
        """
        Fit ensemble models.
        
        Args:
            embeddings: Input embeddings (N, D)
            
        Returns:
            Self
        """
        self.hdbscan.fit(embeddings)
        self.iforest.fit(embeddings)
        self._fitted = True
        return self
    
    def compute_multi_survey_agreement(
        self,
        survey_data: Dict[str, Optional[np.ndarray]],
        object_ids: List[str],
    ) -> np.ndarray:
        """
        Compute multi-survey agreement score.
        
        Higher score indicates detection across multiple surveys.
        
        Args:
            survey_data: Dict mapping survey name to data (None if missing)
            object_ids: Object identifiers
            
        Returns:
            Agreement scores (0-1)
        """
        n_objects = len(object_ids)
        scores = np.zeros(n_objects)
        
        # Count surveys with valid data for each object
        for i in range(n_objects):
            n_detected = sum(
                1 for data in survey_data.values()
                if data is not None and i < len(data) and data[i] is not None
            )
            n_surveys = len(survey_data)
            
            if n_surveys > 0:
                scores[i] = n_detected / n_surveys
        
        return scores
    
    def compute_multi_epoch_persistence(
        self,
        neowise_sequences: np.ndarray,
        neowise_masks: np.ndarray,
        threshold: float = 0.3,
    ) -> np.ndarray:
        """
        Compute multi-epoch persistence score.
        
        Measures how consistently anomalous an object is across epochs.
        
        Args:
            neowise_sequences: NEOWISE data (N, T, F)
            neowise_masks: Valid epoch masks (N, T)
            threshold: Variability threshold
            
        Returns:
            Persistence scores (0-1)
        """
        n_objects = len(neowise_sequences)
        scores = np.zeros(n_objects)
        
        for i in range(n_objects):
            seq = neowise_sequences[i]
            mask = neowise_masks[i]
            
            if not mask.any():
                continue
            
            # Compute per-epoch variability
            valid_data = seq[mask]
            
            if len(valid_data) < 2:
                continue
            
            # Variability metrics
            std_per_feature = np.std(valid_data, axis=0)
            mean_per_feature = np.mean(np.abs(valid_data), axis=0)
            
            # Coefficient of variation
            with np.errstate(divide='ignore', invalid='ignore'):
                cv = std_per_feature / (mean_per_feature + 1e-10)
            
            # High persistence = consistent variability
            scores[i] = np.mean(np.clip(cv, 0, 1))
        
        # Normalize
        if scores.max() > scores.min():
            scores = (scores - scores.min()) / (scores.max() - scores.min())
        else:
            # All scores identical → neutral (not penalizing)
            scores = np.full(n_objects, 0.5)
        
        return scores
    
    def compute_catalog_novelty(
        self,
        object_ids: List[str],
        known_catalog: Optional[set] = None,
        similarity_threshold: float = 0.8,
        embeddings: Optional[np.ndarray] = None,
        catalog_matches: Optional[List[Dict[str, Any]]] = None,
        penalty_factor: float = 0.8,
    ) -> np.ndarray:
        """
        Compute catalog novelty score.
        
        Penalizes objects similar to known catalog entries or found in
        SIMBAD/Gaia cross-matches.
        
        Args:
            object_ids: Object identifiers
            known_catalog: Set of known object IDs (local list)
            similarity_threshold: Similarity threshold
            embeddings: Embeddings for similarity computation
            catalog_matches: External catalog matches (SIMBAD/Gaia)
            penalty_factor: Factor to reduce novelty (lower = more penalized)
            
        Returns:
            Novelty scores (0-1, higher = more novel)
        """
        n_objects = len(object_ids)
        scores = np.ones(n_objects)
        
        # 1. Check local known catalog
        if known_catalog is not None:
            for i, obj_id in enumerate(object_ids):
                if obj_id in known_catalog:
                    scores[i] *= (1.0 - penalty_factor)
        
        # 2. Check external catalog matches (SIMBAD/Gaia)
        if catalog_matches is not None:
            for i, match_dict in enumerate(catalog_matches):
                # Check each catalog match (CatalogMatch objects)
                is_known = False
                for cat_match in match_dict.values():
                    if hasattr(cat_match, 'found') and cat_match.found:
                        is_known = True
                        break
                
                if is_known:
                    scores[i] *= (1.0 - penalty_factor)
        
        # Ensure range [0, 1]
        scores = np.clip(scores, 0.0, 1.0)
        
        return scores
    
    def predict(
        self,
        embeddings: np.ndarray,
        object_ids: List[str],
        neowise_sequences: Optional[np.ndarray] = None,
        neowise_masks: Optional[np.ndarray] = None,
        survey_data: Optional[Dict[str, Optional[np.ndarray]]] = None,
        catalog_matches: Optional[List[Dict[str, Any]]] = None,
        penalty_factor: float = 0.8,
    ) -> AnomalyScores:
        """
        Compute anomaly scores for all objects.
        
        Args:
            embeddings: Combined embeddings (N, D)
            object_ids: Object identifiers
            neowise_sequences: NEOWISE data for persistence
            neowise_masks: NEOWISE masks
            survey_data: Multi-survey data
            catalog_matches: External catalog matches (SIMBAD/Gaia)
            penalty_factor: Factor to reduce novelty (lower = more penalized)
            
        Returns:
            AnomalyScores with all component scores
        """
        if not self._fitted:
            raise ValueError("Detector not fitted. Call fit() first.")
        
        # Get individual anomaly scores
        _, hdbscan_scores = self.hdbscan.predict(embeddings)
        _, iforest_scores = self.iforest.predict(embeddings)
        
        # --- HDBSCAN Diagnostics ---
        hd_mean = hdbscan_scores.mean()
        hd_std = hdbscan_scores.std()
        hd_min = hdbscan_scores.min()
        hd_max = hdbscan_scores.max()
        print(f"    HDBSCAN anomaly scores -> "
              f"mean={hd_mean:.4f}, std={hd_std:.4f}, "
              f"min={hd_min:.4f}, max={hd_max:.4f}")
        if hd_std < 1e-6:
            print("    [Warning] HDBSCAN scores have near-zero variance!")
        
        # --- IForest Diagnostics ---
        if_mean = iforest_scores.mean()
        if_std = iforest_scores.std()
        print(f"    IForest anomaly scores -> "
              f"mean={if_mean:.4f}, std={if_std:.4f}, "
              f"min={iforest_scores.min():.4f}, max={iforest_scores.max():.4f}")
        
        # Compute additional scores
        if survey_data is not None:
            survey_scores = self.compute_multi_survey_agreement(
                survey_data, object_ids
            )
        else:
            survey_scores = np.ones(len(object_ids)) * 0.5
        
        if neowise_sequences is not None and neowise_masks is not None:
            persistence_scores = self.compute_multi_epoch_persistence(
                neowise_sequences, neowise_masks
            )
        else:
            persistence_scores = np.ones(len(object_ids)) * 0.5
        
        novelty_scores = self.compute_catalog_novelty(
            object_ids, 
            embeddings=embeddings,
            catalog_matches=catalog_matches,
            penalty_factor=penalty_factor,
        )
        
        # Compute weighted final score
        final_scores = (
            self.weights['hdbscan_anomaly'] * hdbscan_scores +
            self.weights['iforest_anomaly'] * iforest_scores +
            self.weights['multi_survey_agreement'] * survey_scores +
            self.weights['multi_epoch_persistence'] * persistence_scores +
            self.weights['catalog_novelty'] * novelty_scores
        )
        
        # Clip to 0-1 range
        final_scores = np.clip(final_scores, 0, 1)
        
        # --- Final confidence diagnostics ---
        print(f"    Final confidence -> "
              f"mean={final_scores.mean():.4f}, std={final_scores.std():.4f}, "
              f"min={final_scores.min():.4f}, max={final_scores.max():.4f}")
        
        return AnomalyScores(
            object_ids=object_ids,
            hdbscan_anomaly=hdbscan_scores,
            iforest_anomaly=iforest_scores,
            multi_survey_agreement=survey_scores,
            multi_epoch_persistence=persistence_scores,
            catalog_novelty=novelty_scores,
            final_confidence=final_scores,
        )
    
    def get_cluster_info(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get cluster labels and probabilities.

        Returns:
            Tuple of (labels, probabilities)
        """
        if self.hdbscan.model is None:
            raise ValueError("HDBSCAN model not fitted. Call fit() first.")
        
        labels = self.hdbscan.model.labels_
        probs = self.hdbscan.get_cluster_probabilities()
        
        if labels is None:
            labels = np.array([-1] * len(probs)) if probs is not None else np.array([])
        if probs is None:
            probs = np.zeros_like(labels, dtype=float)
            
        return labels, probs


class AnomalyThresholdOptimizer:
    """
    Optimizes anomaly detection thresholds for minimal false positives.
    """
    
    def __init__(
        self,
        target_false_positive_rate: float = 0.01,
        min_candidates: int = 10,
        max_candidates: int = 500,
    ):
        """
        Initialize optimizer.
        
        Args:
            target_false_positive_rate: Target FPR
            min_candidates: Minimum candidates to return
            max_candidates: Maximum candidates to return
        """
        self.target_fpr = target_false_positive_rate
        self.min_candidates = min_candidates
        self.max_candidates = max_candidates
        
    def optimize_threshold(
        self,
        scores: AnomalyScores,
        validation_labels: Optional[np.ndarray] = None,
    ) -> float:
        """
        Find optimal confidence threshold.
        
        Args:
            scores: Anomaly scores
            validation_labels: Optional ground truth labels
            
        Returns:
            Optimal threshold
        """
        final_scores = scores.final_confidence
        
        if validation_labels is not None:
            # Use validation data to find threshold
            return self._optimize_with_validation(final_scores, validation_labels)
        else:
            # Use percentile-based threshold
            return self._optimize_percentile(final_scores)
    
    def _optimize_with_validation(
        self,
        scores: np.ndarray,
        labels: np.ndarray,
    ) -> float:
        """Optimize threshold using validation labels."""
        best_threshold = 0.5
        best_f1 = 0
        
        for threshold in np.linspace(0.1, 0.9, 50):
            predictions = scores >= threshold
            
            tp = np.sum((predictions == 1) & (labels == 1))
            fp = np.sum((predictions == 1) & (labels == 0))
            fn = np.sum((predictions == 0) & (labels == 1))
            
            precision = tp / (tp + fp + 1e-10)
            recall = tp / (tp + fn + 1e-10)
            f1 = 2 * precision * recall / (precision + recall + 1e-10)
            
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
        
        return best_threshold
    
    def _optimize_percentile(self, scores: np.ndarray) -> float:
        """Optimize threshold using percentile method."""
        n_objects = len(scores)
        
        # Target number of candidates based on expected anomaly rate
        target_n = max(
            self.min_candidates,
            min(
                int(n_objects * self.target_fpr * 10),  # Allow some flexibility
                self.max_candidates
            )
        )
        
        # Find threshold that gives target number of candidates
        sorted_scores = np.sort(scores)[::-1]
        
        if target_n < len(sorted_scores):
            threshold = sorted_scores[target_n - 1]
        else:
            threshold = sorted_scores[-1]
        
        return threshold
