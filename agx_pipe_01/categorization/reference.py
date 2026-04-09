"""
Latent-Space Reference Comparison Module
==========================================
Embeds known astrophysical populations as reference clouds in the
autoencoder latent space for distance-based hypothesis comparison.

No supervised classifier — reference populations are comparison
clouds only.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import warnings


# Default reference population definitions
# Each population is characterized by a mean offset direction and spread
# in the latent space.  These are *placeholder* priors that can be
# overridden with real catalog embeddings.
DEFAULT_REFERENCE_POPULATIONS = {
    'AGN-like': {
        'description': 'Active galactic nuclei — persistent, irregular variability',
        'feature_profile': {
            'high_irregularity': True,
            'persistent': True,
            'cross_band_correlated': True,
        },
    },
    'Variable-star-like': {
        'description': 'Pulsating or eclipsing variables — periodic behavior',
        'feature_profile': {
            'periodic': True,
            'symmetric_variability': True,
        },
    },
    'Transient-like': {
        'description': 'Supernovae, novae, TDEs — single bright episode',
        'feature_profile': {
            'burst': True,
            'high_amplitude': True,
        },
    },
    'Extragalactic-irregular': {
        'description': 'Irregular extragalactic sources not fitting AGN template',
        'feature_profile': {
            'high_irregularity': True,
            'low_galactic_latitude': False,
        },
    },
    'Instrumental/artifact-like': {
        'description': 'Detector artifacts, persistence, diffraction spikes',
        'feature_profile': {
            'uncorrelated_bands': True,
            'isolated': True,
        },
    },
    'Unclassified': {
        'description': 'Does not match any known population template',
        'feature_profile': {},
    },
}

# Anchors represent high-quality scientific priors in the latent space.
# These act as "priors" that the reference manager uses to align synthetic clouds.
ASTROPHYSICAL_ANCHORS = {
    'AGN-like': {
        'latent_offset': [0.5, -0.2, 0.8, -0.1],  # Template direction for stochasticity
        'feature_weights': {'stetson_j': 0.8, 'w1_std': 0.5, 'color_slope': 0.2},
    },
    'Variable-star-like': {
        'latent_offset': [-0.4, 0.6, -0.2, 0.3],  # Template direction for periodicity
        'feature_weights': {'lomb_scargle_power': 0.9, 'autocorr_peak': 0.7},
    },
    'Transient-like': {
        'latent_offset': [0.1, 0.1, -0.9, 0.1],   # Template direction for burstiness
        'feature_weights': {'w1_amplitude': 0.9, 'peak_to_median_ratio': 0.8},
    },
}


@dataclass
class ReferenceDistance:
    """Distance measurement from a candidate to a reference population."""
    population_name: str
    mahalanobis_distance: float
    sigma_distance: float  # Same as mahalanobis for unit-variance
    euclidean_distance: float


@dataclass
class ReferenceComparison:
    """Complete reference comparison result for one object."""
    object_id: str
    distances: List[ReferenceDistance]
    nearest_class: str = ""
    nearest_sigma: float = 0.0

    def __post_init__(self):
        if self.distances and not self.nearest_class:
            nearest = min(self.distances, key=lambda d: d.sigma_distance)
            self.nearest_class = nearest.population_name
            self.nearest_sigma = nearest.sigma_distance


class ReferencePopulationManager:
    """
    Manages reference population clouds in the autoencoder's latent space.

    For each candidate, computes distance metrics to known population
    clusters and reports nearest reference class with sigma-distance.

    Reference populations can be:
    1. Synthetic Gaussian clouds (default) — initialized from latent
       space statistics.
    2. Real catalog embeddings — passed via reference_embeddings parameter.
    """

    def __init__(
        self,
        latent_dim: int = 20,
        population_names: Optional[List[str]] = None,
        reference_embeddings: Optional[Dict[str, np.ndarray]] = None,
        random_seed: int = 42,
    ):
        """
        Initialize reference population manager.

        Args:
            latent_dim: Dimensionality of the latent space
            population_names: Names of reference populations
            reference_embeddings: Optional dict mapping population name
                to real embeddings array (N_ref, latent_dim)
            random_seed: Random seed for synthetic population generation
        """
        self.latent_dim = latent_dim
        self.random_seed = random_seed

        if population_names is None:
            population_names = list(DEFAULT_REFERENCE_POPULATIONS.keys())
        self.population_names = population_names

        # Will be populated by fit()
        self._centroids: Dict[str, np.ndarray] = {}
        self._covariances: Dict[str, np.ndarray] = {}
        self._inv_covariances: Dict[str, np.ndarray] = {}

        # If real embeddings are provided, use them directly
        self._reference_embeddings = reference_embeddings

    def fit(
        self,
        embeddings: np.ndarray,
        labels: Optional[np.ndarray] = None,
    ) -> 'ReferencePopulationManager':
        """
        Fit reference populations based on the observed latent space.

        If real reference_embeddings were provided, uses those directly.
        Otherwise, generates synthetic Gaussian clouds based on the
        observed embedding distribution.

        Args:
            embeddings: All embeddings from the current dataset (N, D)
            labels: Optional HDBSCAN cluster labels for seeding

        Returns:
            Self
        """
        if self._reference_embeddings is not None:
            return self._fit_from_real_embeddings()

        return self._fit_synthetic(embeddings, labels)

    def _fit_from_real_embeddings(self) -> 'ReferencePopulationManager':
        """Fit from provided real catalog embeddings."""
        for name, embs in self._reference_embeddings.items():
            if name not in self.population_names:
                self.population_names.append(name)

            centroid = np.mean(embs, axis=0)
            if len(embs) > 1:
                cov = np.cov(embs.T) + np.eye(self.latent_dim) * 1e-6
            else:
                cov = np.eye(self.latent_dim)

            self._centroids[name] = centroid
            self._covariances[name] = cov
            self._inv_covariances[name] = np.linalg.inv(cov)

        return self

    def _fit_synthetic(
        self,
        embeddings: np.ndarray,
        labels: Optional[np.ndarray] = None,
    ) -> 'ReferencePopulationManager':
        """
        Generate synthetic reference populations as Gaussian clouds
        spread around the observed latent space.
        
        Uses stronger separation offsets and regularization to ensure
        meaningful σ-distances even on small datasets.
        """
        rng = np.random.RandomState(self.random_seed)

        # Global statistics (handle NaN embeddings)
        clean_emb = np.nan_to_num(embeddings, nan=0.0)
        global_mean = np.mean(clean_emb, axis=0)
        global_std = np.std(clean_emb, axis=0) + 1e-6
        
        if len(clean_emb) > 1:
            global_cov = np.cov(clean_emb.T)
            # Regularize: add scaled identity to prevent singularity
            reg = np.mean(global_std ** 2) * 1e-2
            global_cov = global_cov + np.eye(self.latent_dim) * reg
        else:
            global_cov = np.diag(global_std ** 2)

        # If we have cluster labels, use cluster centroids for initialization
        cluster_centroids = {}
        if labels is not None:
            unique_labels = [l for l in np.unique(labels) if l >= 0]
            for i, label in enumerate(unique_labels):
                mask = labels == label
                if mask.sum() >= 3:
                    cluster_centroids[i] = np.mean(clean_emb[mask], axis=0)

        n_pops = len(self.population_names)
        for i, name in enumerate(self.population_names):
            if name == 'Unclassified':
                # Unclassified: centered at global mean with very large spread
                self._centroids[name] = global_mean.copy()
                self._covariances[name] = global_cov * 6.0
            elif i < len(cluster_centroids):
                # Use actual cluster centroid if available
                self._centroids[name] = cluster_centroids[i]
                mask = labels == list(cluster_centroids.keys())[i]
                cluster_embs = clean_emb[mask]
                if len(cluster_embs) > 1:
                    cluster_cov = np.cov(cluster_embs.T)
                    # Regularize cluster covariance
                    reg_c = np.mean(np.diag(cluster_cov)) * 0.1 + 1e-3
                    self._covariances[name] = cluster_cov + np.eye(self.latent_dim) * reg_c
                else:
                    self._covariances[name] = global_cov.copy()
            else:
                # Synthetic: offset from global mean in a random direction
                direction = rng.randn(self.latent_dim)
                direction = direction / (np.linalg.norm(direction) + 1e-10)
                # Use larger offsets for better separation between populations
                offset_scale = np.mean(global_std) * (2.0 + i * 0.8)
                self._centroids[name] = global_mean + direction * offset_scale
                # Spread proportional to global spread but not identical
                spread_factor = 0.3 + rng.rand() * 0.7
                self._covariances[name] = global_cov * spread_factor

            # Compute inverse covariance
            cov = self._covariances[name]
            
            # --- Apply Astrophysical Anchors if available ---
            if name in ASTROPHYSICAL_ANCHORS:
                anchor = ASTROPHYSICAL_ANCHORS[name]
                offset = np.zeros(self.latent_dim)
                # Map template offset to current latent dimension
                template = np.array(anchor['latent_offset'])
                n_copy = min(len(template), self.latent_dim)
                offset[:n_copy] = template[:n_copy]
                
                # Shift centroid towards anchor direction (physics-informed prior)
                self._centroids[name] = (self._centroids[name] * 0.7 + 
                                       (global_mean + offset * np.mean(global_std)) * 0.3)

            try:
                self._inv_covariances[name] = np.linalg.inv(cov)
            except np.linalg.LinAlgError:
                # Add stronger regularization if singular
                cov_reg = cov + np.eye(self.latent_dim) * 1e-2
                self._inv_covariances[name] = np.linalg.inv(cov_reg)
                self._covariances[name] = cov_reg

        return self

    def compute_distances(
        self,
        embeddings: np.ndarray,
        object_ids: List[str],
    ) -> List[ReferenceComparison]:
        """
        Compute distance from each object to all reference populations.

        Args:
            embeddings: Object embeddings (N, D)
            object_ids: Object identifiers

        Returns:
            List of ReferenceComparison, one per object
        """
        results = []

        for i in range(len(embeddings)):
            emb = embeddings[i]
            distances = []

            for name in self.population_names:
                centroid = self._centroids[name]
                inv_cov = self._inv_covariances[name]

                # Euclidean distance
                diff = emb - centroid
                eucl_dist = float(np.linalg.norm(diff))

                # Mahalanobis distance
                try:
                    # Clip to 0 to prevent issues with negative precision noise
                    dist_sq = diff @ inv_cov @ diff
                    maha_dist = float(np.sqrt(max(0.0, dist_sq)))
                    if np.isnan(maha_dist):
                        maha_dist = eucl_dist
                except Exception:
                    maha_dist = eucl_dist

                distances.append(ReferenceDistance(
                    population_name=name,
                    mahalanobis_distance=maha_dist,
                    sigma_distance=maha_dist,
                    euclidean_distance=eucl_dist,
                ))

            comparison = ReferenceComparison(
                object_id=object_ids[i],
                distances=distances,
            )
            results.append(comparison)

        return results

    def get_centroids(self) -> Dict[str, np.ndarray]:
        """Return reference population centroids."""
        return self._centroids.copy()

    def get_covariances(self) -> Dict[str, np.ndarray]:
        """Return reference population covariance matrices."""
        return self._covariances.copy()

    def get_population_info(self) -> Dict[str, Dict[str, float]]:
        """Return diagnostic info about reference populations."""
        info = {}
        for name in self.population_names:
            if name in self._centroids:
                centroid = self._centroids[name]
                info[name] = {
                    'centroid_norm': float(np.linalg.norm(centroid)),
                    'cov_trace': float(np.trace(self._covariances[name])),
                    'cov_det_log': float(np.log(max(1e-300, np.linalg.det(self._covariances[name])))),
                }
        return info
