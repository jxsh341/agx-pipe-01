"""
AGX-PIPE-01 v1.1 - Configuration Module
Centralized configuration for the astrophysical discovery pipeline.
Optimized for RTX 3050 GPU (~8GB VRAM).
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple, List
import torch


@dataclass
class DataConfig:
    """Data input configuration."""
    # NEOWISE settings
    neowise_epochs: int = 64
    neowise_bands: List[str] = field(default_factory=lambda: ['W1', 'W2'])
    neowise_uncertainty_threshold: float = 0.2  # mag
    neowise_quality_flags: List[int] = field(default_factory=lambda: [0, 1, 2])
    
    # Hubble settings
    hubble_max_epochs: int = 8
    hubble_flux_log_scale: bool = True
    
    # Optional surveys
    enable_gaia: bool = False
    enable_panstarrs: bool = False
    enable_2mass: bool = False


@dataclass
class PreprocessingConfig:
    """Preprocessing pipeline configuration."""
    # Normalization
    normalize_neowise: bool = True
    normalize_hubble: bool = True
    log_scale_hubble: bool = True
    
    # Masking
    apply_quality_mask: bool = True
    downweight_noisy_epochs: bool = True
    noise_weight_threshold: float = 0.5
    
    # Sequence handling
    pad_sequences: bool = True
    fill_value: float = 0.0


@dataclass
class ModelConfig:
    """Representation learning model configuration."""
    # Device settings - optimized for RTX 3050
    device: str = field(default_factory=lambda: 'cuda' if torch.cuda.is_available() else 'cpu')
    mixed_precision: bool = True
    dtype: torch.dtype = torch.float16
    
    # Active model type ('lstm' or 'transformer')
    model_type: str = 'transformer'
    
    # NEOWISE LSTM Autoencoder
    neowise_hidden_dim: int = 96  # 64-128 range
    neowise_num_layers: int = 2
    neowise_latent_dim: int = 20  # 16-24 range
    neowise_dropout: float = 0.2
    
    # NEOWISE Transformer Autoencoder
    transformer_hidden_dim: int = 64
    transformer_num_heads: int = 4
    transformer_num_layers: int = 2
    
    # Hubble LSTM Autoencoder
    hubble_hidden_dim: int = 64
    hubble_num_layers: int = 1
    hubble_latent_dim: int = 16
    hubble_dropout: float = 0.2
    
    # Optional TCN for NEOWISE
    enable_tcn: bool = True
    tcn_channels: List[int] = field(default_factory=lambda: [32, 64, 96])
    tcn_kernel_size: int = 3
    tcn_dropout: float = 0.2
    
    # Contrastive learning
    enable_contrastive: bool = True
    contrastive_temp: float = 0.07
    contrastive_weight: float = 0.3
    
    # Training
    batch_size: int = 64  # Increased for RTX 3050
    learning_rate: float = 5e-4
    max_grad_norm: float = 1.0
    weight_decay: float = 1e-5
    num_epochs: int = 100
    early_stopping_patience: int = 15
    pin_memory: bool = True
    num_workers: int = 0  # Sequential loading for Windows stability


@dataclass
class CatalogConfig:
    """Config for cross-survey catalog matching."""
    use_simbad: bool = True
    use_gaia: bool = True
    match_radius_arcsec: float = 2.0
    novelty_penalty: float = 0.8  # Penalty factor (0-1) for known objects

@dataclass
class AnomalyConfig:
    """Anomaly detection configuration."""
    # HDBSCAN settings
    hdbscan_min_cluster_size: int = 15
    hdbscan_min_samples: int = 5
    hdbscan_metric: str = 'euclidean'
    
    # Isolation Forest settings
    iforest_n_estimators: int = 150
    iforest_contamination: float = 0.05
    iforest_max_samples: float = 0.8
    
    # Ensemble weights for final score
    weights: dict = field(default_factory=lambda: {
        'hdbscan_anomaly': 0.30,
        'iforest_anomaly': 0.30,
        'multi_survey_agreement': 0.10,
        'multi_epoch_persistence': 0.15,
        'catalog_novelty': 0.15
    })


@dataclass
class CategorizationConfig:
    """Probabilistic categorization configuration."""
    enabled: bool = True
    n_reference_populations: int = 6
    unknown_entropy_threshold: float = 0.8
    top_k_hypotheses: int = 3
    softmax_temperature: float = 1.0
    feature_weight: float = 0.7
    distance_weight: float = 0.3
    reference_seed: int = 42
    use_astropy: bool = True
    
    # ML Classification (Phase 4)
    enable_xgboost: bool = True
    xgboost_model_path: Optional[str] = None
    export_training_data: bool = True
    xgb_confidence_threshold: float = 0.5


@dataclass
class AlertConfig:
    """Automated follow-up trigger configuration."""
    enabled: bool = True
    confidence_threshold: float = 0.90
    target_categories: List[str] = field(default_factory=lambda: ['Transient', 'AGN-like', 'Transient-like'])



@dataclass
class CandidateConfig:
    """Candidate prioritization configuration."""
    # Ranking
    top_k_candidates: int = 100
    confidence_threshold: float = 0.3
    
    # Lazy loading
    lazy_load_hubble: bool = True
    lazy_load_threshold: float = 0.7  # Only load for top candidates
    
    # Output
    save_images: bool = True
    include_uncertainty: bool = True


@dataclass
class VisualizationConfig:
    """Visualization configuration."""
    # Figure settings
    dpi: int = 300
    figsize_lightcurve: Tuple[int, int] = field(default_factory=lambda: (12, 6))
    figsize_latent: Tuple[int, int] = field(default_factory=lambda: (10, 8))
    figsize_skymap: Tuple[int, int] = field(default_factory=lambda: (14, 8))
    
    # Style
    style: str = 'seaborn-v0_8-darkgrid'
    font_size: int = 12
    
    # Colors
    neowise_color: str = '#FF6B35'  # Orange for IR
    hubble_color: str = '#4ECDC4'   # Teal for optical/UV
    gaia_color: str = '#45B7D1'     # Light blue
    anomaly_color: str = '#FF006E'  # Hot pink for anomalies
    normal_color: str = '#3A86FF'   # Blue for normal


@dataclass
class PipelineConfig:
    """Master configuration for AGX-PIPE-01 v1.1."""
    version: str = "1.1.0"
    name: str = "AGX-PIPE-01"
    
    data: DataConfig = field(default_factory=DataConfig)
    catalog: CatalogConfig = field(default_factory=CatalogConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    anomaly: AnomalyConfig = field(default_factory=AnomalyConfig)
    categorization: CategorizationConfig = field(default_factory=CategorizationConfig)
    candidate: CandidateConfig = field(default_factory=CandidateConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    alert: AlertConfig = field(default_factory=AlertConfig)
    
    # Paths
    output_dir: str = "outputs"
    timestamp_outputs: bool = True
    model_dir: str = "agx_pipe_01/models"
    data_dir: str = "agx_pipe_01/data"
    
    # MAST API
    mast_token: Optional[str] = None
    
    # Reproducibility
    random_seed: int = 42
    
    def set_seed(self):
        """Set random seeds for reproducibility."""
        import numpy as np
        import random
        random.seed(self.random_seed)
        np.random.seed(self.random_seed)
        torch.manual_seed(self.random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_seed)


# Default configuration instance
DEFAULT_CONFIG = PipelineConfig()
