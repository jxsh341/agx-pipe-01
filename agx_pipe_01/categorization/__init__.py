"""
Probabilistic Categorization & Scientific Typing Module
=========================================================
Discovery-safe categorization layer that assigns probabilistic
scientific hypotheses to detected anomalies without forcing
hard labels.

The system never asserts a definitive class — it presents ranked
scientific hypotheses with quantified uncertainty.
"""

from .features import PhysicsFeatures, PhysicsFeatureExtractor
from .reference import (
    ReferenceDistance,
    ReferenceComparison,
    ReferencePopulationManager,
)
from .classifier import (
    HYPOTHESIS_CATEGORIES,
    META_CATEGORIES,
    SoftProbabilisticClassifier,
    MetaCategoryAssigner,
)
from .uncertainty import UncertaintyMetrics, UncertaintyEstimator
from .output import CategorizationResult, CategorizationReportGenerator

__all__ = [
    # Features
    'PhysicsFeatures',
    'PhysicsFeatureExtractor',
    # Reference
    'ReferenceDistance',
    'ReferenceComparison',
    'ReferencePopulationManager',
    # Classification
    'HYPOTHESIS_CATEGORIES',
    'META_CATEGORIES',
    'SoftProbabilisticClassifier',
    'MetaCategoryAssigner',
    # Uncertainty
    'UncertaintyMetrics',
    'UncertaintyEstimator',
    # Output
    'CategorizationResult',
    'CategorizationReportGenerator',
]
