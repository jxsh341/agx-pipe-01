"""
Anomaly Detection Module
=========================
Ensemble anomaly detection using HDBSCAN and Isolation Forest.
Computes multi-factor discovery confidence scores.
"""

from .detection import (
    AnomalyScores,
    HDBSCANAnomalyDetector,
    IsolationForestDetector,
    EnsembleAnomalyDetector,
    AnomalyThresholdOptimizer,
)

__all__ = [
    'AnomalyScores',
    'HDBSCANAnomalyDetector',
    'IsolationForestDetector',
    'EnsembleAnomalyDetector',
    'AnomalyThresholdOptimizer',
]
