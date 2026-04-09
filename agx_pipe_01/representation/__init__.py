"""
Representation Learning Module
===============================
LSTM autoencoders and TCN for learning compact representations
of multi-wavelength time-series data.
"""

from .models import (
    MaskedLSTM,
    NeowiseLSTMAutoencoder,
    HubbleLSTMAutoencoder,
    TemporalConvNet,
    CombinedEmbedder,
    ReconstructionLoss,
    AutoencoderTrainer,
)

__all__ = [
    'MaskedLSTM',
    'NeowiseLSTMAutoencoder',
    'HubbleLSTMAutoencoder',
    'TemporalConvNet',
    'CombinedEmbedder',
    'ReconstructionLoss',
    'AutoencoderTrainer',
]
