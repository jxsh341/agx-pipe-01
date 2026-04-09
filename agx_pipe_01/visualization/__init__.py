"""
Visualization Module
=====================
Publication-ready figures for AGX-PIPE-01.

Includes:
- Multi-wavelength light curves
- Latent space projections
- Sky maps
- Score distributions
"""

from .plots import (
    StyleConfig,
    setup_style,
    LightCurvePlotter,
    LatentSpacePlotter,
    SkyMapPlotter,
    ScoreDistributionPlotter,
    CategorizationPlotter,
    VisualizationPipeline,
)

__all__ = [
    'StyleConfig',
    'setup_style',
    'LightCurvePlotter',
    'LatentSpacePlotter',
    'SkyMapPlotter',
    'ScoreDistributionPlotter',
    'CategorizationPlotter',
    'VisualizationPipeline',
]
