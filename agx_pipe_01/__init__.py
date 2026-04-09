"""
AGX-PIPE-01 v1.1 - Astrophysical Discovery Pipeline
====================================================

An unsupervised machine-learning pipeline designed to discover 
previously unknown astrophysical objects using multi-wavelength
time-domain survey data.

Optimized for RTX 3050 GPU (~8GB VRAM).
"""

import os

# Global fix for PermissionError in some Windows environments when creating SSL context
# This unsets SSLKEYLOGFILE which can cause issues with Avast/AVG or security proxies
if 'SSLKEYLOGFILE' in os.environ:
    del os.environ['SSLKEYLOGFILE']

__version__ = "1.1.0"
__author__ = "AGX-PIPE-01 Team"

from .config import PipelineConfig, DEFAULT_CONFIG

__all__ = ['PipelineConfig', 'DEFAULT_CONFIG']
