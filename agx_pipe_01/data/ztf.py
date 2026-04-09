"""
ZTF Data Loader Module
======================
Handles loading and preprocessing of ZTF optical time-series data.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass


@dataclass
class ZTFEpoch:
    """Represents a single ZTF observation epoch."""
    mjd: float
    mag: float
    magerr: float
    band: str  # 'zg', 'zr', 'zi'
    catflags: int


@dataclass
class ZTFLightCurve:
    """Complete ZTF light curve for a single object across multiple bands."""
    object_id: str
    epochs: List[ZTFEpoch]
    g_mean: float
    r_mean: float
    i_mean: float
    n_epochs: int


class ZTFDataLoader:
    """
    Loader for ZTF optical time-series data.
    """
    
    def __init__(
        self,
        epochs_target: int = 64,
        bands: List[str] = None,
        uncertainty_threshold: float = 0.5,
        allowed_flags: List[int] = None,
    ):
        """
        Initialize ZTF data loader.
        
        Args:
            epochs_target: Target number of epochs (unused if combining with NEOWISE)
            bands: Photometric bands to use (default: ['zg', 'zr', 'zi'])
            uncertainty_threshold: Maximum acceptable uncertainty (magerr)
            allowed_flags: Acceptable catflags values (0 = unaffected)
        """
        self.epochs_target = epochs_target
        self.bands = bands or ['zg', 'zr', 'zi']
        self.uncertainty_threshold = uncertainty_threshold
        self.allowed_flags = allowed_flags or [0, 32768] # 32768 is sometimes a benign warning
        
        self._data: Optional[pd.DataFrame] = None
        self._light_curves: Dict[str, ZTFLightCurve] = {}
        self._stats: Dict[str, float] = {}

    def load_from_dict(
        self,
        data: Dict[str, List]
    ) -> pd.DataFrame:
        self._data = pd.DataFrame(data)
        return self._data
        
    def filter_quality(self, data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        if data is None:
            data = self._data
        if data is None:
            raise ValueError("No data loaded")
        
        mask = pd.Series(True, index=data.index)
        
        if self.allowed_flags is not None:
            mask &= data['catflags'].isin(self.allowed_flags)
            
        mask &= data['magerr'] <= self.uncertainty_threshold
        
        filtered = data[mask].copy()
        
        filtered['_quality_mask'] = True
        data['_quality_mask'] = mask
        
        return filtered

    def build_light_curves(self, data: Optional[pd.DataFrame] = None) -> Dict[str, ZTFLightCurve]:
        """
        Build ZTFLightCurve objects for each source.
        """
        if data is None:
            data = self._data
        if data is None:
            raise ValueError("No data loaded")
        
        light_curves = {}
        
        for obj_id, group in data.groupby('object_id'):
            group = group.sort_values('mjd')
            
            epochs = []
            for _, row in group.iterrows():
                epochs.append(ZTFEpoch(
                    mjd=row['mjd'],
                    mag=row['mag'],
                    magerr=row['magerr'],
                    band=row['band'],
                    catflags=row['catflags']
                ))
            
            # Means by band
            g_mask = group['band'] == 'zg'
            r_mask = group['band'] == 'zr'
            i_mask = group['band'] == 'zi'
            
            light_curves[obj_id] = ZTFLightCurve(
                object_id=obj_id,
                epochs=epochs,
                g_mean=group[g_mask]['mag'].mean() if g_mask.sum() > 0 else np.nan,
                r_mean=group[r_mask]['mag'].mean() if r_mask.sum() > 0 else np.nan,
                i_mean=group[i_mask]['mag'].mean() if i_mask.sum() > 0 else np.nan,
                n_epochs=len(epochs),
            )
            
        self._light_curves = light_curves
        return light_curves
    @property
    def n_objects(self) -> int:
        """Return number of unique objects in dataset."""
        if self._data is None:
            return 0
        return self._data['object_id'].nunique()
