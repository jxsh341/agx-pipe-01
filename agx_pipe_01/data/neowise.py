"""
NEOWISE Data Loader Module
==========================
Handles loading and preprocessing of NEOWISE infrared time-series data.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Union
from dataclasses import dataclass
import warnings


@dataclass
class NEOWISEEpoch:
    """Represents a single NEOWISE observation epoch."""
    mjd: float  # Modified Julian Date
    w1_mag: float
    w1_unc: float
    w2_mag: float
    w2_unc: float
    quality_flag: int
    frame_id: str
    ra: float
    dec: float


@dataclass
class NEOWISELightCurve:
    """Complete NEOWISE light curve for a single object."""
    object_id: str
    ra: float
    dec: float
    epochs: List[NEOWISEEpoch]
    w1_mean: float
    w2_mean: float
    w1_std: float
    w2_std: float
    n_epochs: int


class NEOWISEDataLoader:
    """
    Loader for NEOWISE time-series data.
    
    Supports:
    - CSV/Parquet file loading
    - Quality filtering
    - Sequence padding/masking
    - Delta magnitude computation
    """
    
    def __init__(
        self,
        data_path: Optional[Union[str, Path]] = None,
        epochs_target: int = 64,
        bands: List[str] = None,
        uncertainty_threshold: float = 0.2,
        quality_flags: List[int] = None,
    ):
        """
        Initialize NEOWISE data loader.
        
        Args:
            data_path: Path to NEOWISE data file (CSV/Parquet)
            epochs_target: Target number of epochs (default: 64)
            bands: Photometric bands to use (default: ['W1', 'W2'])
            uncertainty_threshold: Maximum acceptable uncertainty (mag)
            quality_flags: Acceptable quality flag values
        """
        self.data_path = Path(data_path) if data_path else None
        self.epochs_target = epochs_target
        self.bands = bands or ['W1', 'W2']
        self.uncertainty_threshold = uncertainty_threshold
        self.quality_flags = quality_flags or [0, 1, 2]
        
        self._data: Optional[pd.DataFrame] = None
        self._light_curves: Dict[str, NEOWISELightCurve] = {}
        self._stats: Dict[str, float] = {}
        
    def load_from_file(
        self,
        filepath: Union[str, Path],
        object_id_col: str = 'object_id',
        mjd_col: str = 'mjd',
        w1_mag_col: str = 'w1_mag',
        w1_unc_col: str = 'w1_unc',
        w2_mag_col: str = 'w2_mag',
        w2_unc_col: str = 'w2_unc',
        quality_col: str = 'quality_flag',
        ra_col: str = 'ra',
        dec_col: str = 'dec',
        frame_id_col: str = 'frame_id',
    ) -> pd.DataFrame:
        """
        Load NEOWISE data from file.
        
        Args:
            filepath: Path to data file
            object_id_col: Column name for object identifier
            mjd_col: Column name for Modified Julian Date
            w1_mag_col: Column name for W1 magnitude
            w1_unc_col: Column name for W1 uncertainty
            w2_mag_col: Column name for W2 magnitude
            w2_unc_col: Column name for W2 uncertainty
            quality_col: Column name for quality flag
            ra_col: Column name for Right Ascension
            dec_col: Column name for Declination
            frame_id_col: Column name for frame identifier
            
        Returns:
            Loaded DataFrame
        """
        filepath = Path(filepath)
        
        if filepath.suffix == '.parquet':
            self._data = pd.read_parquet(filepath)
        elif filepath.suffix == '.csv':
            self._data = pd.read_csv(filepath)
        else:
            raise ValueError(f"Unsupported file format: {filepath.suffix}")
        
        # Standardize column names
        self._column_map = {
            'object_id': object_id_col,
            'mjd': mjd_col,
            'w1_mag': w1_mag_col,
            'w1_unc': w1_unc_col,
            'w2_mag': w2_mag_col,
            'w2_unc': w2_unc_col,
            'quality_flag': quality_col,
            'ra': ra_col,
            'dec': dec_col,
            'frame_id': frame_id_col,
        }
        
        # Validate required columns
        required = list(self._column_map.values())
        missing = [c for c in required if c not in self._data.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        
        return self._data
    
    def load_from_dict(
        self,
        data: Dict[str, List],
        column_map: Optional[Dict[str, str]] = None,
    ) -> pd.DataFrame:
        """
        Load NEOWISE data from dictionary.
        
        Args:
            data: Dictionary with column names as keys
            column_map: Optional mapping to standard column names
            
        Returns:
            Loaded DataFrame
        """
        self._data = pd.DataFrame(data)
        
        if column_map:
            self._column_map = column_map
        else:
            self._column_map = {k: k for k in self._data.columns}
            
        return self._data
    
    def filter_quality(
        self,
        data: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Filter epochs based on quality flags and uncertainty.
        
        Args:
            data: DataFrame to filter (uses internal _data if None)
            
        Returns:
            Filtered DataFrame
        """
        if data is None:
            data = self._data
        if data is None:
            raise ValueError("No data loaded")
        
        mask = pd.Series(True, index=data.index)
        
        # Quality flag filter
        if self.quality_flags is not None:
            qcol = self._column_map.get('quality_flag', 'quality_flag')
            mask &= data[qcol].isin(self.quality_flags)
        
        # Uncertainty filters
        for band in ['W1', 'W2']:
            unc_col = self._column_map.get(f'w{band[-1].lower()}_unc', f'w{band[-1].lower()}_unc')
            if unc_col in data.columns:
                mask &= data[unc_col] <= self.uncertainty_threshold
        
        filtered = data[mask].copy()
        
        # Add quality mask column
        filtered['_quality_mask'] = True
        data['_quality_mask'] = mask
        
        return filtered
    
    def compute_delta_magnitudes(
        self,
        data: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Compute delta magnitudes (deviation from mean) for each band.
        
        Args:
            data: DataFrame to process
            
        Returns:
            DataFrame with delta magnitude columns
        """
        if data is None:
            data = self._data
        if data is None:
            raise ValueError("No data loaded")
        
        result = data.copy()
        
        # Group by object and compute mean magnitudes
        obj_col = self._column_map.get('object_id', 'object_id')
        
        for band in ['W1', 'W2']:
            mag_col = self._column_map.get(f'w{band[-1].lower()}_mag', f'w{band[-1].lower()}_mag')
            delta_col = f'delta_{band[-1].lower()}'
            
            # Compute per-object mean
            means = data.groupby(obj_col)[mag_col].transform('mean')
            result[delta_col] = data[mag_col] - means
            
            # Store normalization stats
            self._stats[f'{delta_col}_mean'] = result[delta_col].mean()
            self._stats[f'{delta_col}_std'] = result[delta_col].std()
        
        return result
    
    def create_sequences(
        self,
        data: Optional[pd.DataFrame] = None,
        return_masks: bool = True,
        return_weights: bool = True,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], List[str]]:
        """
        Create fixed-length sequences for each object.
        
        Args:
            data: DataFrame to process
            return_masks: Whether to return validity masks
            return_weights: Whether to return epoch weights
            
        Returns:
            Tuple of (sequences, masks, weights, object_ids)
            - sequences: (N_objects, N_epochs, N_features)
            - masks: (N_objects, N_epochs) boolean mask
            - weights: (N_objects, N_epochs) epoch weights
            - object_ids: list of object identifiers
        """
        if data is None:
            data = self._data
        if data is None:
            raise ValueError("No data loaded")
        
        obj_col = self._column_map.get('object_id', 'object_id')
        mjd_col = self._column_map.get('mjd', 'mjd')
        
        # Feature columns (delta magnitudes if available, else raw)
        feature_cols = []
        for band in self.bands:
            delta_col = f'delta_{band[-1].lower()}'
            if delta_col in data.columns:
                feature_cols.append(delta_col)
            else:
                mag_col = self._column_map.get(f'w{band[-1].lower()}_mag', f'w{band[-1].lower()}_mag')
                feature_cols.append(mag_col)
        
        # Add uncertainties as features
        for band in self.bands:
            unc_col = self._column_map.get(f'w{band[-1].lower()}_unc', f'w{band[-1].lower()}_unc')
            if unc_col in data.columns:
                feature_cols.append(unc_col)
        
        # Group by object
        grouped = data.groupby(obj_col)
        object_ids = []
        sequences = []
        masks = []
        weights = []
        
        for obj_id, group in grouped:
            # Sort by time
            group = group.sort_values(mjd_col)
            
            # Extract features
            features = group[feature_cols].values
            
            # Pad or truncate to target length
            n_epochs = len(features)
            if n_epochs < self.epochs_target:
                # Pad with zeros
                pad_width = self.epochs_target - n_epochs
                features = np.pad(
                    features,
                    ((0, pad_width), (0, 0)),
                    mode='constant',
                    constant_values=0
                )
                mask = np.concatenate([
                    np.ones(n_epochs, dtype=bool),
                    np.zeros(pad_width, dtype=bool)
                ])
            else:
                # Truncate
                features = features[:self.epochs_target]
                mask = np.ones(self.epochs_target, dtype=bool)
            
            # Compute epoch weights (down-weight noisy epochs)
            if return_weights:
                # Use uncertainty to weight epochs
                unc_cols = [c for c in feature_cols if 'unc' in c]
                if unc_cols:
                    unc_values = group[unc_cols].values.mean(axis=1) if len(unc_cols) > 1 else group[unc_cols[0]].values
                    
                    if len(unc_values) < self.epochs_target:
                        # Pad weights
                        unc_values = np.pad(
                            unc_values,
                            (0, self.epochs_target - len(unc_values)),
                            mode='constant',
                            constant_values=self.uncertainty_threshold * 2
                        )
                    else:
                        unc_values = unc_values[:self.epochs_target]
                    
                    # Inverse uncertainty weighting
                    weight = np.clip(1.0 - (unc_values / (self.uncertainty_threshold * 2)), 0.1, 1.0)
                else:
                    weight = np.ones(self.epochs_target)
            else:
                weight = None
            
            object_ids.append(obj_id)
            sequences.append(features)
            masks.append(mask)
            if weight is not None:
                weights.append(weight)
        
        sequences = np.stack(sequences, axis=0).astype(np.float32)
        masks = np.stack(masks, axis=0) if return_masks else None
        weights = np.stack(weights, axis=0).astype(np.float32) if return_weights and weights else None
        
        return sequences, masks, weights, object_ids
    
    def build_light_curves(
        self,
        data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, NEOWISELightCurve]:
        """
        Build NEOWISELightCurve objects for each source.
        
        Args:
            data: DataFrame to process
            
        Returns:
            Dictionary mapping object_id to NEOWISELightCurve
        """
        if data is None:
            data = self._data
        if data is None:
            raise ValueError("No data loaded")
        
        obj_col = self._column_map.get('object_id', 'object_id')
        mjd_col = self._column_map.get('mjd', 'mjd')
        
        light_curves = {}
        
        for obj_id, group in data.groupby(obj_col):
            group = group.sort_values(mjd_col)
            
            epochs = []
            for _, row in group.iterrows():
                epoch = NEOWISEEpoch(
                    mjd=row[mjd_col],
                    w1_mag=row[self._column_map.get('w1_mag', 'w1_mag')],
                    w1_unc=row[self._column_map.get('w1_unc', 'w1_unc')],
                    w2_mag=row[self._column_map.get('w2_mag', 'w2_mag')],
                    w2_unc=row[self._column_map.get('w2_unc', 'w2_unc')],
                    quality_flag=row[self._column_map.get('quality_flag', 'quality_flag')],
                    frame_id=row.get(self._column_map.get('frame_id', 'frame_id'), ''),
                    ra=row[self._column_map.get('ra', 'ra')],
                    dec=row[self._column_map.get('dec', 'dec')],
                )
                epochs.append(epoch)
            
            w1_col = self._column_map.get('w1_mag', 'w1_mag')
            w2_col = self._column_map.get('w2_mag', 'w2_mag')
            
            light_curves[obj_id] = NEOWISELightCurve(
                object_id=obj_id,
                ra=group[self._column_map.get('ra', 'ra')].iloc[0],
                dec=group[self._column_map.get('dec', 'dec')].iloc[0],
                epochs=epochs,
                w1_mean=group[w1_col].mean(),
                w2_mean=group[w2_col].mean(),
                w1_std=group[w1_col].std(),
                w2_std=group[w2_col].std(),
                n_epochs=len(epochs),
            )
        
        self._light_curves = light_curves
        return light_curves
    
    def get_coordinates(self) -> pd.DataFrame:
        """
        Get RA/Dec coordinates for all objects.
        
        Returns:
            DataFrame with object_id, ra, dec
        """
        if self._data is None:
            raise ValueError("No data loaded")
        
        obj_col = self._column_map.get('object_id', 'object_id')
        ra_col = self._column_map.get('ra', 'ra')
        dec_col = self._column_map.get('dec', 'dec')
        
        coords = self._data[[obj_col, ra_col, dec_col]].drop_duplicates(subset=[obj_col])
        coords.columns = ['object_id', 'ra', 'dec']
        
        return coords
    
    @property
    def statistics(self) -> Dict[str, float]:
        """Get computed statistics."""
        return self._stats.copy()
    
    @property
    def light_curves(self) -> Dict[str, NEOWISELightCurve]:
        """Get built light curves."""
        return self._light_curves
    
    @property
    def n_objects(self) -> int:
        """Get number of unique objects."""
        if self._data is None:
            return 0
        obj_col = self._column_map.get('object_id', 'object_id')
        return self._data[obj_col].nunique()
