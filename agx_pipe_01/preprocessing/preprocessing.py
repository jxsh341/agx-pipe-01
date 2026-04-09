"""
Preprocessing Pipeline Module
==============================
Handles quality filtering, normalization, and sequence preparation
for multi-wavelength time-domain data.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
import warnings

import torch
from torch.utils.data import Dataset, DataLoader

__all__ = [
    'PreprocessingStats',
    'TimeSeriesNormalizer',
    'QualityFilter',
    'SequencePadder',
    'MultiSurveyDataset',
    'PreprocessingPipeline',
]


@dataclass
class PreprocessingStats:
    """Statistics from preprocessing."""
    neowise_mean: np.ndarray
    neowise_std: np.ndarray
    hubble_mean: np.ndarray
    hubble_std: np.ndarray
    n_objects_filtered: int
    n_epochs_filtered: int


class TimeSeriesNormalizer:
    """
    Normalizer for time-series photometric data.
    
    Supports multiple normalization strategies:
    - Standard (z-score)
    - Min-max
    - Robust (median/IQR)
    """
    
    def __init__(
        self,
        method: str = 'standard',
        epsilon: float = 1e-8,
    ):
        """
        Initialize normalizer.
        
        Args:
            method: Normalization method ('standard', 'minmax', 'robust')
            epsilon: Small value for numerical stability
        """
        self.method = method
        self.epsilon = epsilon
        self._stats: Dict[str, np.ndarray] = {}
        
    def fit(self, data: np.ndarray, mask: Optional[np.ndarray] = None):
        """
        Compute normalization statistics.
        
        Args:
            data: Input data (N_samples, N_features) or (N_samples, N_epochs, N_features)
            mask: Valid data mask (same shape as data)
        """
        if mask is not None:
            valid_data = data[mask]
        else:
            valid_data = data.reshape(-1, data.shape[-1])
        
        if self.method == 'standard':
            self._stats['mean'] = np.mean(valid_data, axis=0)
            self._stats['std'] = np.std(valid_data, axis=0) + self.epsilon
        elif self.method == 'minmax':
            self._stats['min'] = np.min(valid_data, axis=0)
            self._stats['max'] = np.max(valid_data, axis=0) + self.epsilon
        elif self.method == 'robust':
            self._stats['median'] = np.median(valid_data, axis=0)
            q75 = np.percentile(valid_data, 75, axis=0)
            q25 = np.percentile(valid_data, 25, axis=0)
            self._stats['iqr'] = q75 - q25 + self.epsilon
        else:
            raise ValueError(f"Unknown normalization method: {self.method}")
        
        return self
    
    def transform(self, data: np.ndarray) -> np.ndarray:
        """
        Apply normalization.
        
        Args:
            data: Input data
            
        Returns:
            Normalized data
        """
        if self.method == 'standard':
            return (data - self._stats['mean']) / self._stats['std']
        elif self.method == 'minmax':
            return (data - self._stats['min']) / (self._stats['max'] - self._stats['min'])
        elif self.method == 'robust':
            return (data - self._stats['median']) / self._stats['iqr']
        else:
            return data
    
    def fit_transform(
        self,
        data: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Fit and transform in one step."""
        self.fit(data, mask)
        return self.transform(data)
    
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """
        Reverse normalization.
        
        Args:
            data: Normalized data
            
        Returns:
            Original-scale data
        """
        if self.method == 'standard':
            return data * self._stats['std'] + self._stats['mean']
        elif self.method == 'minmax':
            return data * (self._stats['max'] - self._stats['min']) + self._stats['min']
        elif self.method == 'robust':
            return data * self._stats['iqr'] + self._stats['median']
        else:
            return data


class QualityFilter:
    """
    Filter for low-quality epochs based on survey flags and uncertainties.
    """
    
    def __init__(
        self,
        uncertainty_threshold: float = 0.2,
        quality_flags: Optional[List[int]] = None,
        snr_threshold: float = 3.0,
    ):
        """
        Initialize quality filter.
        
        Args:
            uncertainty_threshold: Maximum acceptable uncertainty
            quality_flags: Acceptable quality flag values
            snr_threshold: Minimum signal-to-noise ratio
        """
        self.uncertainty_threshold = uncertainty_threshold
        self.quality_flags = quality_flags or [0, 1, 2]
        self.snr_threshold = snr_threshold
        
    def filter(
        self,
        data: pd.DataFrame,
        uncertainty_cols: List[str],
        quality_col: str,
        magnitude_cols: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Apply quality filtering.
        
        Args:
            data: Input DataFrame
            uncertainty_cols: Columns containing uncertainty values
            quality_col: Column containing quality flags
            magnitude_cols: Columns containing magnitudes (for SNR)
            
        Returns:
            Filtered DataFrame with '_quality_mask' column
        """
        mask = pd.Series(True, index=data.index)
        
        # Quality flag filter
        if self.quality_flags is not None and quality_col in data.columns:
            mask &= data[quality_col].isin(self.quality_flags)
        
        # Uncertainty filter
        for col in uncertainty_cols:
            if col in data.columns:
                mask &= data[col] <= self.uncertainty_threshold
        
        # SNR filter
        if magnitude_cols is not None:
            for mag_col in magnitude_cols:
                unc_col = mag_col.replace('mag', 'unc')
                if mag_col in data.columns and unc_col in data.columns:
                    snr = np.abs(data[mag_col]) / (data[unc_col] + 1e-10)
                    mask &= snr >= self.snr_threshold
        
        data['_quality_mask'] = mask
        return data
    
    def compute_weights(
        self,
        data: pd.DataFrame,
        uncertainty_cols: List[str],
        method: str = 'inverse',
    ) -> np.ndarray:
        """
        Compute epoch weights based on uncertainties.
        
        Args:
            data: Input DataFrame
            uncertainty_cols: Columns containing uncertainty values
            method: Weighting method ('inverse', 'exponential', 'linear')
            
        Returns:
            Weight array
        """
        if not uncertainty_cols:
            return np.ones(len(data))
        
        # Average uncertainty across columns
        unc_data = data[uncertainty_cols].values
        avg_unc = np.mean(unc_data, axis=1)
        
        if method == 'inverse':
            weights = 1.0 / (avg_unc + self.uncertainty_threshold)
            weights = weights / weights.max()
        elif method == 'exponential':
            weights = np.exp(-avg_unc / self.uncertainty_threshold)
        elif method == 'linear':
            weights = np.clip(1.0 - avg_unc / (2 * self.uncertainty_threshold), 0.1, 1.0)
        else:
            weights = np.ones(len(data))
        
        return weights


class SequencePadder:
    """
    Creates fixed-length sequences with masking for variable-length data.
    """
    
    def __init__(
        self,
        target_length: int,
        pad_value: float = 0.0,
        truncate: bool = True,
    ):
        """
        Initialize sequence padder.
        
        Args:
            target_length: Target sequence length
            pad_value: Value for padding
            truncate: Whether to truncate longer sequences
        """
        self.target_length = target_length
        self.pad_value = pad_value
        self.truncate = truncate
        
    def pad(
        self,
        sequences: List[np.ndarray],
        return_masks: bool = True,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Pad sequences to fixed length.
        
        Args:
            sequences: List of variable-length sequences
            return_masks: Whether to return validity masks
            
        Returns:
            Padded array (N_sequences, target_length, N_features)
            and optionally mask array
        """
        n_features = sequences[0].shape[-1] if sequences[0].ndim > 1 else 1
        
        padded = np.full(
            (len(sequences), self.target_length, n_features),
            self.pad_value,
            dtype=np.float32,
        )
        
        masks = np.zeros((len(sequences), self.target_length), dtype=bool)
        
        for i, seq in enumerate(sequences):
            seq_len = len(seq)
            
            if seq_len >= self.target_length:
                if self.truncate:
                    padded[i, :self.target_length] = seq[:self.target_length]
                    masks[i, :self.target_length] = True
                else:
                    raise ValueError(f"Sequence length {seq_len} exceeds target {self.target_length}")
            else:
                padded[i, :seq_len] = seq
                masks[i, :seq_len] = True
        
        if return_masks:
            return padded, masks
        return padded


class MultiSurveyDataset(Dataset):
    """
    PyTorch Dataset for multi-survey time-series data.
    
    Handles batching of NEOWISE, Hubble, and optional survey data
    with proper masking and weighting.
    """
    
    def __init__(
        self,
        neowise_sequences: np.ndarray,
        neowise_masks: np.ndarray,
        neowise_weights: Optional[np.ndarray] = None,
        neowise_mjds: Optional[np.ndarray] = None,
        hubble_sequences: Optional[np.ndarray] = None,
        hubble_masks: Optional[np.ndarray] = None,
        object_ids: Optional[List[str]] = None,
        coordinates: Optional[np.ndarray] = None,
    ):
        """
        Initialize dataset.
        
        Args:
            neowise_sequences: NEOWISE data (N, T_neo, F_neo)
            neowise_masks: NEOWISE validity masks (N, T_neo)
            neowise_weights: NEOWISE epoch weights (N, T_neo)
            hubble_sequences: Hubble data (N, T_hub, F_hub)
            hubble_masks: Hubble validity masks (N, T_hub)
            object_ids: Object identifiers
            coordinates: RA/Dec coordinates (N, 2)
        """
        self.neowise = torch.FloatTensor(neowise_sequences.astype(np.float32))
        self.neowise_masks = torch.BoolTensor(neowise_masks.astype(bool))
        self.neowise_weights = (
            torch.FloatTensor(neowise_weights.astype(np.float32)) 
            if neowise_weights is not None else None
        )
        self.neowise_mjds = (
            torch.FloatTensor(neowise_mjds.astype(np.float32))
            if neowise_mjds is not None else None
        )
        
        if hubble_sequences is not None:
            self.hubble = torch.FloatTensor(hubble_sequences)
            self.hubble_masks = torch.BoolTensor(hubble_masks)
        else:
            self.hubble = None
            self.hubble_masks = None
        
        self.object_ids = object_ids or [str(i) for i in range(len(neowise_sequences))]
        self.coordinates = coordinates
        
    def __len__(self) -> int:
        return len(self.neowise)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {
            'neowise': self.neowise[idx],
            'neowise_mask': self.neowise_masks[idx],
            'object_id': self.object_ids[idx],
        }
        
        if self.neowise_weights is not None:
            item['neowise_weights'] = self.neowise_weights[idx]
        
        if self.neowise_mjds is not None:
            item['neowise_mjd'] = self.neowise_mjds[idx]
        
        if self.hubble is not None:
            item['hubble'] = self.hubble[idx]
            item['hubble_mask'] = self.hubble_masks[idx]
        
        if self.coordinates is not None:
            item['coordinates'] = torch.FloatTensor(self.coordinates[idx])
        
        return item


class PreprocessingPipeline:
    """
    Complete preprocessing pipeline for AGX-PIPE-01.
    
    Orchestrates quality filtering, normalization, and sequence
    preparation for multi-wavelength data.
    """
    
    def __init__(
        self,
        neowise_epochs: int = 64,
        hubble_epochs: int = 8,
        uncertainty_threshold: float = 0.2,
        quality_flags: Optional[List[int]] = None,
        normalize: bool = True,
        log_scale_hubble: bool = True,
    ):
        """
        Initialize preprocessing pipeline.
        
        Args:
            neowise_epochs: Target NEOWISE sequence length
            hubble_epochs: Target Hubble sequence length
            uncertainty_threshold: Max acceptable uncertainty
            quality_flags: Acceptable quality flags
            normalize: Whether to normalize data
            log_scale_hubble: Whether to log-scale Hubble fluxes
        """
        self.neowise_epochs = neowise_epochs
        self.hubble_epochs = hubble_epochs
        self.log_scale_hubble = log_scale_hubble
        
        self.quality_filter = QualityFilter(
            uncertainty_threshold=uncertainty_threshold,
            quality_flags=quality_flags,
        )
        
        self.neowise_normalizer = TimeSeriesNormalizer(method='standard')
        self.hubble_normalizer = TimeSeriesNormalizer(method='standard')
        
        self.neowise_padder = SequencePadder(
            target_length=neowise_epochs,
            pad_value=0.0,
        )
        
        self.hubble_padder = SequencePadder(
            target_length=hubble_epochs,
            pad_value=0.0,
        )
        
        self._stats: Optional[PreprocessingStats] = None
        self._normalize = normalize
        
    def process_neowise(
        self,
        data: pd.DataFrame,
        object_id_col: str = 'object_id',
        mjd_col: str = 'mjd',
        magnitude_cols: List[str] = None,
        uncertainty_cols: List[str] = None,
        quality_col: str = 'quality_flag',
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], np.ndarray]:
        """
        Process NEOWISE data.
        
        Args:
            data: NEOWISE DataFrame
            object_id_col: Object ID column
            mjd_col: Time column
            magnitude_cols: Magnitude columns
            uncertainty_cols: Uncertainty columns
            quality_col: Quality flag column
            
        Returns:
            Tuple of (sequences, masks, weights, object_ids, mjds)
        """
        # Quality filtering
        filtered = self.quality_filter.filter(
            data,
            uncertainty_cols=uncertainty_cols or [],
            quality_col=quality_col,
            magnitude_cols=magnitude_cols,
        )
        
        # Compute global epoch weights, then map per-object inside the loop
        weights_array = self.quality_filter.compute_weights(
            filtered,
            uncertainty_cols=uncertainty_cols or [],
        )
        weights_series = pd.Series(weights_array, index=filtered.index)
        
        # Group by object and create sequences
        grouped = filtered.groupby(object_id_col)
        sequences = []
        masks = []
        weight_seqs = []
        object_ids = []
        mjd_seqs = []
        
        for obj_id, group in grouped:
            group = group.sort_values(mjd_col)
            
            # Extract features
            features = []
            for col in (magnitude_cols or []):
                if col in group.columns:
                    features.append(group[col].values)
            
            if not features:
                continue
            
            # Stack features
            seq = np.stack(features, axis=-1)
            
            # Pad/truncate
            padded, mask = self.neowise_padder.pad([seq], return_masks=True)
            
            # Weight sequence (per-object subset of global weights)
            obj_weights = weights_series.loc[group.index].values
            if len(obj_weights) >= self.neowise_epochs:
                w_seq = obj_weights[:self.neowise_epochs]
            else:
                pad_width = self.neowise_epochs - len(obj_weights)
                pad_value = float(obj_weights.mean()) if len(obj_weights) > 0 else 1.0
                w_seq = np.pad(
                    obj_weights,
                    (0, pad_width),
                    mode='constant',
                    constant_values=pad_value,
                )
            
            # Pad MJD sequence
            mjd_vals = group[mjd_col].values
            if len(mjd_vals) >= self.neowise_epochs:
                m_seq = mjd_vals[:self.neowise_epochs]
            else:
                m_seq = np.pad(
                    mjd_vals,
                    (0, self.neowise_epochs - len(mjd_vals)),
                    mode='constant',
                    constant_values=0.0,
                )

            sequences.append(padded[0])
            masks.append(mask[0])
            weight_seqs.append(w_seq)
            object_ids.append(obj_id)
            mjd_seqs.append(m_seq)
        
        sequences = np.stack(sequences, axis=0)
        masks = np.stack(masks, axis=0)
        weight_seqs = np.stack(weight_seqs, axis=0)
        mjd_seqs = np.stack(mjd_seqs, axis=0)
        
        # Normalize
        if self._normalize:
            sequences = self.neowise_normalizer.fit_transform(sequences, masks)
        
        # Store statistics
        self._stats = PreprocessingStats(
            neowise_mean=self.neowise_normalizer._stats.get('mean', np.zeros(1)),
            neowise_std=self.neowise_normalizer._stats.get('std', np.ones(1)),
            hubble_mean=np.zeros(1),
            hubble_std=np.ones(1),
            n_objects_filtered=len(object_ids),
            n_epochs_filtered=int((~masks).sum()),
        )
        
        return sequences, masks, weight_seqs, object_ids, mjd_seqs
    
    def process_hubble(
        self,
        fluxes: Dict[str, List[float]],
        object_ids: List[str],
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Process Hubble photometry data.
        
        Args:
            fluxes: Dictionary mapping object_id to flux list
            object_ids: Object identifiers
            
        Returns:
            Tuple of (sequences, masks, valid_object_ids)
        """
        sequences = []
        masks = []
        valid_ids = []
        
        for obj_id in object_ids:
            flux_list = fluxes.get(obj_id, [])
            
            if not flux_list:
                continue
            
            # Log-scale if configured
            if self.log_scale_hubble:
                flux_list = [np.log10(max(f, 1e-10)) for f in flux_list]
            
            seq = np.array(flux_list).reshape(-1, 1)
            padded, mask = self.hubble_padder.pad([seq], return_masks=True)
            
            sequences.append(padded[0])
            masks.append(mask[0])
            valid_ids.append(obj_id)
        
        if not sequences:
            return np.array([]), np.array([]), []
        
        sequences = np.stack(sequences, axis=0)
        masks = np.stack(masks, axis=0)
        
        # Normalize
        if self._normalize:
            sequences = self.hubble_normalizer.fit_transform(sequences, masks)
            self._stats.hubble_mean = self.hubble_normalizer._stats.get('mean', np.zeros(1))
            self._stats.hubble_std = self.hubble_normalizer._stats.get('std', np.ones(1))
        
        return sequences, masks, valid_ids
    
    def create_dataloader(
        self,
        neowise_sequences: np.ndarray,
        neowise_masks: np.ndarray,
        neowise_weights: np.ndarray,
        neowise_mjds: Optional[np.ndarray] = None,
        hubble_sequences: Optional[np.ndarray] = None,
        hubble_masks: Optional[np.ndarray] = None,
        object_ids: Optional[List[str]] = None,
        coordinates: Optional[np.ndarray] = None,
        batch_size: int = 32,
        shuffle: bool = True,
        num_workers: int = 0,
        pin_memory: bool = False,
    ) -> DataLoader:
        """
        Create PyTorch DataLoader.
        
        Args:
            neowise_sequences: NEOWISE data
            neowise_masks: NEOWISE masks
            neowise_weights: NEOWISE weights
            hubble_sequences: Hubble data
            hubble_masks: Hubble masks
            object_ids: Object identifiers
            coordinates: RA/Dec coordinates
            batch_size: Batch size
            shuffle: Whether to shuffle
            num_workers: Number of data loading workers
            
        Returns:
            PyTorch DataLoader
        """
        dataset = MultiSurveyDataset(
            neowise_sequences=neowise_sequences,
            neowise_masks=neowise_masks,
            neowise_weights=neowise_weights,
            neowise_mjds=neowise_mjds,
            hubble_sequences=hubble_sequences,
            hubble_masks=hubble_masks,
            object_ids=object_ids,
            coordinates=coordinates,
        )
        
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
    
    @property
    def statistics(self) -> Optional[PreprocessingStats]:
        """Get preprocessing statistics."""
        return self._stats
