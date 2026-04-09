"""
Modular Survey Data Loaders
============================
Placeholder modules for Gaia, Pan-STARRS, and 2MASS integration.
Designed for easy extension to additional surveys.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Any, Protocol
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import warnings


@dataclass
class SurveyObservation:
    """Generic survey observation."""
    mjd: float
    band: str
    magnitude: float
    uncertainty: float
    quality_flag: int = 0


@dataclass
class SurveyLightCurve:
    """Generic survey light curve."""
    object_id: str
    ra: float
    dec: float
    observations: List[SurveyObservation]
    survey_name: str
    n_observations: int
    bands_used: List[str]


class SurveyDataLoader(ABC):
    """
    Abstract base class for survey data loaders.
    
    All survey modules should inherit from this class
    and implement the required methods.
    """
    
    survey_name: str = "base"
    
    def __init__(
        self,
        data_path: Optional[Path] = None,
        cache_dir: Optional[Path] = None,
    ):
        """
        Initialize survey data loader.
        
        Args:
            data_path: Path to survey data
            cache_dir: Directory for caching
        """
        self.data_path = data_path
        self.cache_dir = cache_dir or Path("./cache")
        self._light_curves: Dict[str, SurveyLightCurve] = {}
        self._loaded_ids: set = set()
        
    @abstractmethod
    def load_for_candidate(
        self,
        object_id: str,
        ra: float,
        dec: float,
        **kwargs,
    ) -> Optional[SurveyLightCurve]:
        """
        Load survey data for a single candidate.
        
        Args:
            object_id: Unique object identifier
            ra: Right Ascension (degrees)
            dec: Declination (degrees)
            **kwargs: Survey-specific parameters
            
        Returns:
            SurveyLightCurve or None if no data found
        """
        pass
    
    @abstractmethod
    def create_sequences(
        self,
        object_ids: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Create fixed-length sequences for loaded light curves.
        
        Returns:
            Tuple of (sequences, masks, object_ids)
        """
        pass
    
    def load_batch(
        self,
        candidates: List[Dict[str, Any]],
        progress_callback: Optional[callable] = None,
    ) -> Dict[str, SurveyLightCurve]:
        """
        Load survey data for multiple candidates.
        
        Args:
            candidates: List of dicts with object_id, ra, dec
            progress_callback: Optional callback(current, total)
            
        Returns:
            Dictionary of loaded light curves
        """
        total = len(candidates)
        
        for i, cand in enumerate(candidates):
            self.load_for_candidate(
                object_id=cand['object_id'],
                ra=cand['ra'],
                dec=cand['dec'],
            )
            
            if progress_callback:
                progress_callback(i + 1, total)
        
        return self._light_curves
    
    @property
    def light_curves(self) -> Dict[str, SurveyLightCurve]:
        """Get loaded light curves."""
        return self._light_curves
    
    @property
    def n_loaded(self) -> int:
        """Get number of loaded light curves."""
        return len(self._loaded_ids)


class GaiaDataLoader(SurveyDataLoader):
    """
    Gaia DR3 data loader.
    
    Provides access to Gaia photometry (G, BP, RP bands)
    and astrometric data for cross-validation.
    """
    
    survey_name = "gaia"
    
    def __init__(
        self,
        data_path: Optional[Path] = None,
        cache_dir: Optional[Path] = None,
        use_gdr3: bool = True,
        include_rvs: bool = False,
    ):
        """
        Initialize Gaia data loader.
        
        Args:
            data_path: Path to Gaia data (parquet/csv)
            cache_dir: Cache directory
            use_gdr3: Use Gaia DR3 (vs DR2)
            include_rvs: Include radial velocity data
        """
        super().__init__(data_path, cache_dir)
        self.use_gdr3 = use_gdr3
        self.include_rvs = include_rvs
        
        self.bands = ['G', 'BP', 'RP']
        if include_rvs:
            self.bands.append('RV')
        
        self._data: Optional[pd.DataFrame] = None
        
    def load_from_file(self, filepath: Path) -> pd.DataFrame:
        """Load Gaia data from local file."""
        if filepath.suffix == '.parquet':
            self._data = pd.read_parquet(filepath)
        elif filepath.suffix == '.csv':
            self._data = pd.read_csv(filepath)
        else:
            raise ValueError(f"Unsupported format: {filepath.suffix}")
        return self._data
    
    def load_for_candidate(
        self,
        object_id: str,
        ra: float,
        dec: float,
        search_radius: float = 1.0,  # arcseconds
        **kwargs,
    ) -> Optional[SurveyLightCurve]:
        """
        Load Gaia data for a candidate.
        
        For Gaia, we typically have single-epoch photometry
        with very high precision, useful for cross-validation.
        """
        if object_id in self._loaded_ids:
            return self._light_curves.get(object_id)
        
        # If we have pre-loaded data, query it
        if self._data is not None:
            # Find matching source
            mask = (
                (np.abs(self._data['ra'] - ra) < search_radius / 3600) &
                (np.abs(self._data['dec'] - dec) < search_radius / 3600)
            )
            match = self._data[mask].iloc[0] if mask.any() else None
            
            if match is not None:
                observations = []
                
                # G band
                if 'phot_g_mean_mag' in match:
                    observations.append(SurveyObservation(
                        mjd=match.get('phot_g_mean_mag_epoch', 0),
                        band='G',
                        magnitude=match['phot_g_mean_mag'],
                        uncertainty=match.get('phot_g_mean_flux_error', 0.01),
                    ))
                
                # BP band
                if 'phot_bp_mean_mag' in match:
                    observations.append(SurveyObservation(
                        mjd=match.get('phot_bp_mean_mag_epoch', 0),
                        band='BP',
                        magnitude=match['phot_bp_mean_mag'],
                        uncertainty=match.get('phot_bp_mean_flux_error', 0.01),
                    ))
                
                # RP band
                if 'phot_rp_mean_mag' in match:
                    observations.append(SurveyObservation(
                        mjd=match.get('phot_rp_mean_mag_epoch', 0),
                        band='RP',
                        magnitude=match['phot_rp_mean_mag'],
                        uncertainty=match.get('phot_rp_mean_flux_error', 0.01),
                    ))
                
                if observations:
                    lc = SurveyLightCurve(
                        object_id=object_id,
                        ra=ra,
                        dec=dec,
                        observations=observations,
                        survey_name=self.survey_name,
                        n_observations=len(observations),
                        bands_used=[obs.band for obs in observations],
                    )
                    self._light_curves[object_id] = lc
                    self._loaded_ids.add(object_id)
                    return lc
        
        # Placeholder: In production, query Gaia API
        warnings.warn(f"No Gaia data found for {object_id}")
        return None
    
    def create_sequences(
        self,
        object_ids: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Create sequences from Gaia data."""
        if object_ids is None:
            object_ids = list(self._loaded_ids)
        
        sequences = []
        masks = []
        valid_ids = []
        
        for obj_id in object_ids:
            lc = self._light_curves.get(obj_id)
            if lc is None:
                continue
            
            # Gaia typically has few epochs, use as static features
            features = []
            for band in self.bands:
                band_obs = [obs for obs in lc.observations if obs.band == band]
                if band_obs:
                    features.append(band_obs[0].magnitude)
                else:
                    features.append(0.0)
            
            sequences.append(features)
            masks.append(np.ones(len(features), dtype=bool))
            valid_ids.append(obj_id)
        
        return (
            np.array(sequences, dtype=np.float32),
            np.array(masks),
            valid_ids,
        )


class PanSTARRSDataLoader(SurveyDataLoader):
    """
    Pan-STARRS1 data loader.
    
    Provides access to Pan-STARRS photometry (grizy bands)
    for optical cross-validation.
    """
    
    survey_name = "panstarrs"
    
    def __init__(
        self,
        data_path: Optional[Path] = None,
        cache_dir: Optional[Path] = None,
        dr: str = "dr2",
    ):
        """
        Initialize Pan-STARRS data loader.
        
        Args:
            data_path: Path to Pan-STARRS data
            cache_dir: Cache directory
            dr: Data release version (dr1, dr2)
        """
        super().__init__(data_path, cache_dir)
        self.dr = dr
        self.bands = ['g', 'r', 'i', 'z', 'y']
        self._data: Optional[pd.DataFrame] = None
        
    def load_from_file(self, filepath: Path) -> pd.DataFrame:
        """Load Pan-STARRS data from local file."""
        if filepath.suffix == '.parquet':
            self._data = pd.read_parquet(filepath)
        elif filepath.suffix == '.csv':
            self._data = pd.read_csv(filepath)
        else:
            raise ValueError(f"Unsupported format: {filepath.suffix}")
        return self._data
    
    def load_for_candidate(
        self,
        object_id: str,
        ra: float,
        dec: float,
        search_radius: float = 1.5,  # arcseconds
        **kwargs,
    ) -> Optional[SurveyLightCurve]:
        """Load Pan-STARRS data for a candidate."""
        if object_id in self._loaded_ids:
            return self._light_curves.get(object_id)
        
        if self._data is not None:
            mask = (
                (np.abs(self._data['ra'] - ra) < search_radius / 3600) &
                (np.abs(self._data['dec'] - dec) < search_radius / 3600)
            )
            match = self._data[mask].iloc[0] if mask.any() else None
            
            if match is not None:
                observations = []
                
                for band in self.bands:
                    mag_col = f'{band}MeanPSFMag'
                    err_col = f'{band}MeanPSFMagErr'
                    
                    if mag_col in match and not pd.isna(match[mag_col]):
                        observations.append(SurveyObservation(
                            mjd=match.get('obsTime', 0),
                            band=band,
                            magnitude=match[mag_col],
                            uncertainty=match.get(err_col, 0.01),
                        ))
                
                if observations:
                    lc = SurveyLightCurve(
                        object_id=object_id,
                        ra=ra,
                        dec=dec,
                        observations=observations,
                        survey_name=self.survey_name,
                        n_observations=len(observations),
                        bands_used=[obs.band for obs in observations],
                    )
                    self._light_curves[object_id] = lc
                    self._loaded_ids.add(object_id)
                    return lc
        
        warnings.warn(f"No Pan-STARRS data found for {object_id}")
        return None
    
    def create_sequences(
        self,
        object_ids: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Create sequences from Pan-STARRS data."""
        if object_ids is None:
            object_ids = list(self._loaded_ids)
        
        sequences = []
        masks = []
        valid_ids = []
        
        for obj_id in object_ids:
            lc = self._light_curves.get(obj_id)
            if lc is None:
                continue
            
            features = []
            for band in self.bands:
                band_obs = [obs for obs in lc.observations if obs.band == band]
                if band_obs:
                    features.append(band_obs[0].magnitude)
                else:
                    features.append(0.0)
            
            sequences.append(features)
            masks.append(np.ones(len(features), dtype=bool))
            valid_ids.append(obj_id)
        
        return (
            np.array(sequences, dtype=np.float32),
            np.array(masks),
            valid_ids,
        )


class TwoMASSDataLoader(SurveyDataLoader):
    """
    2MASS data loader.
    
    Provides access to 2MASS near-infrared photometry (J, H, Ks bands)
    for cross-validation with NEOWISE.
    """
    
    survey_name = "2mass"
    
    def __init__(
        self,
        data_path: Optional[Path] = None,
        cache_dir: Optional[Path] = None,
    ):
        """
        Initialize 2MASS data loader.
        
        Args:
            data_path: Path to 2MASS data
            cache_dir: Cache directory
        """
        super().__init__(data_path, cache_dir)
        self.bands = ['J', 'H', 'Ks']
        self._data: Optional[pd.DataFrame] = None
        
    def load_from_file(self, filepath: Path) -> pd.DataFrame:
        """Load 2MASS data from local file."""
        if filepath.suffix == '.parquet':
            self._data = pd.read_parquet(filepath)
        elif filepath.suffix == '.csv':
            self._data = pd.read_csv(filepath)
        else:
            raise ValueError(f"Unsupported format: {filepath.suffix}")
        return self._data
    
    def load_for_candidate(
        self,
        object_id: str,
        ra: float,
        dec: float,
        search_radius: float = 2.0,  # arcseconds
        **kwargs,
    ) -> Optional[SurveyLightCurve]:
        """Load 2MASS data for a candidate."""
        if object_id in self._loaded_ids:
            return self._light_curves.get(object_id)
        
        if self._data is not None:
            mask = (
                (np.abs(self._data['ra'] - ra) < search_radius / 3600) &
                (np.abs(self._data['dec'] - dec) < search_radius / 3600)
            )
            match = self._data[mask].iloc[0] if mask.any() else None
            
            if match is not None:
                observations = []
                
                band_cols = {'J': 'j_m', 'H': 'h_m', 'Ks': 'k_m'}
                band_errs = {'J': 'j_msigcom', 'H': 'h_msigcom', 'Ks': 'k_msigcom'}
                
                for band, col in band_cols.items():
                    if col in match and not pd.isna(match[col]):
                        observations.append(SurveyObservation(
                            mjd=match.get('date_obs', 0),
                            band=band,
                            magnitude=match[col],
                            uncertainty=match.get(band_errs[band], 0.01),
                        ))
                
                if observations:
                    lc = SurveyLightCurve(
                        object_id=object_id,
                        ra=ra,
                        dec=dec,
                        observations=observations,
                        survey_name=self.survey_name,
                        n_observations=len(observations),
                        bands_used=[obs.band for obs in observations],
                    )
                    self._light_curves[object_id] = lc
                    self._loaded_ids.add(object_id)
                    return lc
        
        warnings.warn(f"No 2MASS data found for {object_id}")
        return None
    
    def create_sequences(
        self,
        object_ids: Optional[List[str]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Create sequences from 2MASS data."""
        if object_ids is None:
            object_ids = list(self._loaded_ids)
        
        sequences = []
        masks = []
        valid_ids = []
        
        for obj_id in object_ids:
            lc = self._light_curves.get(obj_id)
            if lc is None:
                continue
            
            features = []
            for band in self.bands:
                band_obs = [obs for obs in lc.observations if obs.band == band]
                if band_obs:
                    features.append(band_obs[0].magnitude)
                else:
                    features.append(0.0)
            
            sequences.append(features)
            masks.append(np.ones(len(features), dtype=bool))
            valid_ids.append(obj_id)
        
        return (
            np.array(sequences, dtype=np.float32),
            np.array(masks),
            valid_ids,
        )


class MultiSurveyLoader:
    """
    Unified loader for multiple surveys.
    
    Coordinates loading across all enabled surveys
    and provides combined access to cross-validation data.
    """
    
    def __init__(
        self,
        enable_gaia: bool = False,
        enable_panstarrs: bool = False,
        enable_2mass: bool = False,
        cache_dir: Optional[Path] = None,
    ):
        """
        Initialize multi-survey loader.
        
        Args:
            enable_gaia: Enable Gaia data loading
            enable_panstarrs: Enable Pan-STARRS data loading
            enable_2mass: Enable 2MASS data loading
            cache_dir: Shared cache directory
        """
        self.surveys: Dict[str, SurveyDataLoader] = {}
        
        if enable_gaia:
            self.surveys['gaia'] = GaiaDataLoader(cache_dir=cache_dir)
        
        if enable_panstarrs:
            self.surveys['panstarrs'] = PanSTARRSDataLoader(cache_dir=cache_dir)
        
        if enable_2mass:
            self.surveys['2mass'] = TwoMASSDataLoader(cache_dir=cache_dir)
        
        self._all_light_curves: Dict[str, Dict[str, SurveyLightCurve]] = {}
        
    def load_for_candidate(
        self,
        object_id: str,
        ra: float,
        dec: float,
    ) -> Dict[str, Optional[SurveyLightCurve]]:
        """
        Load data from all enabled surveys for a candidate.
        
        Args:
            object_id: Unique object identifier
            ra: Right Ascension (degrees)
            dec: Declination (degrees)
            
        Returns:
            Dictionary mapping survey name to light curve
        """
        results = {}
        
        for name, loader in self.surveys.items():
            lc = loader.load_for_candidate(object_id, ra, dec)
            results[name] = lc
        
        self._all_light_curves[object_id] = results
        return results
    
    def get_survey_agreement(
        self,
        object_id: str,
    ) -> float:
        """
        Compute agreement score across surveys.
        
        Higher score indicates consistent detection across surveys.
        
        Args:
            object_id: Object identifier
            
        Returns:
            Agreement score (0-1)
        """
        surveys = self._all_light_curves.get(object_id, {})
        
        if not surveys:
            return 0.0
        
        # Count surveys with valid data
        n_detected = sum(1 for lc in surveys.values() if lc is not None)
        n_total = len(self.surveys)
        
        if n_total == 0:
            return 0.0
        
        return n_detected / n_total
    
    def get_combined_features(
        self,
        object_id: str,
    ) -> np.ndarray:
        """
        Get combined features from all surveys.
        
        Args:
            object_id: Object identifier
            
        Returns:
            Combined feature array
        """
        surveys = self._all_light_curves.get(object_id, {})
        features = []
        
        for name in sorted(surveys.keys()):
            lc = surveys[name]
            if lc is None:
                continue
            
            for obs in lc.observations:
                features.append(obs.magnitude)
        
        return np.array(features, dtype=np.float32) if features else np.array([], dtype=np.float32)
    
    @property
    def enabled_surveys(self) -> List[str]:
        """Get list of enabled survey names."""
        return list(self.surveys.keys())
