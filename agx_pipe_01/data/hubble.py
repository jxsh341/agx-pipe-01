"""
Hubble Data Loader Module with MAST API Integration
====================================================
Handles lazy-loading of Hubble photometry via the MAST API.
Only fetches data for top-ranked candidates to minimize API usage.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Union, Any
from dataclasses import dataclass, field
import requests
import time
import json
from functools import lru_cache
import warnings


@dataclass
class HubbleObservation:
    """Represents a single Hubble observation."""
    mjd: float
    filter_name: str
    flux: float
    flux_err: float
    magnitude: Optional[float] = None
    instrument: str = ""
    proposal_id: int = 0


@dataclass
class HubbleLightCurve:
    """Complete Hubble light curve for a single object."""
    object_id: str
    ra: float
    dec: float
    observations: List[HubbleObservation]
    n_observations: int
    filters_used: List[str]
    is_lazy_loaded: bool = False


class MASTClient:
    """
    Client for MAST (Mikulski Archive for Space Telescopes) API.
    
    Provides methods to query and retrieve Hubble photometry data.
    Supports lazy loading and caching to minimize API calls.
    """
    
    # MAST API endpoints
    BASE_URL = "https://mast.stsci.edu/api/v0.1"
    SEARCH_URL = f"{BASE_URL}/Search.php"
    CATALOG_URL = f"{BASE_URL}/Catalogs.php"
    
    def __init__(
        self,
        token: Optional[str] = None,
        cache_dir: Optional[Union[str, Path]] = None,
        rate_limit_delay: float = 0.1,
        timeout: int = 30,
    ):
        """
        Initialize MAST API client.
        
        Args:
            token: MAST API token (optional, increases rate limits)
            cache_dir: Directory to cache API responses
            rate_limit_delay: Delay between API calls (seconds)
            timeout: Request timeout (seconds)
        """
        self.token = token
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.rate_limit_delay = rate_limit_delay
        self.timeout = timeout
        
        self._session = requests.Session()
        self._session.headers.update({
            'User-Agent': 'AGX-PIPE-01/1.1.0',
            'Content-Type': 'application/json',
        })
        
        if token:
            self._session.headers.update({'Authorization': f'token {token}'})
        
        # Create cache directory
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self._last_request_time = 0
        self._request_count = 0
        
    def _rate_limit(self):
        """Apply rate limiting between requests."""
        elapsed = time.time() - self._last_request_time
        if elapsed < self.rate_limit_delay:
            time.sleep(self.rate_limit_delay - elapsed)
        self._last_request_time = time.time()
        self._request_count += 1
    
    def _get_cache_path(self, key: str) -> Path:
        """Get cache file path for a given key."""
        if not self.cache_dir:
            return None
        # Create safe filename from key
        safe_key = key.replace('/', '_').replace('?', '_').replace('=', '_')
        return self.cache_dir / f"{safe_key}.json"
    
    def _load_cache(self, key: str) -> Optional[Any]:
        """Load cached response if available."""
        cache_path = self._get_cache_path(key)
        if cache_path and cache_path.exists():
            try:
                with open(cache_path, 'r') as f:
                    data = json.load(f)
                return data
            except (json.JSONDecodeError, IOError):
                pass
        return None
    
    def _save_cache(self, key: str, data: Any):
        """Save response to cache."""
        cache_path = self._get_cache_path(key)
        if cache_path:
            try:
                with open(cache_path, 'w') as f:
                    json.dump(data, f)
            except IOError as e:
                warnings.warn(f"Failed to cache response: {e}")
    
    def query_hst_photometry(
        self,
        ra: float,
        dec: float,
        radius: float = 0.5,  # arcseconds
        max_records: int = 100,
    ) -> pd.DataFrame:
        """
        Query HST photometry from MAST for a given position.
        
        Args:
            ra: Right Ascension (degrees)
            dec: Declination (degrees)
            radius: Search radius (arcseconds)
            max_records: Maximum number of records to return
            
        Returns:
            DataFrame with photometry measurements
        """
        cache_key = f"hst_{ra}_{dec}_{radius}"
        cached = self._load_cache(cache_key)
        if cached is not None:
            return pd.DataFrame(cached)
        
        self._rate_limit()
        
        # MAST HSC (Hubble Source Catalog) query
        params = {
            'format': 'json',
            'ra': ra,
            'dec': dec,
            'radius': radius,
            'maxrecords': max_records,
            'columns': 'objID,ra,dec,Mean_Mag_F435W,Mean_Mag_F555W,Mean_Mag_F606W,'
                       'Mean_Mag_F814W,Mean_Mag_F105W,Mean_Mag_F125W,Mean_Mag_F160W,'
                       'NumImages,ObjType',
        }
        
        try:
            response = self._session.get(
                f"{self.CATALOG_URL}/HSC",
                params=params,
                timeout=self.timeout,
            )
            
            # Handle rate limiting
            if response.status_code == 429:
                retry_after = int(response.headers.get('Retry-After', 5))
                warnings.warn(f"MAST API rate limited. Waiting {retry_after}s...")
                time.sleep(retry_after)
                response = self._session.get(
                    f"{self.CATALOG_URL}/HSC",
                    params=params,
                    timeout=self.timeout,
                )
            
            response.raise_for_status()
            data = response.json()

            if isinstance(data, dict) and 'data' in data:
                df = pd.DataFrame(data['data'])
            else:
                df = pd.DataFrame(data)

            self._save_cache(cache_key, df.to_dict('records'))
            return df
            
        except requests.RequestException as e:
            warnings.warn(f"MAST API query failed: {e}")
            return pd.DataFrame()
    
    def query_hst_spectra(
        self,
        ra: float,
        dec: float,
        radius: float = 1.0,
    ) -> pd.DataFrame:
        """
        Query HST spectral observations from MAST.
        
        Args:
            ra: Right Ascension (degrees)
            dec: Declination (degrees)
            radius: Search radius (arcseconds)
            
        Returns:
            DataFrame with spectral observation metadata
        """
        cache_key = f"hst_spec_{ra}_{dec}_{radius}"
        cached = self._load_cache(cache_key)
        if cached is not None:
            return pd.DataFrame(cached)
        
        self._rate_limit()
        
        params = {
            'format': 'json',
            'ra': ra,
            'dec': dec,
            'radius': radius,
            'dataproduct_type': 'spectrum',
        }
        
        try:
            response = self._session.get(
                self.SEARCH_URL,
                params=params,
                timeout=self.timeout,
            )
            response.raise_for_status()
            data = response.json()
            
            if isinstance(data, dict) and 'data' in data:
                df = pd.DataFrame(data['data'])
            else:
                df = pd.DataFrame(data)
            
            self._save_cache(cache_key, df.to_dict('records'))
            return df
            
        except requests.RequestException as e:
            warnings.warn(f"MAST API spectra query failed: {e}")
            return pd.DataFrame()
    
    def get_observation_count(self) -> int:
        """Get total number of API requests made."""
        return self._request_count


class HubbleDataLoader:
    """
    Loader for Hubble photometry data.
    
    Features:
    - Lazy loading via MAST API
    - Batch processing for efficiency
    - Caching to minimize API calls
    - Fixed-length sequence creation
    """
    
    def __init__(
        self,
        mast_token: Optional[str] = None,
        cache_dir: Optional[Union[str, Path]] = None,
        max_epochs: int = 8,
        log_scale_flux: bool = True,
        search_radius: float = 0.5,  # arcseconds
    ):
        """
        Initialize Hubble data loader.
        
        Args:
            mast_token: MAST API token
            cache_dir: Directory to cache API responses
            max_epochs: Maximum epochs per light curve
            log_scale_flux: Whether to log-scale flux values
            search_radius: MAST search radius (arcseconds)
        """
        self.client = MASTClient(
            token=mast_token,
            cache_dir=cache_dir,
        )
        self.max_epochs = max_epochs
        self.log_scale_flux = log_scale_flux
        self.search_radius = search_radius
        
        self._light_curves: Dict[str, HubbleLightCurve] = {}
        self._loaded_ids: set = set()
        
    def load_for_candidate(
        self,
        object_id: str,
        ra: float,
        dec: float,
        force_reload: bool = False,
    ) -> Optional[HubbleLightCurve]:
        """
        Lazy-load Hubble data for a single candidate.
        
        Args:
            object_id: Unique object identifier
            ra: Right Ascension (degrees)
            dec: Declination (degrees)
            force_reload: Force reload even if cached
            
        Returns:
            HubbleLightCurve or None if no data found
        """
        if not force_reload and object_id in self._loaded_ids:
            return self._light_curves.get(object_id)
        
        # Query MAST
        phot_df = self.client.query_hst_photometry(
            ra=ra,
            dec=dec,
            radius=self.search_radius,
        )
        
        if phot_df.empty:
            return None
        
        # Parse into observations
        observations = self._parse_photometry(phot_df)
        
        if not observations:
            return None
        
        filters_used = list(set(obs.filter_name for obs in observations))
        
        light_curve = HubbleLightCurve(
            object_id=object_id,
            ra=ra,
            dec=dec,
            observations=observations,
            n_observations=len(observations),
            filters_used=filters_used,
            is_lazy_loaded=True,
        )
        
        self._light_curves[object_id] = light_curve
        self._loaded_ids.add(object_id)
        
        return light_curve
    
    def load_batch(
        self,
        candidates: List[Dict[str, Any]],
        progress_callback: Optional[callable] = None,
    ) -> Dict[str, HubbleLightCurve]:
        """
        Load Hubble data for multiple candidates.
        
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
    
    def _parse_photometry(self, df: pd.DataFrame) -> List[HubbleObservation]:
        """
        Parse MAST photometry DataFrame into observations.
        
        Args:
            df: MAST photometry DataFrame
            
        Returns:
            List of HubbleObservation objects
        """
        observations = []
        
        # Common HST filters and their approximate wavelengths
        filter_mapping = {
            'F435W': 435, 'F555W': 555, 'F606W': 606,
            'F814W': 814, 'F105W': 1050, 'F125W': 1250,
            'F160W': 1600, 'F275W': 275, 'F336W': 336,
        }
        
        # Try to extract magnitude columns
        mag_columns = [c for c in df.columns if 'Mag' in c or 'mag' in c]
        
        for _, row in df.iterrows():
            for col in mag_columns:
                mag_value = row.get(col)
                if pd.isna(mag_value):
                    continue
                
                # Extract filter name from column
                filter_name = col.replace('Mean_Mag_', '').replace('Mag_', '')
                
                # Convert magnitude to flux (approximate)
                # Using AB magnitude system: flux = 10^(-0.4 * (mag + 48.6)) Jy
                flux = 10 ** (-0.4 * (mag_value + 48.6)) * 1e23  # erg/s/cm^2/Hz
                flux_err = flux * 0.1  # Assume 10% uncertainty
                
                obs = HubbleObservation(
                    mjd=row.get('observation_date', 0),
                    filter_name=filter_name,
                    flux=flux,
                    flux_err=flux_err,
                    magnitude=mag_value,
                    instrument=row.get('instrument', ''),
                    proposal_id=row.get('proposal_id', 0),
                )
                observations.append(obs)
        
        return observations
    
    def create_sequences(
        self,
        object_ids: Optional[List[str]] = None,
        return_masks: bool = True,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], List[str]]:
        """
        Create fixed-length sequences for loaded light curves.
        
        Args:
            object_ids: List of object IDs to include (None = all loaded)
            return_masks: Whether to return validity masks
            
        Returns:
            Tuple of (sequences, masks, object_ids)
            - sequences: (N_objects, N_epochs, N_features)
            - masks: (N_objects, N_epochs) boolean mask
            - object_ids: list of object identifiers
        """
        if object_ids is None:
            object_ids = list(self._loaded_ids)
        
        sequences = []
        masks = []
        valid_ids = []
        
        for obj_id in object_ids:
            lc = self._light_curves.get(obj_id)
            if lc is None or not lc.observations:
                continue
            
            # Sort observations by time
            obs_sorted = sorted(lc.observations, key=lambda x: x.mjd)
            
            # Extract flux values (log-scaled if configured)
            fluxes = [o.flux for o in obs_sorted]
            if self.log_scale_flux:
                fluxes = [np.log10(max(f, 1e-10)) for f in fluxes]
            
            # Pad or truncate
            n_obs = len(fluxes)
            if n_obs < self.max_epochs:
                pad_width = self.max_epochs - n_obs
                fluxes = fluxes + [0.0] * pad_width
                mask = np.concatenate([
                    np.ones(n_obs, dtype=bool),
                    np.zeros(pad_width, dtype=bool)
                ])
            else:
                fluxes = fluxes[:self.max_epochs]
                mask = np.ones(self.max_epochs, dtype=bool)
            
            sequences.append(fluxes)
            masks.append(mask)
            valid_ids.append(obj_id)
        
        sequences = np.array(sequences, dtype=np.float32)
        masks = np.array(masks) if return_masks else None
        
        return sequences, masks, valid_ids
    
    def get_flux_statistics(self) -> Dict[str, float]:
        """
        Compute flux statistics across all loaded light curves.
        
        Returns:
            Dictionary with mean, std, min, max flux values
        """
        all_fluxes = []
        
        for lc in self._light_curves.values():
            for obs in lc.observations:
                all_fluxes.append(obs.flux)
        
        if not all_fluxes:
            return {}
        
        fluxes = np.array(all_fluxes)
        return {
            'mean': float(np.mean(fluxes)),
            'std': float(np.std(fluxes)),
            'min': float(np.min(fluxes)),
            'max': float(np.max(fluxes)),
            'median': float(np.median(fluxes)),
        }
    
    @property
    def light_curves(self) -> Dict[str, HubbleLightCurve]:
        """Get loaded light curves."""
        return self._light_curves
    
    @property
    def n_loaded(self) -> int:
        """Get number of loaded light curves."""
        return len(self._loaded_ids)
    
    def clear_cache(self):
        """Clear loaded light curves (not MAST API cache)."""
        self._light_curves.clear()
        self._loaded_ids.clear()
