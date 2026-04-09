"""
Physics-Aware Feature Extraction Module
=========================================
Extracts interpretable astrophysical features from NEOWISE time-series
and positional data for probabilistic categorization.

All computations run on CPU using numpy/scipy.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import warnings

from scipy import signal
from scipy.stats import pearsonr, theilslopes


@dataclass
class PhysicsFeatures:
    """Extracted physics-aware features for a single object."""
    object_id: str

    # Variability (per band)
    w1_amplitude: float = 0.0
    w2_amplitude: float = 0.0
    w1_std: float = 0.0
    w2_std: float = 0.0
    w1_mad: float = 0.0  # Median absolute deviation
    w2_mad: float = 0.0

    # GP Regression Features
    gp_amplitude: float = 0.0
    gp_timescale: float = 0.0

    # Optical Variability (ZTF g, r, i)
    g_amplitude: float = 0.0
    r_amplitude: float = 0.0
    i_amplitude: float = 0.0
    g_std: float = 0.0
    r_std: float = 0.0
    i_std: float = 0.0

    # Periodicity
    lomb_scargle_power: float = 0.0
    lomb_scargle_period: float = 0.0
    autocorr_peak: float = 0.0

    # Irregularity / stochasticity
    stetson_j: float = 0.0
    von_neumann_eta: float = 0.0
    beyond_1sigma_frac: float = 0.0

    # Burst vs smooth behavior
    max_consecutive_rise: int = 0
    max_consecutive_fall: int = 0
    peak_to_median_ratio: float = 0.0

    # Cross-band
    cross_band_correlation: float = 0.0
    cross_band_lag: float = 0.0
    color_slope: float = 0.0  # d(W1-W2)/dt
    mean_color: float = 0.0   # mean(W1-W2)

    # Spatial context
    galactic_latitude: float = 0.0
    isolation_score: float = 0.0

    # Data quality
    n_valid: int = 0

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary (excluding object_id)."""
        d = {}
        for k, v in self.__dict__.items():
            if k == 'object_id':
                continue
            d[k] = float(v)
        return d

    def to_vector(self) -> np.ndarray:
        """Convert to feature vector for downstream models."""
        d = self.to_dict()
        return np.array(list(d.values()), dtype=np.float64)

    @staticmethod
    def feature_names() -> List[str]:
        """Return ordered feature names matching to_vector() output."""
        return [
            'w1_amplitude', 'w2_amplitude', 'w1_std', 'w2_std',
            'w1_mad', 'w2_mad',
            'lomb_scargle_power', 'lomb_scargle_period', 'autocorr_peak',
            'stetson_j', 'von_neumann_eta', 'beyond_1sigma_frac',
            'max_consecutive_rise', 'max_consecutive_fall', 'peak_to_median_ratio',
            'cross_band_correlation', 'cross_band_lag', 'color_slope', 'mean_color',
            'galactic_latitude', 'isolation_score', 'n_valid',
            'gp_amplitude', 'gp_timescale',
            'g_amplitude', 'r_amplitude', 'i_amplitude', 'g_std', 'r_std', 'i_std'
        ]


class PhysicsFeatureExtractor:
    """
    Extracts interpretable astrophysical features from NEOWISE
    time-series and spatial data.

    All computations are CPU-only (numpy/scipy).
    """

    def __init__(self, use_astropy: bool = True):
        """
        Initialize feature extractor.

        Args:
            use_astropy: Whether to use astropy for galactic coordinates.
        """
        self.use_astropy = use_astropy
        self._has_astropy = False

        if use_astropy:
            try:
                from astropy.coordinates import SkyCoord
                from astropy import units as u
                self._has_astropy = True
            except ImportError:
                warnings.warn(
                    "astropy not available, using approximate galactic "
                    "latitude formula."
                )

    def extract_all(
        self,
        sequences: np.ndarray,
        masks: np.ndarray,
        object_ids: List[str],
        coordinates: Optional[np.ndarray] = None,
        mjds: Optional[np.ndarray] = None,
        ztf_light_curves: Optional[Dict[str, Any]] = None,
    ) -> List[PhysicsFeatures]:
        """
        Extract physics features for all objects.

        Args:
            sequences: NEOWISE data (N, T, 2) — W1, W2 magnitudes
            masks: Valid epoch masks (N, T)
            object_ids: Object identifiers
            coordinates: RA/Dec in degrees (N, 2), optional
            mjds: MJD timestamps (T,) or (N, T), optional

        Returns:
            List of PhysicsFeatures, one per object
        """
        n_objects = len(sequences)
        results = []

        try:
            from sklearn.gaussian_process import GaussianProcessRegressor
            from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel
            self._has_gp = True
        except ImportError:
            self._has_gp = False

        # Precompute galactic latitudes if coordinates available
        gal_lats = None
        if coordinates is not None:
            gal_lats = self._compute_galactic_latitudes(
                coordinates[:, 0], coordinates[:, 1]
            )

        # Precompute isolation scores
        isolation_scores = None
        if coordinates is not None:
            isolation_scores = self._compute_isolation_scores(coordinates)

        for i in range(n_objects):
            seq = sequences[i]   # (T, 2)
            mask = masks[i]      # (T,)

            # Get valid data
            valid_mask = mask.astype(bool)
            if not valid_mask.any():
                results.append(PhysicsFeatures(object_id=object_ids[i]))
                continue

            # Explicitly cast to float64 and filter for finite values
            try:
                w1 = np.ascontiguousarray(seq[valid_mask, 0], dtype=np.float64)
                w2 = np.ascontiguousarray(seq[valid_mask, 1], dtype=np.float64)
                
                if mjds is not None:
                    if mjds.ndim == 1:
                        t = np.ascontiguousarray(mjds[valid_mask], dtype=np.float64)
                    else:
                        t = np.ascontiguousarray(mjds[i][valid_mask], dtype=np.float64)
                else:
                    t = np.arange(len(w1), dtype=np.float64)
                
                # Filter for finite values
                finite_mask = np.isfinite(w1) & np.isfinite(w2) & np.isfinite(t)
                w1, w2, t = w1[finite_mask], w2[finite_mask], t[finite_mask]
            except (ValueError, TypeError, IndexError):
                results.append(PhysicsFeatures(object_id=object_ids[i]))
                continue

            n_valid = len(w1)
            if n_valid == 0:
                results.append(PhysicsFeatures(object_id=object_ids[i]))
                continue

            feat = PhysicsFeatures(object_id=object_ids[i], n_valid=n_valid)

            # --- Variability ---
            feat.w1_amplitude = float(np.ptp(w1)) if n_valid > 0 else 0.0
            feat.w2_amplitude = float(np.ptp(w2)) if n_valid > 0 else 0.0
            feat.w1_std = float(np.std(w1)) if n_valid > 1 else 0.0
            feat.w2_std = float(np.std(w2)) if n_valid > 1 else 0.0
            feat.w1_mad = float(np.median(np.abs(w1 - np.median(w1)))) if n_valid > 0 else 0.0
            feat.w2_mad = float(np.median(np.abs(w2 - np.median(w2)))) if n_valid > 0 else 0.0

            # --- Periodicity ---
            if n_valid >= 4:
                try:
                    feat.lomb_scargle_power, feat.lomb_scargle_period = \
                        self._lomb_scargle(t, w1)
                    feat.autocorr_peak = self._autocorrelation_peak(w1)
                except Exception:
                    pass

            # --- Irregularity ---
            if n_valid >= 2:
                try:
                    feat.stetson_j = self._stetson_j(w1, w2)
                    feat.von_neumann_eta = self._von_neumann_eta(w1)
                    feat.beyond_1sigma_frac = self._beyond_nsigma(w1, n=1.0)
                except Exception:
                    pass

            # --- Burst behavior ---
            if n_valid >= 2:
                try:
                    feat.max_consecutive_rise = self._max_consecutive_direction(w1, rising=True)
                    feat.max_consecutive_fall = self._max_consecutive_direction(w1, rising=False)
                    median_val = np.median(np.abs(w1))
                    if median_val > 1e-10:
                        feat.peak_to_median_ratio = float(np.max(np.abs(w1)) / median_val)
                except Exception:
                    pass

            # --- Mean color (always computable) ---
            try:
                color = w1 - w2
                color_finite = color[np.isfinite(color)]
                if len(color_finite) > 0:
                    feat.mean_color = float(np.mean(color_finite))
            except Exception:
                pass

            # --- Cross-band ---
            if n_valid >= 2:
                try:
                    feat.cross_band_correlation = self._cross_band_corr(w1, w2)
                    feat.cross_band_lag = self._cross_band_lag(w1, w2)
                    
                    if n_valid >= 5 and np.std(t) > 1e-8:
                        # Robust color evolution using Theil-Sen estimator
                        try:
                            slope, _, _, _ = theilslopes(color, t - t[0])
                            feat.color_slope = float(slope)
                        except Exception:
                            # Fallback to linear fit
                            try:
                                coeffs = np.polyfit(t - t[0], color, 1)
                                feat.color_slope = float(coeffs[0])
                            except Exception:
                                pass
                except Exception:
                    pass

            # --- GP Regression ---
            if self._has_gp and n_valid >= 3:
                # We fit the GP on the combination of W1 and W2 if they are highly correlated,
                # or just W1 (the more sensitive band) to estimate timescale.
                try:
                    from sklearn.gaussian_process import GaussianProcessRegressor
                    from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel
                    
                    # Target W1 for GP fitting
                    y_gp = w1
                    # Normalize y for stable GP fit
                    y_mean = np.mean(y_gp)
                    y_std = np.std(y_gp)
                    if y_std > 1e-4:
                        y_gp_norm = (y_gp - y_mean) / y_std
                        
                        # Time array (normalized to start at 0)
                        t_gp = (t - t[0]).reshape(-1, 1)
                        # We use t_std for length scale bound guessing
                        t_scale = np.max(t_gp) if np.max(t_gp) > 0 else 1.0
                        t_gp_norm = t_gp / t_scale
                        
                        # Kernel: Amplitude * RBF(length_scale) + Noise
                        kernel = C(1.0, (1e-3, 1e3)) * RBF(0.5, (1e-2, 1e2)) + WhiteKernel(0.1, (1e-4, 1e1))
                        gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=2, normalize_y=False)
                        
                        gp.fit(t_gp_norm, y_gp_norm)
                        
                        # Extract learned parameters
                        learned_params = gp.kernel_.get_params()
                        
                        # Re-scale back to physical units
                        # Amplitude = C.k1.constant_value * (y_std^2)
                        k1_const = learned_params.get('k1__k1__constant_value', 0.0)
                        feat.gp_amplitude = float(np.sqrt(k1_const) * y_std)
                        
                        # Timescale = RBF.length_scale * t_scale
                        l_scale = learned_params.get('k1__k2__length_scale', 0.0)
                        feat.gp_timescale = float(l_scale * t_scale)
                        
                except Exception:
                    pass

            # --- Spatial context ---
            if gal_lats is not None:
                feat.galactic_latitude = float(gal_lats[i])
            if isolation_scores is not None:
                feat.isolation_score = float(isolation_scores[i])

            # --- ZTF Optical Features ---
            if ztf_light_curves is not None and object_ids[i] in ztf_light_curves:
                ztf_lc = ztf_light_curves[object_ids[i]]
                g_mags = [e.mag for e in ztf_lc.epochs if e.band == 'zg' and np.isfinite(e.mag)]
                r_mags = [e.mag for e in ztf_lc.epochs if e.band == 'zr' and np.isfinite(e.mag)]
                i_mags = [e.mag for e in ztf_lc.epochs if e.band == 'zi' and np.isfinite(e.mag)]

                if len(g_mags) > 0:
                    feat.g_amplitude = float(np.ptp(g_mags))
                    if len(g_mags) > 1: feat.g_std = float(np.std(g_mags))
                if len(r_mags) > 0:
                    feat.r_amplitude = float(np.ptp(r_mags))
                    if len(r_mags) > 1: feat.r_std = float(np.std(r_mags))
                if len(i_mags) > 0:
                    feat.i_amplitude = float(np.ptp(i_mags))
                    if len(i_mags) > 1: feat.i_std = float(np.std(i_mags))

            results.append(feat)

        return results

    # ----------------------------------------------------------------
    # Periodicity helpers
    # ----------------------------------------------------------------

    def _lomb_scargle(
        self,
        times: np.ndarray,
        values: np.ndarray,
    ) -> Tuple[float, float]:
        """Compute Lomb-Scargle periodogram peak power and period."""
        if len(times) < 6 or np.std(values) < 1e-10:
            return 0.0, 0.0

        # Try Astropy first for high precision
        if self._has_astropy:
            try:
                from astropy.timeseries import LombScargle
                ls = LombScargle(times, values)
                # Automatically determine best frequency range
                frequency, power = ls.autopower(
                    minimum_frequency=1.0 / (times[-1] - times[0] + 1e-5),
                    maximum_frequency=2.0,  # Cap at 0.5 day periods for NEOWISE cadences
                    samples_per_peak=5
                )
                peak_idx = np.argmax(power)
                peak_power = float(power[peak_idx])
                peak_period = float(1.0 / frequency[peak_idx])
                return peak_power, peak_period
            except Exception:
                pass

        # Fallback to Scipy
        vals = values - np.mean(values)
        time_range = times[-1] - times[0]
        if time_range <= 0:
            return 0.0, 0.0

        min_freq = 1.0 / time_range
        max_freq = 1.0  # Limit to 1 day for fallback
        freqs = np.linspace(min_freq, max_freq, 200)
        angular_freqs = 2.0 * np.pi * freqs

        try:
            power = signal.lombscargle(times, vals, angular_freqs, normalize=True)
            peak_idx = np.argmax(power)
            return float(power[peak_idx]), float(1.0 / freqs[peak_idx])
        except Exception:
            return 0.0, 0.0

    @staticmethod
    def _autocorrelation_peak(values: np.ndarray) -> float:
        """Compute peak autocorrelation (excluding lag 0)."""
        if len(values) < 4:
            return 0.0

        vals = values - np.mean(values)
        variance = np.var(vals)
        if variance < 1e-10:
            return 0.0

        n = len(vals)
        max_lag = min(n // 2, 30)
        acf = np.correlate(vals, vals, mode='full')
        acf = acf[n - 1:]  # positive lags only
        acf = acf / (variance * n)

        if len(acf) > 1:
            return float(np.max(acf[1:max_lag + 1]))
        return 0.0

    # ----------------------------------------------------------------
    # Irregularity helpers
    # ----------------------------------------------------------------

    @staticmethod
    def _stetson_j(w1: np.ndarray, w2: np.ndarray) -> float:
        """
        Compute Stetson J variability index.
        Measures correlated variability between two bands.
        """
        n = len(w1)
        if n < 3:
            return 0.0

        w1_resid = (w1 - np.mean(w1)) / (np.std(w1) + 1e-10)
        w2_resid = (w2 - np.mean(w2)) / (np.std(w2) + 1e-10)

        products = w1_resid * w2_resid
        signs = np.sign(products)

        j = np.sum(signs * np.sqrt(np.abs(products))) * np.sqrt(n / (n - 1))
        return float(j / n)

    @staticmethod
    def _von_neumann_eta(values: np.ndarray) -> float:
        """
        Compute von Neumann eta (ratio of mean-square successive
        difference to variance). Low values -> smooth; high -> erratic.
        """
        n = len(values)
        if n < 3:
            return 0.0

        variance = np.var(values, ddof=1)
        if variance < 1e-10:
            return 0.0

        delta_sq = np.sum(np.diff(values) ** 2) / (n - 1)
        eta = delta_sq / variance
        return float(eta)

    @staticmethod
    def _beyond_nsigma(values: np.ndarray, n: float = 1.0) -> float:
        """Fraction of points beyond n-sigma from mean."""
        if len(values) < 2:
            return 0.0
        mean = np.mean(values)
        std = np.std(values)
        if std < 1e-10:
            return 0.0
        beyond = np.sum(np.abs(values - mean) > n * std)
        return float(beyond / len(values))

    # ----------------------------------------------------------------
    # Burst behavior helpers
    # ----------------------------------------------------------------

    @staticmethod
    def _max_consecutive_direction(values: np.ndarray, rising: bool = True) -> int:
        """Max consecutive rising (magnitude decrease) or falling epochs."""
        if len(values) < 2:
            return 0

        diffs = np.diff(values)
        if rising:
            # In magnitudes, "brightening" = decreasing magnitude
            flags = diffs < 0
        else:
            flags = diffs > 0

        max_run = 0
        current = 0
        for f in flags:
            if f:
                current += 1
                max_run = max(max_run, current)
            else:
                current = 0

        return max_run

    # ----------------------------------------------------------------
    # Cross-band helpers
    # ----------------------------------------------------------------

    @staticmethod
    def _cross_band_corr(w1: np.ndarray, w2: np.ndarray) -> float:
        """Pearson correlation between W1 and W2."""
        if len(w1) < 3:
            return 0.0
        try:
            r, _ = pearsonr(w1, w2)
            return float(r) if np.isfinite(r) else 0.0
        except Exception:
            return 0.0

    @staticmethod
    def _cross_band_lag(w1: np.ndarray, w2: np.ndarray) -> float:
        """
        Cross-correlation lag between W1 and W2.
        Returns lag in epoch units (positive = W2 leads).
        """
        if len(w1) < 4:
            return 0.0

        w1n = (w1 - np.mean(w1)) / (np.std(w1) + 1e-10)
        w2n = (w2 - np.mean(w2)) / (np.std(w2) + 1e-10)

        xcorr = np.correlate(w1n, w2n, mode='full')
        n = len(w1)
        lags = np.arange(-(n - 1), n)
        peak_idx = np.argmax(xcorr)

        return float(lags[peak_idx])

    # ----------------------------------------------------------------
    # Spatial context helpers
    # ----------------------------------------------------------------

    def _compute_galactic_latitudes(
        self,
        ras: np.ndarray,
        decs: np.ndarray,
    ) -> np.ndarray:
        """Compute galactic latitudes for all objects."""
        if self._has_astropy:
            try:
                from astropy.coordinates import SkyCoord
                from astropy import units as u
                coords = SkyCoord(ras * u.deg, decs * u.deg, frame='icrs')
                return coords.galactic.b.deg
            except Exception:
                pass

        # Approximate formula (sufficient for feature extraction)
        ra_rad = np.deg2rad(ras)
        dec_rad = np.deg2rad(decs)

        # NGP coordinates (J2000)
        ra_ngp = np.deg2rad(192.85948)
        dec_ngp = np.deg2rad(27.12825)
        l_ncp = np.deg2rad(122.93192)

        sin_b = (
            np.sin(dec_ngp) * np.sin(dec_rad)
            + np.cos(dec_ngp) * np.cos(dec_rad) * np.cos(ra_rad - ra_ngp)
        )

        return np.rad2deg(np.arcsin(np.clip(sin_b, -1, 1)))

    @staticmethod
    def _compute_isolation_scores(
        coordinates: np.ndarray,
        k: int = 5,
    ) -> np.ndarray:
        """
        Compute isolation score: mean angular distance to k nearest neighbors.
        Higher = more isolated.
        """
        n = len(coordinates)
        if n <= 1:
            return np.ones(n)

        # Ensure float type for trig functions
        coords = np.asarray(coordinates, dtype=np.float64)
        k = min(k, n - 1)

        # Convert to radians for angular distance
        ra_rad = np.deg2rad(coords[:, 0])
        dec_rad = np.deg2rad(coords[:, 1])

        # Compute pairwise angular separation using Vincenty formula
        # For efficiency, use a simple Euclidean approximation scaled by cos(dec)
        cos_dec = np.cos(dec_rad)

        isolation = np.zeros(n)
        for i in range(n):
            d_ra = (ra_rad - ra_rad[i]) * cos_dec[i]
            d_dec = dec_rad - dec_rad[i]
            dists = np.sqrt(d_ra ** 2 + d_dec ** 2)
            dists[i] = np.inf  # exclude self
            nearest_k = np.partition(dists, k)[:k]
            isolation[i] = np.mean(nearest_k)

        # Normalize to 0-1
        if isolation.max() > isolation.min():
            isolation = (isolation - isolation.min()) / (isolation.max() - isolation.min())

        return isolation
