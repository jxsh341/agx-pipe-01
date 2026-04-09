"""
Online ZTF fetcher via IRSA Light Curve API.

Provides a lightweight, per-object API that returns a
DataFrame compatible with the AGX-PIPE-01 architecture.
"""

from __future__ import annotations

import time as _time
import random as _random
from io import StringIO
from typing import Optional, List, Tuple

import numpy as np
import pandas as pd
import requests

def fetch_ztf_lightcurve_irsa(
    ra_deg: float,
    dec_deg: float,
    radius_arcsec: float = 3.0,
    object_id: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetch a ZTF light curve (g, r, i bands) for a single target from IRSA.

    Uses the IRSA ZTF Light Curve API natively. Returns a DataFrame with
    standardized columns for the pipeline:
      object_id, mjd, mag, magerr, band, limit, catflags

    Args:
        ra_deg: Right Ascension in degrees (ICRS/J2000).
        dec_deg: Declination in degrees (ICRS/J2000).
        radius_arcsec: Search radius in arcseconds.
        object_id: Optional string identifier.

    Returns:
        pandas.DataFrame with the optical light curve. Empty if none found.
    """
    max_retries = 7
    url = "https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves"
    params = {
        "POS": f"CIRCLE {ra_deg} {dec_deg} {radius_arcsec/3600.0}",
        "BANDNAME": "g,r,i",
        "FORMAT": "csv"
    }

    if object_id is None:
        object_id = f"ZTF_RA{ra_deg:.5f}_DEC{dec_deg:.5f}"

    empty_df = pd.DataFrame(
        columns=["object_id", "mjd", "mag", "magerr", "band", "limit", "catflags"]
    )

    for attempt in range(max_retries + 1):
        try:
            response = requests.get(url, params=params, timeout=30.0)
            
            if response.status_code == 200:
                if response.text.startswith("<?xml") or response.text.startswith("<"):
                    # IPAC returns XML on error/no-match sometimes
                    return empty_df
                
                df_raw = pd.read_csv(StringIO(response.text))
                if len(df_raw) == 0:
                    return empty_df
                
                # ZTF columns returned by the API include:
                # mjd, mag, magerr, clrcoeff, filtercode, catflags, limit
                required = ["mjd", "mag", "magerr", "filtercode"]
                if not all(c in df_raw.columns for c in required):
                    return empty_df

                # Standardize columns
                out = pd.DataFrame({
                    "object_id": object_id,
                    "mjd": df_raw["mjd"].astype(float),
                    "mag": df_raw["mag"].astype(float),
                    "magerr": df_raw["magerr"].astype(float),
                    "band": df_raw["filtercode"].astype(str),  # 'zg', 'zr', 'zi'
                    "limit": df_raw.get("limit", pd.Series(0, index=df_raw.index)).astype(float),
                    "catflags": df_raw.get("catflags", pd.Series(0, index=df_raw.index)).astype(int),
                })
                
                # Remove rows where limit magnitude is set but actual mag is missing/NaN
                mask_valid = out["mag"].notna()
                out = out[mask_valid].reset_index(drop=True)
                return out

            else:
                raise requests.RequestException(f"HTTP {response.status_code}")
                
        except Exception as e:
            if attempt < max_retries:
                wait = (2 ** (attempt + 1)) + _random.uniform(0, 2)
                print(f"    [Retry {attempt+1}/{max_retries}] "
                      f"ZTF IRSA request failed: {type(e).__name__}. "
                      f"Retrying in {wait:.1f}s...")
                _time.sleep(wait)
            else:
                print(f"    [Error] ZTF IRSA request failed after retries. Skipping {object_id}.")
                return empty_df

    return empty_df

def fetch_batch_ztf_irsa(
    targets: List[Tuple[float, float, str]],  # (ra, dec, object_id)
    radius_arcsec: float = 3.0,
    n_jobs: int = 10,
) -> pd.DataFrame:
    """
    Fetch ZTF light curves for multiple targets in parallel.
    """
    from joblib import Parallel, delayed
    import threading
    
    total = len(targets)
    count_lock = threading.Lock()
    completed = [0]
    
    def _fetch_single(t):
        ra, dec, oid = t
        try:
            df = fetch_ztf_lightcurve_irsa(
                ra_deg=ra,
                dec_deg=dec,
                radius_arcsec=radius_arcsec,
                object_id=oid
            )
            
            with count_lock:
                completed[0] += 1
                if completed[0] % 10 == 0 or completed[0] == total:
                    print(f"    Progress (ZTF): {completed[0]}/{total} targets processed...")
            
            return df
        except Exception:
            with count_lock:
                completed[0] += 1
            return pd.DataFrame()

    results = Parallel(n_jobs=n_jobs, backend="threading")(
        delayed(_fetch_single)(t) for t in targets
    )

    if not results:
        return pd.DataFrame()

    df_concat = pd.concat(results, ignore_index=True)
    return df_concat
