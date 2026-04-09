"""
Online NEOWISE fetcher via IRSA SCS.

Provides a lightweight, per-object cone-search API that returns a
DataFrame compatible with the AGX-PIPE-01 NEOWISE pipeline.
"""

from __future__ import annotations

from typing import Optional, List, Tuple

import numpy as np
import pandas as pd

import pyvo


SCS_URL = "https://irsa.ipac.caltech.edu/SCS?table=neowiser_p1bs_psd"

def _get_service_with_timeout(url: str, timeout: float = 30.0) -> pyvo.dal.SCSService:
    """Create a new SCS service instance with a specific timeout."""
    from pyvo.dal import SessionWithTimeout
    session = SessionWithTimeout(timeout=timeout)
    return pyvo.dal.SCSService(url, session=session)


def fetch_neowise_lightcurve_irsa(
    ra_deg: float,
    dec_deg: float,
    radius_arcsec: float = 3.0,
    object_id: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetch a NEOWISE single-exposure light curve for a single target from IRSA.

    This uses the IRSA Simple Cone Search (SCS) interface to the
    NEOWISE-R single-exposure source table (neowiser_p1bs_psd).

    The returned DataFrame has the columns expected by the existing
    NEOWISE pipeline:

        object_id, mjd, w1_mag, w1_unc, w2_mag, w2_unc,
        quality_flag, frame_id, ra, dec

    Args:
        ra_deg: Right Ascension in degrees (ICRS/J2000).
        dec_deg: Declination in degrees (ICRS/J2000).
        radius_arcsec: Cone-search radius in arcseconds.
        object_id: Optional object identifier to assign to all detections.
            If not provided, a deterministic ID based on (ra, dec) is used.

    Returns:
        pandas.DataFrame with the columns listed above. May be empty if
        no NEOWISE detections are found.
    """
    import time as _time
    import random as _random
    max_retries = 3
    table = None
    
    # Use a per-call service to avoid thread-safety issues with sessions
    try:
        service = _get_service_with_timeout(SCS_URL, timeout=30.0)
    except Exception:
        # Fallback to standard pyvo if custom session fails
        service = pyvo.dal.SCSService(SCS_URL)

    radius_deg = radius_arcsec / 3600.0

    for attempt in range(max_retries + 1):
        try:
            result = service.search((ra_deg, dec_deg), radius_deg)
            table = result.to_table()
            break
        except Exception as e:
            if attempt < max_retries:
                # Exponential backoff with jitter
                wait = (2 ** (attempt + 1)) + _random.uniform(0, 2)
                print(f"    [Retry {attempt+1}/{max_retries}] "
                      f"IRSA request failed: {type(e).__name__} ({str(e)[:50]}...). "
                      f"Retrying in {wait:.1f}s...")
                _time.sleep(wait)
            else:
                print(f"    [Error] IRSA request failed after {max_retries} retries. Skipping {object_id}.")
                return pd.DataFrame(
                    columns=[
                        "object_id", "mjd", "w1_mag", "w1_unc",
                        "w2_mag", "w2_unc", "quality_flag",
                        "frame_id", "ra", "dec",
                    ]
                )

    if len(table) == 0:
        # Return an empty DataFrame with the expected columns
        return pd.DataFrame(
            columns=[
                "object_id",
                "mjd",
                "w1_mag",
                "w1_unc",
                "w2_mag",
                "w2_unc",
                "quality_flag",
                "frame_id",
                "ra",
                "dec",
            ]
        )

    df = table.to_pandas()

    # Column names in neowiser_p1bs_psd follow WISE conventions.
    # We map the most common ones to the pipeline schema. If some
    # are missing, we fall back to NaNs.
    def col(name: str) -> Optional[pd.Series]:
        return df[name] if name in df.columns else None

    def first_existing(*names: str) -> Optional[pd.Series]:
        """Return the first existing column among the given names."""
        for name in names:
            s = col(name)
            if s is not None:
                return s
        return None

    mjd = col("mjd")
    if mjd is None:
        raise ValueError("NEOWISE SCS result has no 'mjd' column; schema mismatch.")

    w1_mag = first_existing("w1mpro", "w1mag", "w1magp")
    w1_unc = first_existing("w1sigmpro", "w1sig", "w1magpunc")
    w2_mag = first_existing("w2mpro", "w2mag", "w2magp")
    w2_unc = first_existing("w2sigmpro", "w2sig", "w2magpunc")

    ra = first_existing("ra", "ra_deg")
    dec = first_existing("dec", "dec_deg")

    if ra is None or dec is None:
        raise ValueError("NEOWISE SCS result missing 'ra'/'dec' columns.")

    # Frame identifier – use CNTR if no dedicated frame_id column exists.
    frame = first_existing("frame_id", "frmid", "cntr")

    # Quality flag – map from qual_frame if present, else default to 0 (=good).
    qual_src = first_existing("qual_frame", "ph_qual")
    if qual_src is not None:
        # qual_frame is typically an integer, ph_qual is often a letter code.
        # For simplicity, convert to a small integer bucket.
        if np.issubdtype(qual_src.dtype, np.number):
            quality_flag = qual_src.astype(int)
        else:
            # Map letters to 0/1/2 bins; treat anything unrecognized as 1.
            mapping = {"A": 0, "B": 0, "C": 1, "D": 2}
            quality_flag = qual_src.map(mapping).fillna(1).astype(int)
    else:
        quality_flag = pd.Series(0, index=df.index)

    # Single object_id for all detections from this query
    if object_id is None:
        object_id = f"NEOWISE_RA{ra_deg:.5f}_DEC{dec_deg:.5f}"

    out = pd.DataFrame(
        {
            "object_id": object_id,
            "mjd": mjd.astype(float),
            "w1_mag": w1_mag.astype(float) if w1_mag is not None else np.nan,
            "w1_unc": w1_unc.astype(float) if w1_unc is not None else np.nan,
            "w2_mag": w2_mag.astype(float) if w2_mag is not None else np.nan,
            "w2_unc": w2_unc.astype(float) if w2_unc is not None else np.nan,
            "quality_flag": quality_flag,
            "frame_id": frame.astype(str) if frame is not None else "",
            "ra": ra.astype(float),
            "dec": dec.astype(float),
        }
    )

    # Drop rows where both bands are missing
    mask_valid = out["w1_mag"].notna() | out["w2_mag"].notna()
    out = out[mask_valid].reset_index(drop=True)

    return out

def fetch_batch_neowise_irsa(
    targets: List[Tuple[float, float, str]],  # (ra, dec, object_id)
    radius_arcsec: float = 3.0,
    n_jobs: int = 10,
) -> pd.DataFrame:
    """
    Fetch NEOWISE light curves for multiple targets in parallel.

    Uses joblib.Parallel with threading to avoid blocking on network I/O.
    The returned DataFrame is a concatenation of all detections, indexed
    successfully even if some targets fail or have no data.

    Args:
        targets: List of (ra, dec, object_id) tuples.
        radius_arcsec: Cone-search radius.
        n_jobs: Number of concurrent threads.

    Returns:
        Concatenated pandas.DataFrame for all targets.
    """
    from joblib import Parallel, delayed
    import threading
    
    # Progress tracking
    total = len(targets)
    count_lock = threading.Lock()
    completed = [0]
    
    def _fetch_single(t):
        ra, dec, oid = t
        try:
            df = fetch_neowise_lightcurve_irsa(
                ra_deg=ra,
                dec_deg=dec,
                radius_arcsec=radius_arcsec,
                object_id=oid
            )
            
            with count_lock:
                completed[0] += 1
                if completed[0] % 10 == 0 or completed[0] == total:
                    print(f"    Progress: {completed[0]}/{total} targets processed...")
            
            return df
        except Exception as e:
            with count_lock:
                completed[0] += 1
            return pd.DataFrame()

    results = Parallel(n_jobs=n_jobs, backend="threading")(
        delayed(_fetch_single)(t) for t in targets
    )

    if not results:
        return pd.DataFrame()

    return pd.concat(results, ignore_index=True)
