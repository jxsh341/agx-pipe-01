"""
Cross-Survey Catalog Matching Module
======================================
Automated cross-matching with SIMBAD and Gaia DR3 catalogs
using astroquery to identify known astrophysical objects.

Supports coordinate-based cone searches with configurable radii.
"""

from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
import warnings

# Lazy imports for astroquery components
_SIMBAD_QUERY = None
_GAIA_QUERY = None

@dataclass
class CatalogMatch:
    """Container for match results from a single catalog."""
    catalog_name: str
    object_id: Optional[str] = None
    object_type: Optional[str] = None
    distance_arcsec: Optional[float] = None
    raw_match: Optional[Dict[str, Any]] = field(default_factory=dict, repr=False)

    @property
    def found(self) -> bool:
        return self.object_id is not None

class CatalogMatcher:
    """
    Handles coordinate-based cross-matching with multiple surveys.
    """

    def __init__(self, match_radius_arcsec: float = 2.0):
        """
        Initialize catalog matcher.

        Args:
            match_radius_arcsec: Default search radius in arcseconds.
        """
        self.match_radius_arcsec = match_radius_arcsec
        self._has_astroquery = False
        try:
            import astroquery
            self._has_astroquery = True
        except ImportError:
            warnings.warn("astroquery not installed. Catalog matching will be disabled.")

    def match_all(
        self, 
        ra_deg: float, 
        dec_deg: float, 
        radius_arcsec: Optional[float] = None
    ) -> Dict[str, CatalogMatch]:
        """
        Match coordinates against all supported catalogs.

        Args:
            ra_deg: Right Ascension in degrees.
            dec_deg: Declination in degrees.
            radius_arcsec: Search radius (overrides default).

        Returns:
            Dict mapping catalog name to CatalogMatch results.
        """
        radius = radius_arcsec or self.match_radius_arcsec
        
        results = {
            'simbad': self.match_simbad(ra_deg, dec_deg, radius),
            'gaia': self.match_gaia(ra_deg, dec_deg, radius)
        }
        
        return results

    def match_simbad(self, ra: float, dec: float, radius: float) -> CatalogMatch:
        """Query SIMBAD for matches."""
        if not self._has_astroquery:
            return CatalogMatch(catalog_name='simbad')

        try:
            from astroquery.simbad import Simbad
            from astropy.coordinates import SkyCoord
            import astropy.units as u

            coord = SkyCoord(ra=ra, dec=dec, unit=(u.deg, u.deg), frame='icrs')
            
            # Run cone search
            Simbad.add_votable_fields('otype')
            result_table = Simbad.query_region(coord, radius=radius * u.arcsec)

            if result_table is None or len(result_table) == 0:
                return CatalogMatch(catalog_name='simbad')

            # Get best match (first row)
            # SIMBAD returns main_id and otype (Object Type)
            main_id = str(result_table['main_id'][0])
            otype = str(result_table['otype'][0]) if 'otype' in result_table.colnames else "Unknown"
            
            # Distance if available in results (ra/dec columns exist)
            dist = None
            if 'ra' in result_table.colnames and 'dec' in result_table.colnames:
                match_coord = SkyCoord(
                    ra=result_table['ra'][0], 
                    dec=result_table['dec'][0], 
                    unit=(u.deg, u.deg)
                )
                dist = float(coord.separation(match_coord).arcsec)

            return CatalogMatch(
                catalog_name='simbad',
                object_id=main_id,
                object_type=otype,
                distance_arcsec=dist,
                raw_match={col: result_table[col][0] for col in result_table.colnames}
            )

        except Exception as e:
            warnings.warn(f"SIMBAD query failed for ({ra}, {dec}): {str(e)}")
            return CatalogMatch(catalog_name='simbad')

    def match_gaia(self, ra: float, dec: float, radius: float) -> CatalogMatch:
        """Query Gaia DR3 for matches."""
        if not self._has_astroquery:
            return CatalogMatch(catalog_name='gaia')

        try:
            from astroquery.gaia import Gaia
            from astropy.coordinates import SkyCoord
            import astropy.units as u

            # Disable Gaia noise
            Gaia.MAIN_GAIA_TABLE = "gaiaedr3.gaia_source" # Use EDR3/DR3
            Gaia.ROW_LIMIT = 5

            coord = SkyCoord(ra=ra, dec=dec, unit=(u.deg, u.deg), frame='icrs')
            
            # Synchronous cone search
            job = Gaia.cone_search_async(coord, radius=radius * u.arcsec, verbose=False)
            result_table = job.get_results()

            if result_table is None or len(result_table) == 0:
                return CatalogMatch(catalog_name='gaia')

            # Get best match
            source_id = str(result_table['source_id'][0])
            dist = float(result_table['dist'][0] * 3600.0) if 'dist' in result_table.colnames else None

            # Determine a rough 'type' based on Gaia parameters (e.g. non-zero parallax)
            parallax = float(result_table['parallax'][0]) if not np.isnan(result_table['parallax'][0]) else 0.0
            obj_type = "Gaia Star" if parallax > 0.5 else "Gaia Source"

            return CatalogMatch(
                catalog_name='gaia',
                object_id=f"Gaia DR3 {source_id}",
                object_type=obj_type,
                distance_arcsec=dist,
                raw_match={col: result_table[col][0] for col in result_table.colnames}
            )

        except Exception as e:
            warnings.warn(f"Gaia query failed for ({ra}, {dec}): {str(e)}")
            return CatalogMatch(catalog_name='gaia')

    def batch_match(self, coordinates: np.ndarray, radius_arcsec: Optional[float] = None) -> List[Dict[str, CatalogMatch]]:
        """
        Match a batch of coordinates. 
        Note: Currently sequential to avoid server rate limits.
        """
        results = []
        for ra, dec in coordinates:
            results.append(self.match_all(ra, dec, radius_arcsec))
        return results
