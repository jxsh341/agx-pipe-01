"""
Verification script for Catalog Matching Integration.
Tests SIMBAD and Gaia DR3 queries with a known object.
"""

import sys
from pathlib import Path
import numpy as np

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from agx_pipe_01.data.catalog_match import CatalogMatcher

def test_catalog_matcher():
    print("=" * 60)
    print("Catalog Matcher Verification")
    print("=" * 60)
    
    matcher = CatalogMatcher(match_radius_arcsec=5.0)
    
    # Test coordinates: Crab Nebula (M1)
    ra, dec = 83.6332125, 22.014461
    print(f"Querying for Crab Nebula (M1) at ({ra}, {dec})...")
    
    results = matcher.match_all(ra, dec)
    
    # Check SIMBAD
    simbad = results.get('simbad')
    if simbad and simbad.found:
        print(f"  [PASS] SIMBAD found: {simbad.object_id} ({simbad.object_type})")
        print(f"         Distance: {simbad.distance_arcsec:.2f} arcsec")
    else:
        print("  [FAIL] SIMBAD match not found.")
        
    # Check Gaia
    gaia = results.get('gaia')
    if gaia and gaia.found:
        print(f"  [PASS] Gaia found: {gaia.object_id} ({gaia.object_type})")
        print(f"         Distance: {gaia.distance_arcsec:.2f} arcsec")
    else:
        print("  [FAIL] Gaia match not found.")
        
    print("-" * 60)
    
    # Test coordinates: Polaris
    ra, dec = 37.95456067, 89.26410897
    print(f"Querying for Polaris at ({ra}, {dec})...")
    results = matcher.match_all(ra, dec)
    
    for cat, res in results.items():
        if res.found:
            print(f"  [PASS] {cat.upper()} found: {res.object_id} ({res.object_type})")
        else:
            print(f"  [FAIL] {cat.upper()} match not found.")

if __name__ == "__main__":
    try:
        test_catalog_matcher()
    except Exception as e:
        print(f"\n[ERROR] Verification failed: {str(e)}")
        import traceback
        traceback.print_exc()
