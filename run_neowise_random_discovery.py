#!/usr/bin/env python3
"""
AGX-PIPE-01 - Random-Sky NEOWISE Discovery Runner
=================================================

Single command to:
  1) Generate random sky targets,
  2) Fetch NEOWISE single-exposure light curves from IRSA,
  3) Run the full AGX-PIPE-01 anomaly pipeline,
  4) Output ranked discovery candidates.

Usage (Windows PowerShell example):

    python run_neowise_random_discovery.py --n-targets 200 --radius-arcsec 3.0 --no-lazy-hubble
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from agx_pipe_01.config import DEFAULT_CONFIG
from agx_pipe_01.data.neowise_irsa import fetch_neowise_lightcurve_irsa
from agx_pipe_01.pipeline import AGXPipeline


def _generate_random_targets(
    n_targets: int,
    dec_min: float,
    dec_max: float,
) -> pd.DataFrame:
    """Generate random RA/Dec targets with simple object IDs."""
    if dec_min >= dec_max:
        raise ValueError("dec_min must be less than dec_max")

    rng = np.random.default_rng()
    ra = rng.uniform(0.0, 360.0, size=n_targets)
    dec = rng.uniform(dec_min, dec_max, size=n_targets)

    return pd.DataFrame(
        {
            "object_id": [f"RANDOM_{i:06d}" for i in range(n_targets)],
            "ra": ra,
            "dec": dec,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Random-sky discovery: generate random targets, fetch NEOWISE "
            "from IRSA, and run AGX-PIPE-01 anomaly pipeline."
        )
    )

    parser.add_argument(
        "--n-targets",
        type=int,
        default=200,
        help="Number of random sky targets to generate (default: 200).",
    )

    parser.add_argument(
        "--radius-arcsec",
        type=float,
        default=3.0,
        help="Cone-search radius in arcseconds for NEOWISE (default: 3.0).",
    )

    parser.add_argument(
        "--dec-min",
        type=float,
        default=-60.0,
        help="Minimum declination in degrees (default: -60).",
    )

    parser.add_argument(
        "--dec-max",
        type=float,
        default=60.0,
        help="Maximum declination in degrees (default: 60).",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("./outputs/discovery_runs"),
        help="Base output directory (default: ./outputs/discovery_runs). "
             "Each run creates a timestamped subfolder automatically.",
    )

    parser.add_argument(
        "--mast-token",
        type=str,
        help="MAST API token (optional, for Hubble lazy-loading).",
    )

    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip figure generation.",
    )

    parser.add_argument(
        "--no-lazy-hubble",
        action="store_true",
        help="Disable lazy-loading of Hubble data for top candidates.",
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=10,
        help="Number of concurrent threads for IRSA fetching (default: 10).",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("AGX-PIPE-01 - Random-Sky NEOWISE Discovery")
    print("=" * 60)
    print(f"Random targets: {args.n_targets}")
    print(f"Dec range: [{args.dec_min:.1f}, {args.dec_max:.1f}] deg")
    print(f"NEOWISE search radius: {args.radius_arcsec:.2f} arcsec")
    print(f"Concurrency: {args.threads} threads")

    # 1. Generate random targets
    print("\n[1/4] Generating random sky targets...")
    targets_df = _generate_random_targets(
        n_targets=args.n_targets,
        dec_min=args.dec_min,
        dec_max=args.dec_max,
    )
    print(f"  Generated {len(targets_df)} targets.")

    # 2. Fetch NEOWISE & ZTF light curves for all random targets
    print("\n[2/5] Fetching light curves from IRSA...")
    from agx_pipe_01.data.neowise_irsa import fetch_batch_neowise_irsa
    from agx_pipe_01.data.ztf_irsa import fetch_batch_ztf_irsa
    
    # Prepare target tuples (ra, dec, object_id)
    target_tuples = [
        (float(row["ra"]), float(row["dec"]), str(row["object_id"]))
        for _, row in targets_df.iterrows()
    ]

    print("  -> Fetching NEOWISE (Infrared)...")
    neowise_df = fetch_batch_neowise_irsa(
        targets=target_tuples,
        radius_arcsec=args.radius_arcsec,
        n_jobs=args.threads
    )
    
    print("  -> Fetching ZTF (Optical)...")
    ztf_df = fetch_batch_ztf_irsa(
        targets=target_tuples,
        radius_arcsec=args.radius_arcsec,
        n_jobs=args.threads
    )

    if neowise_df.empty and ztf_df.empty:
        print("\nNo detections found for any random targets; aborting.")
        return

    print(f"\n  Total NEOWISE detections: {len(neowise_df) if not neowise_df.empty else 0}")
    print(f"  Total ZTF detections: {len(ztf_df) if not ztf_df.empty else 0}")

    # 3. Configure pipeline
    print("\n[3/5] Configuring pipeline...")
    config = DEFAULT_CONFIG

    if args.mast_token:
        config.mast_token = args.mast_token

    if args.no_lazy_hubble:
        config.candidate.lazy_load_hubble = False

    # Light optimization for exploratory runs
    config.data.neowise_epochs = 64
    config.model.num_epochs = min(config.model.num_epochs, 50)

    # 4. Run pipeline
    print("\n[4/5] Running AGX-PIPE-01 v2.0 on random-sky sample...")
    pipeline = AGXPipeline(
        config=config,
        output_dir=args.output,
    )

    candidate_table = pipeline.run(
        neowise_df=neowise_df,
        ztf_df=ztf_df,
        generate_figures=not args.no_figures,
    )

    print("\n" + "=" * 60)
    print("TOP CANDIDATES (Random-Sky Discovery)")
    print("=" * 60)

    df_out: pd.DataFrame = candidate_table.to_dataframe()
    for _, crow in df_out.head(20).iterrows():
        print(f"\n#{crow['rank']}: {crow['object_id']}")
        print(f"  Confidence: {crow['discovery_confidence']:.4f}")
        print(f"  RA/Dec: {crow['ra']:.4f}, {crow['dec']:.4f}")
        print(f"  Flags: {', '.join(crow['flags'])}")


if __name__ == "__main__":
    main()

