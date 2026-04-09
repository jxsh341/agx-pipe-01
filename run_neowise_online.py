#!/usr/bin/env python3
"""
AGX-PIPE-01 - Online NEOWISE Runner
===================================

Fetches a NEOWISE single-exposure light curve for a single target
from IRSA's SCS service and runs the full AGX-PIPE-01 pipeline on it.

Usage (Windows PowerShell example):

    python run_neowise_online.py `
        --ra 210.8023 `
        --dec -47.3721 `
        --radius-arcsec 3.0 `
        --output .\outputs\neowise_online `
        --no-lazy-hubble `
        --no-figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from agx_pipe_01.config import DEFAULT_CONFIG
from agx_pipe_01.data.neowise_irsa import fetch_neowise_lightcurve_irsa
from agx_pipe_01.pipeline import AGXPipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AGX-PIPE-01 - Run pipeline on a single NEOWISE target fetched online from IRSA"
    )

    parser.add_argument(
        "--ra",
        type=float,
        required=True,
        help="Target right ascension in degrees (ICRS/J2000)",
    )
    parser.add_argument(
        "--dec",
        type=float,
        required=True,
        help="Target declination in degrees (ICRS/J2000)",
    )
    parser.add_argument(
        "--radius-arcsec",
        type=float,
        default=3.0,
        help="Cone-search radius in arcseconds (default: 3.0)",
    )

    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("./outputs/neowise_online"),
        help="Output directory for pipeline results",
    )

    parser.add_argument(
        "--mast-token",
        type=str,
        help="MAST API token (optional, used only for Hubble lazy-loading)",
    )

    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip figure generation",
    )

    parser.add_argument(
        "--no-lazy-hubble",
        action="store_true",
        help="Disable lazy-loading of Hubble data for the top candidates",
    )

    args = parser.parse_args()

    ra = args.ra
    dec = args.dec

    print("=" * 60)
    print("AGX-PIPE-01 - Online NEOWISE Run")
    print("=" * 60)
    print(f"Target: RA={ra:.6f} deg, Dec={dec:.6f} deg")
    print(f"Search radius: {args.radius_arcsec:.2f} arcsec")

    # 1. Fetch NEOWISE light curve from IRSA
    print("\n[1/3] Fetching NEOWISE light curve from IRSA...")
    df = fetch_neowise_lightcurve_irsa(
        ra_deg=ra,
        dec_deg=dec,
        radius_arcsec=args.radius_arcsec,
    )

    if df.empty:
        print("No NEOWISE detections found for this target.")
        return

    print(f"  Retrieved {len(df)} NEOWISE detections.")

    # 2. Configure pipeline
    print("\n[2/3] Configuring pipeline...")
    config = DEFAULT_CONFIG

    if args.mast_token:
        config.mast_token = args.mast_token

    if args.no_lazy_hubble:
        config.candidate.lazy_load_hubble = False

    # For a single object, we can reduce epochs/epochs to speed up
    # (optional; comment out if you want full defaults)
    config.data.neowise_epochs = 64
    config.model.num_epochs = min(config.model.num_epochs, 50)

    # 3. Run pipeline
    print("\n[3/3] Running AGX-PIPE-01 pipeline...")
    pipeline = AGXPipeline(
        config=config,
        output_dir=args.output,
    )

    candidate_table = pipeline.run(
        neowise_df=df,
        generate_figures=not args.no_figures,
    )

    print("\n" + "=" * 60)
    print("TOP CANDIDATES (online NEOWISE run)")
    print("=" * 60)

    df_out: pd.DataFrame = candidate_table.to_dataframe()
    for _, row in df_out.head(10).iterrows():
        print(f"\n#{row['rank']}: {row['object_id']}")
        print(f"  Confidence: {row['discovery_confidence']:.4f}")
        print(f"  RA/Dec: {row['ra']:.4f}, {row['dec']:.4f}")
        print(f"  Flags: {', '.join(row['flags'])}")


if __name__ == "__main__":
    main()

