#!/usr/bin/env python3
"""
AGX-PIPE-01 - Online NEOWISE Batch Runner
=========================================

Fetches NEOWISE single-exposure light curves from IRSA for MANY targets
and runs the full AGX-PIPE-01 pipeline on the combined dataset.

Usage (Windows PowerShell example):

    # 1) Prepare a CSV with at least 'ra' and 'dec' columns (degrees)
    #    Optional: 'object_id' column; if missing, IDs are auto-generated.
    #
    #    ra,dec,object_id
    #    210.8023,-47.3721,OBJ_0001
    #    187.7059,12.3911,OBJ_0002
    #
    # 2) Run the batch script:
    python run_neowise_online_batch.py `
        --targets .\targets.csv `
        --radius-arcsec 3.0 `
        --output .\outputs\neowise_batch `
        --no-lazy-hubble
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import pandas as pd

from agx_pipe_01.config import DEFAULT_CONFIG
from agx_pipe_01.data.neowise_irsa import fetch_neowise_lightcurve_irsa
from agx_pipe_01.pipeline import AGXPipeline


def _load_targets(path: Path) -> pd.DataFrame:
    """Load target list CSV with RA/Dec (and optional object_id)."""
    df = pd.read_csv(path)
    required = {"ra", "dec"}
    missing = required - set(df.columns.str.lower())
    if missing:
        raise ValueError(
            f"Targets file must contain columns {sorted(required)} "
            f"(missing: {sorted(missing)})"
        )

    # Normalize column names (lowercase) for robustness
    df.columns = [c.lower() for c in df.columns]

    # Ensure RA/Dec present
    if "ra" not in df.columns or "dec" not in df.columns:
        raise ValueError("Targets file must have 'ra' and 'dec' columns (degrees).")

    # Provide object IDs if missing
    if "object_id" not in df.columns:
        df["object_id"] = [f"OBJ_{i:06d}" for i in range(len(df))]

    return df[["object_id", "ra", "dec"]]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "AGX-PIPE-01 - Run pipeline on many NEOWISE targets "
            "fetched online from IRSA"
        )
    )

    parser.add_argument(
        "--targets",
        type=Path,
        required=True,
        help="CSV file with columns: ra, dec[, object_id]",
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
        default=Path("./outputs/neowise_batch"),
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

    print("=" * 60)
    print("AGX-PIPE-01 - Online NEOWISE Batch Run")
    print("=" * 60)
    print(f"Targets file: {args.targets}")
    print(f"Search radius: {args.radius_arcsec:.2f} arcsec")

    # 1. Load target list
    print("\n[1/4] Loading target list...")
    targets = _load_targets(args.targets)
    print(f"  Loaded {len(targets)} targets.")

    # 2. Fetch NEOWISE light curves for all targets
    print("\n[2/4] Fetching NEOWISE light curves from IRSA...")
    all_rows = []

    for idx, row in targets.iterrows():
        obj_id = str(row["object_id"])
        ra = float(row["ra"])
        dec = float(row["dec"])

        print(f"  [{idx+1}/{len(targets)}] {obj_id}: RA={ra:.6f}, Dec={dec:.6f}")
        df_lc = fetch_neowise_lightcurve_irsa(
            ra_deg=ra,
            dec_deg=dec,
            radius_arcsec=args.radius_arcsec,
            object_id=obj_id,
        )

        if df_lc.empty:
            print("    -> no NEOWISE detections found, skipping.")
            continue

        print(f"    -> {len(df_lc)} detections.")
        all_rows.append(df_lc)

    if not all_rows:
        print("\nNo NEOWISE detections found for any targets; aborting.")
        return

    neowise_df = pd.concat(all_rows, ignore_index=True)
    print(f"\n  Total NEOWISE detections collected: {len(neowise_df)}")
    print(f"  Unique objects with data: {neowise_df['object_id'].nunique()}")

    # 3. Configure pipeline
    print("\n[3/4] Configuring pipeline...")
    config = DEFAULT_CONFIG

    if args.mast_token:
        config.mast_token = args.mast_token

    if args.no_lazy_hubble:
        config.candidate.lazy_load_hubble = False

    # Small optimization for exploratory runs
    config.data.neowise_epochs = 64
    config.model.num_epochs = min(config.model.num_epochs, 50)

    # 4. Run pipeline
    print("\n[4/4] Running AGX-PIPE-01 pipeline on all fetched objects...")
    pipeline = AGXPipeline(
        config=config,
        output_dir=args.output,
    )

    candidate_table = pipeline.run(
        neowise_df=neowise_df,
        generate_figures=not args.no_figures,
    )

    print("\n" + "=" * 60)
    print("TOP CANDIDATES (online NEOWISE batch)")
    print("=" * 60)

    df_out: pd.DataFrame = candidate_table.to_dataframe()
    for _, crow in df_out.head(20).iterrows():
        print(f"\n#{crow['rank']}: {crow['object_id']}")
        print(f"  Confidence: {crow['discovery_confidence']:.4f}")
        print(f"  RA/Dec: {crow['ra']:.4f}, {crow['dec']:.4f}")
        print(f"  Flags: {', '.join(crow['flags'])}")


if __name__ == "__main__":
    main()

