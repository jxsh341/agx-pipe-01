#!/usr/bin/env python3
"""
AGX-PIPE-01 - Random Sky Target Generator
=========================================

Generate a simple CSV of random sky positions (RA/Dec) that you can feed
into the NEOWISE online batch runner, without needing to know anything
about sky regions or coordinates.

Usage (Windows PowerShell example):

    python make_random_targets.py `
        --n-targets 500 `
        --output .\targets_random.csv

Then run:

    python run_neowise_online_batch.py `
        --targets .\targets_random.csv `
        --radius-arcsec 3.0 `
        --output .\outputs\neowise_random `
        --no-lazy-hubble
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate random sky positions (RA/Dec) for AGX-PIPE-01 "
            "NEOWISE online batch discovery."
        )
    )

    parser.add_argument(
        "--n-targets",
        type=int,
        default=200,
        help="Number of random targets to generate (default: 200).",
    )

    parser.add_argument(
        "--dec-min",
        type=float,
        default=-60.0,
        help=(
            "Minimum declination in degrees (default: -60). "
            "Keeps us away from extreme polar regions."
        ),
    )

    parser.add_argument(
        "--dec-max",
        type=float,
        default=60.0,
        help=(
            "Maximum declination in degrees (default: 60). "
            "Keeps us away from extreme polar regions."
        ),
    )

    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("./targets_random.csv"),
        help="Output CSV path (default: ./targets_random.csv).",
    )

    args = parser.parse_args()

    n = args.n_targets
    dec_min = args.dec_min
    dec_max = args.dec_max

    if dec_min >= dec_max:
        raise ValueError("--dec-min must be less than --dec-max")

    # Uniform in RA [0, 360), uniform in Dec between dec_min and dec_max.
    # (This is simple and good enough for exploratory discovery.)
    rng = np.random.default_rng()
    ra = rng.uniform(0.0, 360.0, size=n)
    dec = rng.uniform(dec_min, dec_max, size=n)

    df = pd.DataFrame(
        {
            "object_id": [f"RANDOM_{i:06d}" for i in range(n)],
            "ra": ra,
            "dec": dec,
        }
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    print(f"Generated {n} random targets.")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()

