#!/usr/bin/env python3
"""
AGX-PIPE-01 v1.1 - Example Runner
==================================
Demonstrates the pipeline with synthetic data.

Usage:
    python run_example.py
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from agx_pipe_01.pipeline import AGXPipeline
from agx_pipe_01.config import PipelineConfig


def generate_synthetic_neowise_data(
    n_objects: int = 1000,
    n_epochs: int = 64,
    n_anomalies: int = 20,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic NEOWISE-like data for testing.
    
    Args:
        n_objects: Number of objects
        n_epochs: Number of epochs per object
        n_anomalies: Number of anomalous objects
        seed: Random seed
        
    Returns:
        DataFrame with synthetic NEOWISE data
    """
    np.random.seed(seed)
    
    rows = []
    anomaly_ids = set(np.random.choice(n_objects, n_anomalies, replace=False))
    
    for obj_idx in range(n_objects):
        obj_id = f"AGX_{obj_idx:06d}"
        
        # Random coordinates
        ra = np.random.uniform(0, 360)
        dec = np.random.uniform(-90, 90)
        
        # Base magnitudes
        is_anomaly = obj_idx in anomaly_ids
        
        if is_anomaly:
            # Anomalies have unusual properties
            w1_base = np.random.uniform(14, 18)
            w2_base = np.random.uniform(13, 17)
            variability = np.random.uniform(0.3, 0.8)  # High variability
        else:
            # Normal objects
            w1_base = np.random.uniform(15, 20)
            w2_base = np.random.uniform(14, 19)
            variability = np.random.uniform(0.01, 0.1)  # Low variability
        
        # Generate epochs
        base_mjd = 56000 + np.random.uniform(0, 3000)
        
        for epoch_idx in range(n_epochs):
            mjd = base_mjd + epoch_idx * 10 + np.random.uniform(-1, 1)
            
            # Add variability
            phase = 2 * np.pi * epoch_idx / n_epochs
            w1_var = variability * np.sin(phase + np.random.uniform(0, 2*np.pi))
            w2_var = variability * 0.8 * np.sin(phase * 1.2 + np.random.uniform(0, 2*np.pi))
            
            w1_mag = w1_base + w1_var + np.random.normal(0, 0.05)
            w2_mag = w2_base + w2_var + np.random.normal(0, 0.05)
            
            # Uncertainties
            w1_unc = np.random.uniform(0.02, 0.15)
            w2_unc = np.random.uniform(0.02, 0.15)
            
            # Quality flags (mostly good)
            quality_flag = np.random.choice([0, 0, 0, 0, 1, 2], p=[0.8, 0.05, 0.05, 0.05, 0.03, 0.02])
            
            # Frame ID
            frame_id = f"F{np.random.randint(10000, 99999)}"
            
            rows.append({
                'object_id': obj_id,
                'mjd': mjd,
                'w1_mag': w1_mag,
                'w1_unc': w1_unc,
                'w2_mag': w2_mag,
                'w2_unc': w2_unc,
                'quality_flag': quality_flag,
                'frame_id': frame_id,
                'ra': ra,
                'dec': dec,
            })
    
    return pd.DataFrame(rows)


def main():
    """Run example pipeline with synthetic data."""
    print("=" * 60)
    print("AGX-PIPE-01 v1.1 - Example Run")
    print("=" * 60)
    
    # Generate synthetic data
    print("\nGenerating synthetic NEOWISE data...")
    np.random.seed(42)
    
    df = generate_synthetic_neowise_data(
        n_objects=500,  # Smaller for quick demo
        n_epochs=64,
        n_anomalies=15,
    )
    
    print(f"Generated {len(df)} observations for {df['object_id'].nunique()} objects")
    
    # Save synthetic data
    output_dir = Path("./outputs/example")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    data_path = output_dir / "synthetic_neowise.parquet"
    df.to_parquet(data_path)
    print(f"Saved synthetic data to {data_path}")
    
    # Create configuration optimized for demo
    config = PipelineConfig()
    config.model.num_epochs = 30  # Fewer epochs for demo
    config.model.batch_size = 32
    config.candidate.top_k_candidates = 50
    config.candidate.confidence_threshold = 0.4
    
    # Run pipeline
    print("\n" + "=" * 60)
    print("Running AGX-PIPE-01 Pipeline")
    print("=" * 60)
    
    pipeline = AGXPipeline(
        config=config,
        output_dir=output_dir,
    )
    
    candidate_table = pipeline.run(
        neowise_df=df,
        generate_figures=True,
    )
    
    # Print results
    print("\n" + "=" * 60)
    print("DISCOVERY RESULTS")
    print("=" * 60)
    
    df_results = candidate_table.to_dataframe()
    
    if not df_results.empty:
        print(f"\nTop 10 Candidates:")
        print("-" * 60)
        
        for _, row in df_results.head(10).iterrows():
            print(f"\nRank #{row['rank']}: {row['object_id']}")
            print(f"  Discovery Confidence: {row['discovery_confidence']:.4f}")
            print(f"  Position: RA={row['ra']:.4f}, Dec={row['dec']:.4f}")
            print(f"  HDBSCAN Anomaly: {row['hdbscan_anomaly']:.4f}")
            print(f"  Isolation Forest: {row['iforest_anomaly']:.4f}")
            print(f"  Flags: {', '.join(row['flags'])}")
        
        # Check how many true anomalies were found
        true_anomaly_ids = {f"AGX_{i:06d}" for i in range(15)}
        found_anomalies = sum(1 for c in candidate_table.candidates 
                             if c.object_id in true_anomaly_ids)
        
        print(f"\n{'=' * 60}")
        print(f"True anomalies in top candidates: {found_anomalies}/{len(true_anomaly_ids)}")
        print(f"{'=' * 60}")
    
    print(f"\nOutput files saved to: {output_dir}")
    print(f"  - Candidates: {output_dir / 'candidates'}")
    print(f"  - Figures: {output_dir / 'figures'}")
    print(f"  - Model: {output_dir / 'neowise_autoencoder.pt'}")


if __name__ == '__main__':
    main()
