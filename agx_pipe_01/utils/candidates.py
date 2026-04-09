"""
Candidate Prioritization Module
================================
Ranks candidates by discovery confidence and manages lazy-loading
of additional survey data for top candidates.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass, field
import json
import warnings


@dataclass
class Candidate:
    """Represents a discovery candidate."""
    object_id: str
    ra: float
    dec: float
    discovery_confidence: float
    hdbscan_anomaly: float
    iforest_anomaly: float
    multi_survey_agreement: float
    multi_epoch_persistence: float
    catalog_novelty: float
    cluster_label: int = -1
    cluster_probability: float = 0.0
    rank: int = 0
    flags: List[str] = field(default_factory=list)
    hubble_loaded: bool = False
    gaia_loaded: bool = False
    panstarrs_loaded: bool = False
    tmass_loaded: bool = False
    # Categorization fields (populated by categorization stage)
    top_hypotheses: List[Tuple[str, float]] = field(default_factory=list)
    classification_entropy: float = 0.0
    novelty_score: float = 0.0
    nearest_ref_class: str = ""
    nearest_ref_sigma: float = 0.0
    meta_categories: List[str] = field(default_factory=list)
    discovery_note: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        d = {
            'object_id': self.object_id,
            'ra': self.ra,
            'dec': self.dec,
            'discovery_confidence': self.discovery_confidence,
            'hdbscan_anomaly': self.hdbscan_anomaly,
            'iforest_anomaly': self.iforest_anomaly,
            'multi_survey_agreement': self.multi_survey_agreement,
            'multi_epoch_persistence': self.multi_epoch_persistence,
            'catalog_novelty': self.catalog_novelty,
            'cluster_label': self.cluster_label,
            'cluster_probability': self.cluster_probability,
            'rank': self.rank,
            'flags': self.flags,
            'hubble_loaded': self.hubble_loaded,
            'gaia_loaded': self.gaia_loaded,
            'panstarrs_loaded': self.panstarrs_loaded,
            'tmass_loaded': self.tmass_loaded,
        }
        # Categorization fields
        if self.top_hypotheses:
            d['top_hypotheses'] = [
                {'category': name, 'probability': prob}
                for name, prob in self.top_hypotheses
            ]
            d['classification_entropy'] = self.classification_entropy
            d['novelty_score'] = self.novelty_score
            d['nearest_ref_class'] = self.nearest_ref_class
            d['nearest_ref_sigma'] = self.nearest_ref_sigma
            d['meta_categories'] = self.meta_categories
            d['discovery_note'] = self.discovery_note
        return d


@dataclass
class CandidateTable:
    """Ranked table of discovery candidates."""
    candidates: List[Candidate]
    n_total: int
    n_above_threshold: int
    threshold: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert to pandas DataFrame."""
        data = [c.to_dict() for c in self.candidates]
        df = pd.DataFrame(data)
        
        # Sort by discovery confidence
        if not df.empty:
            df = df.sort_values('discovery_confidence', ascending=False)
        
        return df
    
    def to_csv(self, filepath: Path):
        """Save to CSV file."""
        df = self.to_dataframe()
        df.to_csv(filepath, index=False)
    
    def to_json(self, filepath: Path):
        """Save to JSON file."""
        data = {
            'metadata': self.metadata,
            'n_candidates': len(self.candidates),
            'candidates': [c.to_dict() for c in self.candidates],
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)


class CandidateRanker:
    """
    Ranks candidates by discovery confidence.
    
    Applies additional scoring heuristics and flags
    for prioritization.
    """
    
    def __init__(
        self,
        confidence_threshold: float = 0.5,
        top_k: int = 100,
        min_ra: float = 0.0,
        max_ra: float = 360.0,
        min_dec: float = -90.0,
        max_dec: float = 90.0,
    ):
        """
        Initialize ranker.
        
        Args:
            confidence_threshold: Minimum confidence for candidates
            top_k: Maximum candidates to return
            min_ra: Minimum RA for filtering
            max_ra: Maximum RA for filtering
            min_dec: Minimum Dec for filtering
            max_dec: Maximum Dec for filtering
        """
        self.confidence_threshold = confidence_threshold
        self.top_k = top_k
        self.min_ra = min_ra
        self.max_ra = max_ra
        self.min_dec = min_dec
        self.max_dec = max_dec
        
    def rank(
        self,
        anomaly_scores: Any,  # AnomalyScores
        coordinates: np.ndarray,
        cluster_labels: Optional[np.ndarray] = None,
        cluster_probs: Optional[np.ndarray] = None,
    ) -> CandidateTable:
        """
        Rank candidates by discovery confidence.
        
        Args:
            anomaly_scores: AnomalyScores from detector
            coordinates: RA/Dec coordinates (N, 2)
            cluster_labels: HDBSCAN cluster labels
            cluster_probs: Cluster membership probabilities
            
        Returns:
            Ranked CandidateTable
        """
        n_objects = len(anomaly_scores.object_ids)
        
        # Build candidate list
        candidates = []
        
        for i in range(n_objects):
            ra = coordinates[i, 0] if coordinates is not None else 0.0
            dec = coordinates[i, 1] if coordinates is not None else 0.0
            
            # Skip if outside coordinate bounds
            if not (self.min_ra <= ra <= self.max_ra):
                continue
            if not (self.min_dec <= dec <= self.max_dec):
                continue
            
            candidate = Candidate(
                object_id=anomaly_scores.object_ids[i],
                ra=ra,
                dec=dec,
                discovery_confidence=float(anomaly_scores.final_confidence[i]),
                hdbscan_anomaly=float(anomaly_scores.hdbscan_anomaly[i]),
                iforest_anomaly=float(anomaly_scores.iforest_anomaly[i]),
                multi_survey_agreement=float(anomaly_scores.multi_survey_agreement[i]),
                multi_epoch_persistence=float(anomaly_scores.multi_epoch_persistence[i]),
                catalog_novelty=float(anomaly_scores.catalog_novelty[i]),
                cluster_label=int(cluster_labels[i]) if cluster_labels is not None else -1,
                cluster_probability=float(cluster_probs[i]) if cluster_probs is not None else 0.0,
            )
            
            # Add flags based on scores
            candidate.flags = self._compute_flags(candidate)
            
            candidates.append(candidate)
        
        # Sort by discovery confidence
        candidates.sort(key=lambda c: c.discovery_confidence, reverse=True)
        
        # Assign ranks
        for i, c in enumerate(candidates):
            c.rank = i + 1
        
        # Filter by threshold and top_k
        n_above_threshold = sum(
            1 for c in candidates if c.discovery_confidence >= self.confidence_threshold
        )
        
        filtered = [
            c for c in candidates
            if c.discovery_confidence >= self.confidence_threshold
        ][:self.top_k]
        
        return CandidateTable(
            candidates=filtered,
            n_total=n_objects,
            n_above_threshold=n_above_threshold,
            threshold=self.confidence_threshold,
            metadata={
                'version': '1.1.0',
                'pipeline': 'AGX-PIPE-01',
            },
        )
    
    def _compute_flags(self, candidate: Candidate) -> List[str]:
        """
        Compute quality flags for a candidate.
        
        Args:
            candidate: Candidate object
            
        Returns:
            List of flag strings
        """
        flags = []
        
        # High confidence anomaly
        if candidate.discovery_confidence >= 0.8:
            flags.append('HIGH_CONFIDENCE')
        elif candidate.discovery_confidence >= 0.6:
            flags.append('MEDIUM_CONFIDENCE')
        
        # Strong HDBSCAN anomaly (continuous score, not label-based)
        if candidate.hdbscan_anomaly >= 0.7:
            flags.append('HDBSCAN_OUTLIER')
        
        # Strong Isolation Forest anomaly
        if candidate.iforest_anomaly >= 0.8:
            flags.append('IFOREST_OUTLIER')
        
        # Multi-survey detection
        if candidate.multi_survey_agreement >= 0.75:
            flags.append('MULTI_SURVEY')
        
        # Persistent variability
        if candidate.multi_epoch_persistence >= 0.7:
            flags.append('PERSISTENT_VAR')
        
        # Novel object
        if candidate.catalog_novelty >= 0.8:
            flags.append('NOVEL')
        
        # Noise point in HDBSCAN
        if candidate.cluster_label == -1:
            flags.append('HDBSCAN_NOISE')
        
        return flags


class LazyLoader:
    """
    Manages lazy-loading of survey data for top candidates.
    
    Only loads expensive survey data (Hubble, Gaia, etc.)
    for high-priority candidates to minimize API usage.
    """
    
    def __init__(
        self,
        hubble_loader: Optional[Any] = None,
        gaia_loader: Optional[Any] = None,
        panstarrs_loader: Optional[Any] = None,
        tmass_loader: Optional[Any] = None,
        lazy_threshold: float = 0.7,
    ):
        """
        Initialize lazy loader.
        
        Args:
            hubble_loader: HubbleDataLoader instance
            gaia_loader: GaiaDataLoader instance
            panstarrs_loader: PanSTARRSDataLoader instance
            tmass_loader: TwoMASSDataLoader instance
            lazy_threshold: Only load for candidates above this confidence
        """
        self.hubble_loader = hubble_loader
        self.gaia_loader = gaia_loader
        self.panstarrs_loader = panstarrs_loader
        self.tmass_loader = tmass_loader
        self.lazy_threshold = lazy_threshold
        
        self._loaded_data: Dict[str, Dict[str, Any]] = {}
        
    def load_for_candidates(
        self,
        candidates: List[Candidate],
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> List[Candidate]:
        """
        Load survey data for qualifying candidates.
        
        Args:
            candidates: List of candidates
            progress_callback: Optional callback(current, total)
            
        Returns:
            Updated candidates with loaded data flags
        """
        total = len(candidates)
        
        for i, candidate in enumerate(candidates):
            # Only load for high-confidence candidates
            if candidate.discovery_confidence < self.lazy_threshold:
                continue
            
            # Load Hubble data
            if self.hubble_loader is not None and not candidate.hubble_loaded:
                lc = self.hubble_loader.load_for_candidate(
                    object_id=candidate.object_id,
                    ra=candidate.ra,
                    dec=candidate.dec,
                )
                if lc is not None:
                    candidate.hubble_loaded = True
                    self._store_data(candidate.object_id, 'hubble', lc)
            
            # Load Gaia data
            if self.gaia_loader is not None and not candidate.gaia_loaded:
                lc = self.gaia_loader.load_for_candidate(
                    object_id=candidate.object_id,
                    ra=candidate.ra,
                    dec=candidate.dec,
                )
                if lc is not None:
                    candidate.gaia_loaded = True
                    self._store_data(candidate.object_id, 'gaia', lc)
            
            # Load Pan-STARRS data
            if self.panstarrs_loader is not None and not candidate.panstarrs_loaded:
                lc = self.panstarrs_loader.load_for_candidate(
                    object_id=candidate.object_id,
                    ra=candidate.ra,
                    dec=candidate.dec,
                )
                if lc is not None:
                    candidate.panstarrs_loaded = True
                    self._store_data(candidate.object_id, 'panstarrs', lc)
            
            # Load 2MASS data
            if self.tmass_loader is not None and not candidate.tmass_loaded:
                lc = self.tmass_loader.load_for_candidate(
                    object_id=candidate.object_id,
                    ra=candidate.ra,
                    dec=candidate.dec,
                )
                if lc is not None:
                    candidate.tmass_loaded = True
                    self._store_data(candidate.object_id, '2mass', lc)
            
            if progress_callback:
                progress_callback(i + 1, total)
        
        return candidates
    
    def _store_data(self, object_id: str, survey: str, data: Any):
        """Store loaded data."""
        if object_id not in self._loaded_data:
            self._loaded_data[object_id] = {}
        self._loaded_data[object_id][survey] = data
    
    def get_loaded_data(
        self,
        object_id: str,
        survey: Optional[str] = None,
    ) -> Optional[Any]:
        """
        Get loaded survey data for an object.
        
        Args:
            object_id: Object identifier
            survey: Survey name (None for all)
            
        Returns:
            Loaded data or None
        """
        if object_id not in self._loaded_data:
            return None
        
        if survey is not None:
            return self._loaded_data[object_id].get(survey)
        
        return self._loaded_data[object_id]
    
    def get_summary(self) -> Dict[str, int]:
        """Get summary of loaded data."""
        summary = {
            'total_objects': len(self._loaded_data),
            'hubble': 0,
            'gaia': 0,
            'panstarrs': 0,
            '2mass': 0,
        }
        
        for data in self._loaded_data.values():
            if 'hubble' in data:
                summary['hubble'] += 1
            if 'gaia' in data:
                summary['gaia'] += 1
            if 'panstarrs' in data:
                summary['panstarrs'] += 1
            if '2mass' in data:
                summary['2mass'] += 1
        
        return summary


class CandidateExporter:
    """
    Exports candidate tables in various formats.
    """
    
    def __init__(self, output_dir: Path):
        """
        Initialize exporter.
        
        Args:
            output_dir: Output directory
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def export(
        self,
        table: CandidateTable,
        base_name: str = 'candidates',
        formats: List[str] = None,
    ) -> Dict[str, Path]:
        """
        Export candidate table.
        
        Args:
            table: CandidateTable to export
            base_name: Base filename
            formats: Output formats ('csv', 'json', 'parquet')
            
        Returns:
            Dictionary of format to filepath
        """
        formats = formats or ['csv', 'json']
        paths = {}
        
        if 'csv' in formats:
            path = self.output_dir / f"{base_name}.csv"
            table.to_csv(path)
            paths['csv'] = path
        
        if 'json' in formats:
            path = self.output_dir / f"{base_name}.json"
            table.to_json(path)
            paths['json'] = path
        
        if 'parquet' in formats:
            path = self.output_dir / f"{base_name}.parquet"
            table.to_dataframe().to_parquet(path)
            paths['parquet'] = path
        
        return paths
    
    def export_summary(
        self,
        table: CandidateTable,
        filepath: Optional[Path] = None,
    ) -> Path:
        """
        Export summary statistics.
        
        Args:
            table: CandidateTable
            filepath: Output filepath
            
        Returns:
            Path to summary file
        """
        if filepath is None:
            filepath = self.output_dir / 'summary.txt'
        
        df = table.to_dataframe()
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("AGX-PIPE-01 v1.1 - Candidate Summary\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Total objects analyzed: {table.n_total}\n")
            f.write(f"Candidates above threshold: {table.n_above_threshold}\n")
            f.write(f"Confidence threshold: {table.threshold}\n")
            f.write(f"Top candidates returned: {len(table.candidates)}\n\n")
            
            if not df.empty:
                f.write("Score Statistics:\n")
                f.write("-" * 30 + "\n")
                
                score_cols = [
                    'discovery_confidence',
                    'hdbscan_anomaly',
                    'iforest_anomaly',
                    'multi_survey_agreement',
                    'multi_epoch_persistence',
                    'catalog_novelty',
                ]
                
                for col in score_cols:
                    if col in df.columns:
                        f.write(f"{col}:\n")
                        f.write(f"  Mean: {df[col].mean():.4f}\n")
                        f.write(f"  Std:  {df[col].std():.4f}\n")
                        f.write(f"  Min:  {df[col].min():.4f}\n")
                        f.write(f"  Max:  {df[col].max():.4f}\n\n")
                
                # Flag distribution
                if 'flags' in df.columns:
                    f.write("Flag Distribution:\n")
                    f.write("-" * 30 + "\n")
                    
                    all_flags = []
                    for flags in df['flags']:
                        all_flags.extend(flags)
                    
                    from collections import Counter
                    flag_counts = Counter(all_flags)
                    
                    for flag, count in flag_counts.most_common():
                        f.write(f"  {flag}: {count}\n")
        
        return filepath
