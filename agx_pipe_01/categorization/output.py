"""
Categorization Output & Discovery Notes Module
=================================================
Structured output format and publication-ready discovery note
generation for probabilistic categorization results.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import json
from pathlib import Path

from .features import PhysicsFeatures
from .reference import ReferenceComparison
from .uncertainty import UncertaintyMetrics


@dataclass
class CategorizationResult:
    """
    Complete categorization result for a single object.

    This is the primary output dataclass combining all categorization
    information for downstream use and export.
    """
    object_id: str
    anomaly_score: float

    # Top hypotheses
    top_hypotheses: List[Tuple[str, float]]
    all_probabilities: Dict[str, float]

    # Uncertainty
    entropy: float
    novelty_score: float

    # Reference comparison
    nearest_ref_class: str
    nearest_ref_sigma: float

    # Physics features
    physics_features: Dict[str, float]

    # Meta-categories
    meta_categories: List[str]

    # Explanation
    explanation: Dict[str, float]

    # Discovery note
    discovery_note: str

    # Flags
    flags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Convert to serializable dictionary."""
        return {
            'object_id': self.object_id,
            'anomaly_score': self.anomaly_score,
            'top_hypotheses': [
                {'category': name, 'probability': prob}
                for name, prob in self.top_hypotheses
            ],
            'all_probabilities': self.all_probabilities,
            'entropy': self.entropy,
            'novelty_score': self.novelty_score,
            'nearest_ref_class': self.nearest_ref_class,
            'nearest_ref_sigma': self.nearest_ref_sigma,
            'physics_features': self.physics_features,
            'meta_categories': self.meta_categories,
            'explanation': self.explanation,
            'discovery_note': self.discovery_note,
            'flags': self.flags,
        }


class CategorizationReportGenerator:
    """
    Generates publication-ready discovery notes and summary reports
    for categorization results.
    """

    def generate_discovery_note(
        self,
        object_id: str,
        anomaly_score: float,
        top_hypotheses: List[Tuple[str, float]],
        entropy: float,
        novelty_score: float,
        nearest_ref_class: str,
        nearest_ref_sigma: float,
        meta_categories: List[str],
        does_not_fit: bool,
        catalog_match_info: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Generate a publication-ready discovery note for one object.

        Args:
            object_id: Object identifier
            anomaly_score: Overall anomaly score
            top_hypotheses: Top hypothesis categories with probabilities
            entropy: Classification entropy
            novelty_score: Novelty score
            nearest_ref_class: Nearest reference class
            nearest_ref_sigma: Sigma distance to nearest reference
            meta_categories: Assigned behavioral meta-categories
            does_not_fit: Whether the object doesn't fit known categories
            catalog_match_info: Cross-survey matches (SIMBAD/Gaia)

        Returns:
            Discovery note string
        """
        lines = []

        # Opening
        lines.append(
            f"Object {object_id} detected with anomaly score "
            f"{anomaly_score:.3f}."
        )

        # Catalog Matches (Simbad/Gaia)
        if catalog_match_info:
            matches = []
            for cat, m in catalog_match_info.items():
                if hasattr(m, 'found') and m.found:
                    matches.append(f"{m.catalog_name}: {m.object_id} ({m.object_type})")
            
            if matches:
                lines.append(f"Catalog match found: {'; '.join(matches)}.")

        # Hypotheses
        if top_hypotheses:
            hyp_parts = []
            for name, prob in top_hypotheses:
                hyp_parts.append(f"{name} ({prob:.0%})")
            lines.append(
                f"Probabilistic classification suggests: {', '.join(hyp_parts)}."
            )

        # Reference distance
        lines.append(
            f"Nearest known population: {nearest_ref_class} "
            f"({nearest_ref_sigma:.1f}σ away)."
        )

        # Meta-categories
        if meta_categories:
            lines.append(
                f"Behavioral profile: {', '.join(meta_categories)}."
            )

        # Novelty warning
        if does_not_fit:
            lines.append(
                "⚠ This object does not fit existing astrophysical categories "
                f"(classification entropy = {entropy:.2f}). "
                "Further investigation recommended."
            )
        elif novelty_score > 3.0:
            lines.append(
                f"Notable: object lies {novelty_score:.1f}σ from nearest "
                "reference population, suggesting possible novel phenomenology."
            )

        return " ".join(lines)

    def build_result(
        self,
        object_id: str,
        anomaly_score: float,
        probabilities: Dict[str, float],
        top_hypotheses: List[Tuple[str, float]],
        comparison: ReferenceComparison,
        features: PhysicsFeatures,
        uncertainty: UncertaintyMetrics,
        meta_categories: List[str],
        catalog_match_info: Optional[Dict[str, Any]] = None,
    ) -> CategorizationResult:
        """
        Build a complete CategorizationResult for one object.

        Args:
            object_id: Object identifier
            anomaly_score: Overall anomaly score
            probabilities: Full probability dict
            top_hypotheses: Top-k hypotheses
            comparison: Reference comparison result
            features: Physics features
            uncertainty: Uncertainty metrics
            meta_categories: Meta-categories
            catalog_match_info: Cross-survey matches (SIMBAD/Gaia)

        Returns:
            CategorizationResult
        """
        # Generate discovery note
        note = self.generate_discovery_note(
            object_id=object_id,
            anomaly_score=anomaly_score,
            top_hypotheses=top_hypotheses,
            entropy=uncertainty.classification_entropy,
            novelty_score=uncertainty.novelty_score,
            nearest_ref_class=comparison.nearest_class,
            nearest_ref_sigma=comparison.nearest_sigma,
            meta_categories=meta_categories,
            does_not_fit=uncertainty.does_not_fit,
            catalog_match_info=catalog_match_info,
        )

        # Build flags
        flags = []
        if uncertainty.does_not_fit:
            flags.append('DOES_NOT_FIT_EXISTING_CATEGORIES')
        if uncertainty.novelty_score > 3.0:
            flags.append('HIGH_NOVELTY')
        if uncertainty.classification_entropy < 0.5:
            flags.append('LOW_ENTROPY')
        if meta_categories:
            flags.append('HAS_META_CATEGORIES')

        return CategorizationResult(
            object_id=object_id,
            anomaly_score=anomaly_score,
            top_hypotheses=top_hypotheses,
            all_probabilities=probabilities,
            entropy=uncertainty.classification_entropy,
            novelty_score=uncertainty.novelty_score,
            nearest_ref_class=comparison.nearest_class,
            nearest_ref_sigma=comparison.nearest_sigma,
            physics_features=features.to_dict(),
            meta_categories=meta_categories,
            explanation=uncertainty.explanation,
            discovery_note=note,
            flags=flags,
        )

    @staticmethod
    def export_results(
        results: List[CategorizationResult],
        output_dir: Path,
        base_name: str = 'categorization',
    ) -> Dict[str, Path]:
        """
        Export categorization results to files.

        Args:
            results: List of CategorizationResult
            output_dir: Output directory
            base_name: Base filename

        Returns:
            Dict of format to file path
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = {}

        # JSON export
        json_path = output_dir / f'{base_name}.json'
        data = {
            'n_objects': len(results),
            'results': [r.to_dict() for r in results],
        }
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, default=str)
        paths['json'] = json_path

        # CSV summary export
        csv_path = output_dir / f'{base_name}_summary.csv'
        try:
            import pandas as pd
            rows = []
            for r in results:
                row = {
                    'object_id': r.object_id,
                    'anomaly_score': r.anomaly_score,
                    'entropy': r.entropy,
                    'novelty_score': r.novelty_score,
                    'nearest_ref_class': r.nearest_ref_class,
                    'nearest_ref_sigma': r.nearest_ref_sigma,
                }
                # Add top 3 hypotheses as columns
                for i, (name, prob) in enumerate(r.top_hypotheses):
                    row[f'hypothesis_{i+1}'] = name
                    row[f'probability_{i+1}'] = prob
                # Add meta-categories
                row['meta_categories'] = '; '.join(r.meta_categories)
                row['flags'] = '; '.join(r.flags)
                rows.append(row)

            df = pd.DataFrame(rows)
            df.to_csv(csv_path, index=False)
            paths['csv'] = csv_path
        except ImportError:
            pass

        # Discovery notes text file
        notes_path = output_dir / f'{base_name}_notes.txt'
        with open(notes_path, 'w', encoding='utf-8') as f:
            f.write("AGX-PIPE-01 — Probabilistic Categorization Report\n")
            f.write("=" * 55 + "\n\n")
            for r in results:
                f.write(f"--- {r.object_id} ---\n")
                f.write(f"{r.discovery_note}\n\n")
                f.write("Probability distribution:\n")
                for name, prob in sorted(
                    r.all_probabilities.items(),
                    key=lambda x: x[1] if not np.isnan(x[1]) else -1,
                    reverse=True,
                ):
                    safe_prob = prob if np.isfinite(prob) else 0.0
                    bar = '█' * int(safe_prob * 30)
                    f.write(f"  {name:<28s} {safe_prob:.2%} {bar}\n")
                f.write("\n")
        paths['notes'] = notes_path

        return paths
