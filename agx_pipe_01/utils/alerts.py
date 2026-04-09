import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict
import numpy as np

@dataclass
class AstrophysicalAlert:
    """Standardized representation of an automated follow-up trigger."""
    alert_id: str
    timestamp_utc: str
    object_id: str
    ra: float
    dec: float
    predicted_category: str
    confidence: float
    trigger_reason: str
    metadata: Dict[str, Any]

class AlertGenerator:
    """
    Generates structured JSON alerts (VOEvent-lite) for high-confidence anomalies
    or specific transient categories for automated follow-up by robotic telescopes.
    """
    
    def __init__(self, output_dir: Path, target_categories: List[str], confidence_threshold: float = 0.90):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.target_categories = target_categories
        self.confidence_threshold = confidence_threshold

    def evaluate_and_trigger(
        self,
        object_id: str,
        ra: float,
        dec: float,
        predicted_category: str,
        confidence: float,
        anomaly_score: float,
        physics_features: Dict[str, Any]
    ) -> Optional[AstrophysicalAlert]:
        """
        Evaluate if an object meets the criteria for a follow-up alert.
        If it does, generate and save the alert.
        """
        trigger = False
        trigger_reason = ""

        # Trigger on extreme anomalies
        if anomaly_score >= 0.95:
            trigger = True
            trigger_reason = f"Extreme Anomaly Score: {anomaly_score:.3f}"
        
        # Trigger on specifically requested high-confidence categories (e.g. Transients)
        elif predicted_category in self.target_categories and confidence >= self.confidence_threshold:
            trigger = True
            trigger_reason = f"High-confidence {predicted_category} target: {confidence:.3f}"

        if not trigger:
            return None

        # Clean physics features for JSON serialization
        clean_features = {}
        for k, v in physics_features.items():
            if isinstance(v, (np.integer, np.floating)) and not np.isnan(v):
                clean_features[k] = float(v)
            elif isinstance(v, (int, float, str, bool)):
                clean_features[k] = v

        alert = AstrophysicalAlert(
            alert_id=f"AGX-PIPE-{datetime.utcnow().strftime('%Y%m%d%H%M%S')}-{object_id}",
            timestamp_utc=datetime.utcnow().isoformat(),
            object_id=object_id,
            ra=ra,
            dec=dec,
            predicted_category=predicted_category,
            confidence=confidence,
            trigger_reason=trigger_reason,
            metadata={
                "anomaly_score": anomaly_score,
                "physics_features": clean_features
            }
        )
        
        self.export_json(alert)
        return alert

    def export_json(self, alert: AstrophysicalAlert) -> str:
        """Export the alert to a JSON file."""
        file_path = self.output_dir / f"{alert.alert_id}.json"
        with open(file_path, 'w') as f:
            json.dump(asdict(alert), f, indent=4)
        logging.info(f"Generated automated follow-up alert: {file_path.name} ({alert.trigger_reason})")
        return str(file_path)
