import os
import json
import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple, Optional
from pathlib import Path

# Try importing xgboost, fail gracefully if not installed
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    logging.warning("xgboost not installed. ML Classification will be disabled.")

class XGBoostCategorizer:
    """
    Supervised Machine Learning module for astrophysical categorization.
    Uses XGBoost to classify objects based on representations (embeddings)
    and physics features extracted from light curves.
    """
    
    # Meta categories mapping from known fine-grained SIMBAD types
    META_CATEGORIES = [
        "AGN-like",
        "Stellar Variable",
        "YSO-like",
        "Transient",
        "Eclipsing Binary",
        "Unknown"
    ]
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        confidence_threshold: float = 0.5,
        save_dir: Optional[str] = None
    ):
        """
        Initialize the ML Categorizer.
        
        Args:
            model_path: Path to pre-trained XGBoost model. If None, expects training later.
            confidence_threshold: Minimum probability to assign a category instead of 'Unknown'
            save_dir: Directory to save the model and label encoders
        """
        self.confidence_threshold = confidence_threshold
        self.save_dir = Path(save_dir) if save_dir else Path("models/")
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.model = None
        self.label_encoder = {i: cat for i, cat in enumerate(self.META_CATEGORIES)}
        self.label_decoder = {cat: i for i, cat in enumerate(self.META_CATEGORIES)}
        
        if model_path and os.path.exists(model_path):
            self.load(model_path)
            
    def _prepare_features(
        self,
        embeddings: np.ndarray,
        physics_features: List[Dict[str, float]],
        feature_names: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Combine embeddings and physics features into a unified DataFrame.
        """
        if embeddings is None or len(embeddings) == 0:
            return pd.DataFrame()
            
        # Convert physics features to dataframe
        phys_df = pd.DataFrame(physics_features)
        
        # Select specific numerical features if names provided, otherwise take all numeric
        if feature_names:
            available_cols = [c for c in feature_names if c in phys_df.columns]
            phys_df = phys_df[available_cols]
        else:
            phys_df = phys_df.select_dtypes(include=[np.number])
            
        # Create column names for embeddings
        emb_cols = [f"emb_{i}" for i in range(embeddings.shape[1])]
        emb_df = pd.DataFrame(embeddings, columns=emb_cols)
        
        # Combine
        combined_df = pd.concat([emb_df, phys_df], axis=1)
        
        return combined_df
        
    def train(
        self,
        embeddings: np.ndarray,
        physics_features: List[Dict[str, float]],
        labels: List[str],
        feature_names: Optional[List[str]] = None,
        hyperparams: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Train the XGBoost classifier from scratch.
        
        Args:
            embeddings: (N, D) representation array
            physics_features: List of N dictionaries mapping feature names to floats
            labels: List of N string labels matching META_CATEGORIES
            feature_names: Optional list of specific physics features to use
            hyperparams: Dict of XGBoost hyperparameters
        """
        if not XGBOOST_AVAILABLE:
            logging.error("Cannot train: xgboost is not installed.")
            return
            
        X = self._prepare_features(embeddings, physics_features, feature_names)
        
        # Map string labels to integer classes
        # Any label not in METACATEGORIES goes to 'Unknown'
        y = np.array([self.label_decoder.get(label, self.label_decoder["Unknown"]) for label in labels])
        
        default_params = {
            'objective': 'multi:softprob',
            'num_class': len(self.META_CATEGORIES),
            'eval_metric': 'mlogloss',
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 100,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'tree_method': 'hist',
        }
        
        if hyperparams:
            default_params.update(hyperparams)
            
        self.model = xgb.XGBClassifier(**default_params)
        self.model.fit(X, y)
        logging.info(f"Trained XGBoost model with {len(y)} samples and {X.shape[1]} features.")
        
    def predict_proba(
        self,
        embeddings: np.ndarray,
        physics_features: List[Dict[str, float]],
        feature_names: Optional[List[str]] = None
    ) -> List[Dict[str, float]]:
        """
        Predict probabilistic class assignments for each object.
        
        Args:
            embeddings: (N, D) array
            physics_features: List of N feature dictionaries
            feature_names: Optional list of features to retain
            
        Returns:
            List of N dictionaries mapping string category to probability
        """
        if not XGBOOST_AVAILABLE or self.model is None:
            # Fallback for uninitialized or missing dependency
            logging.warning("XGBoost model not available. Returning uniform probabilities.")
            n_samples = len(embeddings) if embeddings is not None else len(physics_features)
            uniform = {cat: 1.0 / len(self.META_CATEGORIES) for cat in self.META_CATEGORIES}
            return [uniform for _ in range(n_samples)]
            
        X = self._prepare_features(embeddings, physics_features, feature_names)
        
        if X.empty:
            return []
            
        # Get raw probabilities (N, num_classes)
        probas = self.model.predict_proba(X)
        
        results = []
        for i in range(len(probas)):
            prob_dict = {
                self.label_encoder[c]: float(probas[i, c])
                for c in range(len(self.META_CATEGORIES))
            }
            results.append(prob_dict)
            
        return results
        
    def predict(
        self,
        embeddings: np.ndarray,
        physics_features: List[Dict[str, float]],
        feature_names: Optional[List[str]] = None
    ) -> Tuple[List[str], np.ndarray]:
        """
        Predict the top category and confidence for each object.
        
        Returns:
            Tuple of (List of categories, array of confidences)
        """
        probas = self.predict_proba(embeddings, physics_features, feature_names)
        
        categories = []
        confidences = []
        
        for prob_dict in probas:
            # Find max prob
            top_cat = max(prob_dict, key=prob_dict.get)
            top_prob = prob_dict[top_cat]
            
            if top_prob < self.confidence_threshold:
                categories.append("Unknown")
            else:
                categories.append(top_cat)
                
            confidences.append(top_prob)
            
        return categories, np.array(confidences)
        
    def save(self, filepath: Optional[str] = None) -> None:
        """Save the XGBoost model to disk."""
        if self.model is None or not XGBOOST_AVAILABLE:
            return
            
        filepath = filepath or str(self.save_dir / "xgboost_categorizer.json")
        self.model.save_model(filepath)
        logging.info(f"Saved XGBoost model to {filepath}")
        
    def load(self, filepath: str) -> None:
        """Load a trained XGBoost model from disk."""
        if not XGBOOST_AVAILABLE:
            logging.error("Cannot load: xgboost is not installed.")
            return
            
        self.model = xgb.XGBClassifier()
        self.model.load_model(filepath)
        logging.info(f"Loaded XGBoost model from {filepath}")
