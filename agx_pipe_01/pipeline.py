"""
AGX-PIPE-01 v1.1 - Main Pipeline Orchestrator
==============================================
End-to-end astrophysical discovery pipeline.

Usage:
    python run_pipeline.py --config config.yaml --data data/
"""

import argparse
import time
import json
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from .config import PipelineConfig, DEFAULT_CONFIG
from .data.neowise import NEOWISEDataLoader
from .data.ztf import ZTFDataLoader
from .data.hubble import HubbleDataLoader
from .data.catalog_match import CatalogMatcher
from .surveys import MultiSurveyLoader
from .preprocessing import PreprocessingPipeline
from .representation import (
    NeowiseLSTMAutoencoder,
    HubbleLSTMAutoencoder,
    CombinedEmbedder,
    AutoencoderTrainer,
)
from .anomaly import EnsembleAnomalyDetector, AnomalyThresholdOptimizer
from .utils import CandidateRanker, LazyLoader, CandidateExporter, CandidateTable
from .utils.alerts import AlertGenerator
from .visualization import VisualizationPipeline
from .categorization import (
    PhysicsFeatureExtractor,
    ReferencePopulationManager,
    SoftProbabilisticClassifier,
    MetaCategoryAssigner,
    UncertaintyEstimator,
    CategorizationReportGenerator,
)
from .categorization.ml_classifier import XGBoostCategorizer, XGBOOST_AVAILABLE


class AGXPipeline:
    """
    Main pipeline orchestrator for AGX-PIPE-01 v1.1.
    
    Coordinates all pipeline stages:
    1. Data loading
    2. Preprocessing
    3. Representation learning
    4. Anomaly detection
    5. Probabilistic categorization
    6. Candidate prioritization
    7. Visualization
    """
    
    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        output_dir: Optional[Path] = None,
    ):
        """
        Initialize pipeline.
        
        Args:
            config: Pipeline configuration
            output_dir: Output directory
        """
        self.config = config or DEFAULT_CONFIG
        self.config.set_seed()
        
        self.output_dir = Path(output_dir) if output_dir else Path(self.config.output_dir)
        
        # New: Create timestamped subfolder if enabled
        if self.config.timestamp_outputs:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.output_dir = self.output_dir / f"run_{timestamp}"
            
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self._init_components()
        
        # Storage for intermediate results
        self._data = {}
        self._models = {}
        self._results = {}
        
    def _init_components(self):
        """Initialize all pipeline components."""
        # Data loaders
        self.neowise_loader = NEOWISEDataLoader(
            epochs_target=self.config.data.neowise_epochs,
            bands=self.config.data.neowise_bands,
            uncertainty_threshold=self.config.data.neowise_uncertainty_threshold,
            quality_flags=self.config.data.neowise_quality_flags,
        )
        
        self.ztf_loader = ZTFDataLoader(
            epochs_target=self.config.data.neowise_epochs,
            uncertainty_threshold=0.5,
        )
        
        self.hubble_loader = HubbleDataLoader(
            mast_token=self.config.mast_token,
            cache_dir=self.output_dir / 'hubble_cache',
            max_epochs=self.config.data.hubble_max_epochs,
            log_scale_flux=self.config.data.hubble_flux_log_scale,
        )
        
        self.survey_loader = MultiSurveyLoader(
            enable_gaia=self.config.data.enable_gaia,
            enable_panstarrs=self.config.data.enable_panstarrs,
            enable_2mass=self.config.data.enable_2mass,
            cache_dir=self.output_dir / 'survey_cache',
        )

        self.catalog_matcher = CatalogMatcher(
            match_radius_arcsec=self.config.catalog.match_radius_arcsec
        )
        
        # Preprocessing
        self.preprocessor = PreprocessingPipeline(
            neowise_epochs=self.config.data.neowise_epochs,
            hubble_epochs=self.config.data.hubble_max_epochs,
            uncertainty_threshold=self.config.data.neowise_uncertainty_threshold,
            quality_flags=self.config.data.neowise_quality_flags,
            normalize=self.config.preprocessing.normalize_neowise,
            log_scale_hubble=self.config.preprocessing.log_scale_hubble,
        )
        
        # Models
        self._init_models()
        
        # Anomaly detection
        self.anomaly_detector = EnsembleAnomalyDetector(
            hdbscan_min_cluster_size=self.config.anomaly.hdbscan_min_cluster_size,
            hdbscan_min_samples=self.config.anomaly.hdbscan_min_samples,
            iforest_n_estimators=self.config.anomaly.iforest_n_estimators,
            iforest_contamination=self.config.anomaly.iforest_contamination,
            weights=self.config.anomaly.weights,
        )
        
        # Candidate handling
        self.candidate_ranker = CandidateRanker(
            confidence_threshold=self.config.candidate.confidence_threshold,
            top_k=self.config.candidate.top_k_candidates,
        )
        
        self.lazy_loader = LazyLoader(
            hubble_loader=self.hubble_loader,
            gaia_loader=self.survey_loader.surveys.get('gaia'),
            panstarrs_loader=self.survey_loader.surveys.get('panstarrs'),
            tmass_loader=self.survey_loader.surveys.get('2mass'),
            lazy_threshold=self.config.candidate.lazy_load_threshold,
        )
        
        self.candidate_exporter = CandidateExporter(self.output_dir / 'candidates')
        
        # Alerts
        self.alert_generator = None
        if getattr(self.config, 'alert', None) and self.config.alert.enabled:
            self.alert_generator = AlertGenerator(
                output_dir=self.output_dir / 'alerts',
                target_categories=self.config.alert.target_categories,
                confidence_threshold=self.config.alert.confidence_threshold
            )
        
        # Categorization
        cat_cfg = self.config.categorization
        if cat_cfg.enabled:
            self.feature_extractor = PhysicsFeatureExtractor(
                use_astropy=cat_cfg.use_astropy,
            )
            self.reference_manager = ReferencePopulationManager(
                latent_dim=self.config.model.neowise_latent_dim,
                random_seed=cat_cfg.reference_seed,
            )
            self.soft_classifier = SoftProbabilisticClassifier(
                temperature=cat_cfg.softmax_temperature,
                feature_weight=cat_cfg.feature_weight,
                distance_weight=cat_cfg.distance_weight,
            )
            self.meta_assigner = MetaCategoryAssigner()
            self.uncertainty_estimator = UncertaintyEstimator(
                entropy_threshold=cat_cfg.unknown_entropy_threshold,
            )
            self.categorization_reporter = CategorizationReportGenerator()
            
            # Phase 4 ML Classifier
            self.ml_classifier = None
            if cat_cfg.enable_xgboost:
                self.ml_classifier = XGBoostCategorizer(
                    model_path=cat_cfg.xgboost_model_path,
                    confidence_threshold=cat_cfg.xgb_confidence_threshold,
                    save_dir=self.output_dir / 'models'
                )
        
        # Visualization
        self.visualizer = VisualizationPipeline(self.output_dir / 'figures')
        
    def _init_models(self):
        """Initialize neural network models."""
        device = self.config.model.device
        
        # NEOWISE autoencoder
        if getattr(self.config.model, 'model_type', 'lstm') == 'transformer':
            from .representation.transformer import TransformerAutoencoder
            self.neo_encoder = TransformerAutoencoder(
                input_dim=2,
                hidden_dim=self.config.model.transformer_hidden_dim,
                latent_dim=self.config.model.neowise_latent_dim,
                num_heads=self.config.model.transformer_num_heads,
                num_layers=self.config.model.transformer_num_layers,
                dropout=self.config.model.neowise_dropout,
            ).to(device)
        else:
            self.neo_encoder = NeowiseLSTMAutoencoder(
                # Match preprocessing output: W1, W2 magnitudes (2 features)
                input_dim=2,
                hidden_dim=self.config.model.neowise_hidden_dim,
                num_layers=self.config.model.neowise_num_layers,
                latent_dim=self.config.model.neowise_latent_dim,
                dropout=self.config.model.neowise_dropout,
                bidirectional=True
            ).to(device)
        
        # Hubble autoencoder
        self.hub_encoder = HubbleLSTMAutoencoder(
            input_dim=1,
            hidden_dim=self.config.model.hubble_hidden_dim,
            num_layers=self.config.model.hubble_num_layers,
            latent_dim=self.config.model.hubble_latent_dim,
            dropout=self.config.model.hubble_dropout,
        ).to(device)
        
        # Combined embedder
        self.combined_embedder = CombinedEmbedder(
            neowise_latent_dim=self.config.model.neowise_latent_dim,
            hubble_latent_dim=self.config.model.hubble_latent_dim,
            combined_dim=48,
            enable_contrastive=self.config.model.enable_contrastive,
            contrastive_temp=self.config.model.contrastive_temp,
        ).to(device)
        
    def run(
        self,
        neowise_data_path: Optional[Path] = None,
        neowise_df: Optional[pd.DataFrame] = None,
        ztf_df: Optional[pd.DataFrame] = None,
        known_catalog: Optional[set] = None,
        generate_figures: bool = True,
    ) -> CandidateTable:
        """
        Run the complete pipeline.
        
        Args:
            neowise_data_path: Path to NEOWISE data file
            neowise_df: Pre-loaded NEOWISE DataFrame
            known_catalog: Set of known object IDs
            generate_figures: Whether to generate figures
            
        Returns:
            Ranked candidate table
        """
        n_stages = 8 if self.config.categorization.enabled else 7
        start_time = time.time()
        print("=" * 60)
        print("AGX-PIPE-01 v1.1 - Astrophysical Discovery Pipeline")
        print("=" * 60)
        
        # Stage 1: Load NEOWISE & ZTF data
        print(f"\n[1/{n_stages}] Loading time-series data...")
        self._load_neowise(neowise_data_path, neowise_df)
        if ztf_df is not None and not ztf_df.empty:
            self._load_ztf(ztf_df)
            print(f"    Loaded {self.ztf_loader.n_objects} ZTF objects")
        
        # Stage 2: Preprocess
        print(f"\n[2/{n_stages}] Preprocessing data...")
        self._preprocess()
        
        # Stage 3: Train representation learning models
        print(f"\n[3/{n_stages}] Learning representations...")
        self._train_models()
        
        # Stage 4: Extract embeddings
        print(f"\n[4/{n_stages}] Extracting embeddings...")
        embeddings = self._extract_embeddings()
        
        # New Stage: Catalog cross-matching
        catalog_matches = None
        if self.config.catalog.use_simbad or self.config.catalog.use_gaia:
            print(f"\n[Catalog X-Match] Querying SIMBAD and Gaia DR3...")
            catalog_matches = self._match_catalogs()
            self._results['catalog_matches'] = catalog_matches

        # Stage 5: Anomaly detection
        print(f"\n[5/{n_stages}] Detecting anomalies...")
        anomaly_scores = self._detect_anomalies(embeddings, catalog_matches)
        
        # Stage 6: Probabilistic categorization
        stage = 6
        if self.config.categorization.enabled:
            print(f"\n[{stage}/{n_stages}] Probabilistic categorization...")
            self._categorize(embeddings, anomaly_scores)
            stage += 1
        
        # Stage 7: Rank candidates
        print(f"\n[{stage}/{n_stages}] Ranking candidates...")
        candidate_table = self._rank_candidates(anomaly_scores, embeddings)
        stage += 1
        
        # Lazy-load Hubble for top candidates (optional)
        if self.config.candidate.lazy_load_hubble:
            print("\n    Lazy-loading Hubble data for top candidates...")
            self._lazy_load_hubble(candidate_table)
        else:
            print("\n    Skipping Hubble lazy-loading (disabled in config).")
        
        # Export results
        print("\n    Exporting results...")
        self.candidate_exporter.export(candidate_table, 'candidates', ['csv', 'json'])
        self.candidate_exporter.export_summary(candidate_table)
        
        # Export categorization results
        if self.config.categorization.enabled and 'categorization' in self._results:
            cat_results = self._results['categorization']
            CategorizationReportGenerator.export_results(
                cat_results,
                self.output_dir / 'candidates',
            )
            print(f"    Categorization results exported.")
            
        # Generate automated alerts
        if getattr(self, 'alert_generator', None):
            print("\n    Evaluating candidates for automated follow-up alerts...")
            alerts_generated = 0
            for cand in candidate_table.candidates:
                cat_results = self._results.get('categorization', [])
                cat_by_id = {r.object_id: r for r in cat_results}
                cr = cat_by_id.get(cand.object_id)
                
                features_dict = {}
                if cr and cr.physics_features:
                    features_dict = cr.physics_features
                    
                alert = self.alert_generator.evaluate_and_trigger(
                    object_id=cand.object_id,
                    ra=cand.ra,
                    dec=cand.dec,
                    predicted_category=cand.top_hypotheses[0][0] if cand.top_hypotheses else "Unknown",
                    confidence=cand.top_hypotheses[0][1] if cand.top_hypotheses else 0.0,
                    anomaly_score=cand.discovery_confidence,
                    physics_features=features_dict
                )
                if alert:
                    alerts_generated += 1
            if alerts_generated > 0:
                print(f"    -> Successfully generated {alerts_generated} automated alert(s).")
        
        # Generate figures
        if generate_figures:
            print("\n    Generating figures...")
            self._generate_figures(candidate_table, embeddings, anomaly_scores)
        
        elapsed = time.time() - start_time
        print(f"\n{'=' * 60}")
        print(f"Pipeline completed in {elapsed:.2f} seconds")
        print(f"Output directory: {self.output_dir}")
        print(f"Candidates found: {len(candidate_table.candidates)}")
        print(f"{'=' * 60}")
        
        return candidate_table
    
    def _load_neowise(
        self,
        data_path: Optional[Path],
        df: Optional[pd.DataFrame],
    ):
        """Load NEOWISE data."""
        if df is not None:
            # Use provided DataFrame directly (e.g., synthetic demo data)
            self._data['neowise_df'] = df

            # Also sync into NEOWISEDataLoader so helper methods
            # like build_light_curves/get_coordinates work.
            self.neowise_loader._data = df
            self.neowise_loader._column_map = {
                'object_id': 'object_id',
                'mjd': 'mjd',
                'w1_mag': 'w1_mag',
                'w1_unc': 'w1_unc',
                'w2_mag': 'w2_mag',
                'w2_unc': 'w2_unc',
                'quality_flag': 'quality_flag',
                'ra': 'ra',
                'dec': 'dec',
                'frame_id': 'frame_id',
            }

            # Derive coordinates from the DataFrame columns
            coords = df[['object_id', 'ra', 'dec']].drop_duplicates(subset=['object_id'])
        elif data_path is not None:
            # Load from file using the NEOWISEDataLoader
            self.neowise_loader.load_from_file(data_path)
            self._data['neowise_df'] = self.neowise_loader._data
            coords = self.neowise_loader.get_coordinates()
        else:
            raise ValueError("Must provide either neowise_data_path or neowise_df")
        
        # Store coordinates and object IDs
        self._data['coordinates'] = coords[['ra', 'dec']].values
        self._data['object_ids'] = coords['object_id'].tolist()
        
        print(f"    Loaded {len(self._data['object_ids'])} NEOWISE objects")

    def _load_ztf(self, df: pd.DataFrame):
        """Load ZTF data."""
        self._data['ztf_df'] = df
        self.ztf_loader._data = df
        # Do not overwrite object_ids/coordinates since NEOWISE is primary
        # Just pre-build light curves so they are ready for categorization
        self._data['ztf_light_curves'] = self.ztf_loader.build_light_curves()
    
    def _preprocess(self):
        """Preprocess NEOWISE data."""
        df = self._data['neowise_df']
        
        sequences, masks, weights, object_ids, mjds = self.preprocessor.process_neowise(
            df,
            magnitude_cols=['w1_mag', 'w2_mag'],
            uncertainty_cols=['w1_unc', 'w2_unc'],
        )
        
        self._data['neowise_sequences'] = sequences
        self._data['neowise_masks'] = masks
        self._data['neowise_weights'] = weights
        self._data['neowise_object_ids'] = object_ids
        self._data['neowise_mjds'] = mjds
        
        print(f"    Processed {len(object_ids)} objects")
        print(f"    Sequence shape: {sequences.shape}")
    
    def _train_models(self):
        """Train autoencoder models."""
        device = self.config.model.device
        
        # Create data loader
        sequences = self._data['neowise_sequences']
        masks = self._data['neowise_masks']
        weights = self._data['neowise_weights']
        object_ids = self._data['neowise_object_ids']
        
        # Split for training/validation
        n_total = len(sequences)
        if n_total < 20:
            # For very small datasets, use all for training and a subset for validation
            # or just use 0.8/0.2 split if possible.
            n_train = max(1, int(0.8 * n_total))
            print(f"    [Warning] Small dataset detected ({n_total} samples). Using {n_train}/{n_total-n_train} split.")
        else:
            n_train = int(0.9 * n_total)
        
        indices = np.random.permutation(n_total)
        train_idx, val_idx = indices[:n_train], indices[n_train:]
        
        # Ensure val_idx is not empty for early stopping
        if len(val_idx) == 0:
            val_idx = indices[-1:]
            # If we only have one sample, use it for both train and val
            # otherwise remove it from train to keep them separate
            if n_total > 1:
                train_idx = indices[:-1]
            else:
                train_idx = indices
            
        # Create datasets
        from torch.utils.data import Subset, DataLoader
        
        from .preprocessing import MultiSurveyDataset
        dataset = MultiSurveyDataset(
            neowise_sequences=sequences,
            neowise_masks=masks,
            neowise_weights=weights,
            neowise_mjds=self._data.get('neowise_mjds'),
            object_ids=object_ids,
        )
        
        train_dataset = Subset(dataset, train_idx)
        val_dataset = Subset(dataset, val_idx)
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.model.batch_size,
            shuffle=True,
            num_workers=self.config.model.num_workers,
            pin_memory=self.config.model.pin_memory,
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.model.batch_size,
            shuffle=False,
            num_workers=self.config.model.num_workers,
            pin_memory=self.config.model.pin_memory,
        )
        
        # Train NEOWISE autoencoder
        print("    Training NEOWISE autoencoder...")
        neo_trainer = AutoencoderTrainer(
            self.neo_encoder,
            device=device,
            learning_rate=self.config.model.learning_rate,
            mixed_precision=self.config.model.mixed_precision,
            max_grad_norm=self.config.model.max_grad_norm,
        )
        
        neo_trainer.train_with_early_stopping(
            train_loader,
            val_loader,
            num_epochs=self.config.model.num_epochs,
            patience=self.config.model.early_stopping_patience,
            save_path=self.output_dir / 'neowise_autoencoder.pt',
        )
        
        self._models['neo_trainer'] = neo_trainer
        print(f"    Best validation loss: {neo_trainer._best_loss:.6f}")
    
    def _extract_embeddings(self) -> np.ndarray:
        """Extract embeddings from trained models."""
        sequences = self._data['neowise_sequences']
        masks = self._data['neowise_masks']
        object_ids = self._data['neowise_object_ids']
        
        mjds = self._data.get('neowise_mjds')
        
        from .preprocessing import MultiSurveyDataset
        from torch.utils.data import DataLoader
        
        # Create dataset
        dataset = MultiSurveyDataset(
            neowise_sequences=sequences,
            neowise_masks=masks,
            neowise_mjds=mjds,
            object_ids=object_ids,
        )
        
        loader = DataLoader(
            dataset,
            batch_size=self.config.model.batch_size,
            shuffle=False,
        )
        
        # Extract NEOWISE embeddings
        self.neo_encoder.eval()
        neo_embeddings = []
        
        with torch.no_grad():
            for batch in loader:
                neo = batch['neowise'].to(self.config.model.device)
                mask = batch['neowise_mask'].to(self.config.model.device)
                mjd = batch.get('neowise_mjd')
                if mjd is not None:
                    mjd = mjd.to(self.config.model.device)
                
                if self.neo_encoder.__class__.__name__ == 'TransformerAutoencoder':
                    latent, _ = self.neo_encoder(neo, mjds=mjd, mask=mask)
                else:
                    latent, _ = self.neo_encoder(neo, mask)
                neo_embeddings.append(latent.cpu().numpy())
        
        neo_embeddings = np.vstack(neo_embeddings)
    
        if np.isnan(neo_embeddings).any():
            print("    [Warning] NaNs detected in extracted embeddings! Model may have diverged.")
            print("    -> Filling NaNs with 0.0 to prevent downstream crashes.")
            neo_embeddings = np.nan_to_num(neo_embeddings, nan=0.0)
    
        # For now, use NEOWISE embeddings directly
        # In full implementation, would combine with Hubble embeddings
        self._data['embeddings'] = neo_embeddings
        self._data['embedding_object_ids'] = object_ids
        
        print(f"    Extracted embeddings: {neo_embeddings.shape}")
        
        return neo_embeddings
    
    def _match_catalogs(self) -> List[Dict[str, Any]]:
        """Run SIMBAD and Gaia DR3 cross-matching for all survey targets."""
        object_ids = self._data['embedding_object_ids']
        coords = self._data.get('coordinates', {}) # Should be RA, Dec dict
        
        # In this version, we assume metadata has RA/Dec
        metadata = self._data.get('metadata', [])
        
        match_results = []
        print(f"    Cross-matching {len(object_ids)} objects...")
        
        for i, obj_id in enumerate(object_ids):
            # Try to get RA/Dec from metadata
            ra, dec = None, None
            if i < len(metadata):
                m = metadata[i]
                ra = m.get('ra')
                dec = m.get('dec')
            
            if ra is not None and dec is not None:
                matches = self.catalog_matcher.match_all(ra, dec)
                match_results.append(matches)
                
                # Log matches
                found = [cat for cat, m in matches.items() if m.found]
                if found:
                    print(f"    [X-Match] {obj_id} found in: {', '.join(found)}")
            else:
                match_results.append({})
                
        return match_results

    def _detect_anomalies(
        self,
        embeddings: np.ndarray,
        catalog_matches: Optional[List[Dict[str, Any]]] = None,
    ) -> Any:
        """Run anomaly detection."""
        object_ids = self._data['embedding_object_ids']
        sequences = self._data['neowise_sequences']
        masks = self._data['neowise_masks']
        
        # Fit and predict
        self.anomaly_detector.fit(embeddings)
        
        scores = self.anomaly_detector.predict(
            embeddings=embeddings,
            object_ids=object_ids,
            neowise_sequences=sequences,
            neowise_masks=masks,
            catalog_matches=catalog_matches,
            penalty_factor=self.config.catalog.novelty_penalty,
        )
        
        self._results['anomaly_scores'] = scores
        
        # Get cluster info
        labels, probs = self.anomaly_detector.get_cluster_info()
        self._results['cluster_labels'] = labels
        self._results['cluster_probs'] = probs
        
        print(f"    HDBSCAN clusters found: {len(set(labels)) - (1 if -1 in labels else 0)}")
        print(f"    Noise points: {sum(labels == -1)}")
        
        # Guard against NaNs in scores if model diverged
        if np.isnan(scores.final_confidence).any():
            print("    [Warning] NaNs detected in anomaly scores. Filling with 0.0.")
            scores.final_confidence = np.nan_to_num(scores.final_confidence, nan=0.0)

        print(f"    Mean anomaly score: {scores.final_confidence.mean():.4f}")
        
        return scores
    
    def _categorize(
        self,
        embeddings: np.ndarray,
        anomaly_scores: Any,
    ):
        """Run probabilistic categorization on detected objects."""
        object_ids = self._data['embedding_object_ids']
        sequences = self._data['neowise_sequences']
        masks = self._data['neowise_masks']
        coordinates = self._data.get('coordinates')
        
        # Step 1: Extract physics-aware features
        print("    Extracting physics-aware features...")
        features_list = self.feature_extractor.extract_all(
            sequences=sequences,
            masks=masks,
            object_ids=object_ids,
            coordinates=coordinates,
            mjds=self._data.get('neowise_mjds'),
            ztf_light_curves=self._data.get('ztf_light_curves'),
        )
        
        # Step 2: Fit reference populations in latent space
        print("    Fitting reference populations...")
        cluster_labels = self._results.get('cluster_labels')
        self.reference_manager.fit(embeddings, labels=cluster_labels)
        
        # Step 3: Compute distances to reference populations
        comparisons = self.reference_manager.compute_distances(
            embeddings, object_ids
        )
        
        # Step 4: Classification
        print("    Computing hypotheses (Soft + ML)...")
        probabilities_list = self.soft_classifier.classify(
            features_list, comparisons
        )
        
        # Override with XGBoost if enabled and model is loaded
        ml_categories = None
        if getattr(self, 'ml_classifier', None) is not None and getattr(self.ml_classifier, 'model', None) is not None:
            ml_probas = self.ml_classifier.predict_proba(
                embeddings, 
                [f.__dict__ for f in features_list]
            )
            if ml_probas:
                # Replace heuristic probabilities with XGBoost probabilities
                print("    -> Overriding heuristics with XGBoost predictions")
                for i in range(len(probabilities_list)):
                    probabilities_list[i] = ml_probas[i]
                
                # Fetch explicit categories
                ml_categories, _ = self.ml_classifier.predict(
                    embeddings, 
                    [f.__dict__ for f in features_list]
                )
        
        # Step 5: Assign meta-categories
        persistence_scores = anomaly_scores.multi_epoch_persistence
        meta_cats = self.meta_assigner.assign_all(
            features_list, persistence_scores
        )
        
        # Step 6: Compute uncertainty metrics
        print("    Computing uncertainty metrics...")
        uncertainties = self.uncertainty_estimator.compute_all(
            probabilities_list, comparisons, features_list, object_ids
        )
        
        # Step 7: Build CategorizationResult per object
        top_k = self.config.categorization.top_k_hypotheses
        cat_results = []
        for i, oid in enumerate(object_ids):
            top_hyp = self.soft_classifier.get_top_hypotheses(
                probabilities_list[i], k=top_k
            )
            
            # Get catalog match info if available
            match_info = self._results['catalog_matches'][i] if 'catalog_matches' in self._results else None
            
            result = self.categorization_reporter.build_result(
                object_id=oid,
                anomaly_score=float(anomaly_scores.final_confidence[i]),
                probabilities=probabilities_list[i],
                top_hypotheses=top_hyp,
                comparison=comparisons[i],
                features=features_list[i],
                uncertainty=uncertainties[i],
                meta_categories=meta_cats[i],
                catalog_match_info=match_info,
            )
            cat_results.append(result)
        
        self._results['categorization'] = cat_results
        self._results['physics_features'] = features_list
        self._results['reference_comparisons'] = comparisons
        self._results['probabilities'] = probabilities_list
        if ml_categories:
            self._results['ml_categories'] = ml_categories
            
        # --- Active Learning Export ---
        cat_cfg = self.config.categorization
        if getattr(cat_cfg, 'export_training_data', False):
            export_dir = self.output_dir / "training_data"
            export_dir.mkdir(exist_ok=True, parents=True)
            
            export_records = []
            for i, oid in enumerate(object_ids):
                # Export if anomaly score is very high or category is Unknown
                if float(anomaly_scores.final_confidence[i]) > 0.8 or probabilities_list[i].get('Unknown', 0.0) > 0.6:
                    record = {
                        "object_id": oid,
                        "anomaly_score": float(anomaly_scores.final_confidence[i]),
                        "simbad_top_match": "None", # Would map from catalog_matches
                        "predicted_category": ml_categories[i] if ml_categories else "Unknown"
                    }
                    
                    # Add features
                    physics_dict = features_list[i].__dict__
                    for k, v in physics_dict.items():
                        if isinstance(v, float) and not np.isnan(v):
                            record[f"phys_{k}"] = v
                            
                    # Add embeddings
                    for j, emb_v in enumerate(embeddings[i]):
                        record[f"emb_{j}"] = float(emb_v)
                        
                    export_records.append(record)
                    
            if export_records:
                df_export = pd.DataFrame(export_records)
                export_path = export_dir / f"high_confidence_anomalies_{int(time.time())}.csv"
                df_export.to_csv(export_path, index=False)
                print(f"    [Active Learning] Exported {len(export_records)} unknown objects to {export_path.name}")
        
        # --- Diagnostics ---
        entropies = np.array([u.classification_entropy for u in uncertainties])
        novelties = np.array([u.novelty_score for u in uncertainties])
        n_novel = sum(1 for u in uncertainties if u.does_not_fit)
        
        print(f"    Categorized {len(cat_results)} objects")
        print(f"    Entropy  -> mean={entropies.mean():.3f}, std={entropies.std():.3f}, "
              f"min={entropies.min():.3f}, max={entropies.max():.3f}")
        print(f"    Novelty  -> mean={novelties.mean():.3f}, std={novelties.std():.3f}, "
              f"min={novelties.min():.3f}, max={novelties.max():.3f}")
        print(f"    Objects not fitting known categories: {n_novel}")
        if cat_results:
            top = cat_results[0]
            print(f"    Top object: {top.object_id} -> "
                  f"{top.top_hypotheses[0][0]} ({top.top_hypotheses[0][1]:.0%})")
    
    def _rank_candidates(
        self,
        anomaly_scores: Any,
        embeddings: np.ndarray,
    ) -> CandidateTable:
        """Rank and return candidates."""
        coordinates = self._data['coordinates']
        object_ids = self._data['object_ids']
        
        # Map embeddings back to original object IDs
        emb_ids = self._data['embedding_object_ids']
        id_to_idx = {oid: i for i, oid in enumerate(object_ids)}
        
        # Create coordinate array matching embeddings
        emb_coords = np.array([
            coordinates[id_to_idx[oid]] for oid in emb_ids
            if oid in id_to_idx
        ])
        
        # Rank candidates
        table = self.candidate_ranker.rank(
            anomaly_scores=anomaly_scores,
            coordinates=emb_coords,
            cluster_labels=self._results.get('cluster_labels'),
            cluster_probs=self._results.get('cluster_probs'),
        )
        
        # Enrich candidates with categorization results
        cat_results = self._results.get('categorization')
        if cat_results:
            cat_by_id = {r.object_id: r for r in cat_results}
            for cand in table.candidates:
                cr = cat_by_id.get(cand.object_id)
                if cr:
                    cand.top_hypotheses = cr.top_hypotheses
                    cand.classification_entropy = cr.entropy
                    cand.novelty_score = cr.novelty_score
                    cand.nearest_ref_class = cr.nearest_ref_class
                    cand.nearest_ref_sigma = cr.nearest_ref_sigma
                    cand.meta_categories = cr.meta_categories
                    cand.discovery_note = cr.discovery_note
                    # Merge categorization flags
                    cand.flags = list(set(cand.flags + cr.flags))
        
        self._results['candidate_table'] = table
        
        print(f"    Total candidates: {len(table.candidates)}")
        if table.candidates:
            top = table.candidates[0]
            print(f"    Top candidate: {top.object_id} "
                  f"(confidence: {top.discovery_confidence:.4f})")
            if top.top_hypotheses:
                print(f"    Top hypothesis: {top.top_hypotheses[0][0]} "
                      f"({top.top_hypotheses[0][1]:.0%})")
        
        return table
    
    def _lazy_load_hubble(self, candidate_table: CandidateTable):
        """Lazy-load Hubble data for top candidates."""
        self.lazy_loader.load_for_candidates(
            candidate_table.candidates,
        )
        
        summary = self.lazy_loader.get_summary()
        print(f"    Hubble data loaded for {summary['hubble']} candidates")
    
    def _generate_figures(
        self,
        candidate_table: CandidateTable,
        embeddings: np.ndarray,
        anomaly_scores: Any,
    ):
        """Generate all visualization figures."""
        coordinates = self._data['coordinates']
        
        # Prepare score components
        score_components = {
            'Discovery Confidence': anomaly_scores.final_confidence,
            'HDBSCAN Anomaly': anomaly_scores.hdbscan_anomaly,
            'Isolation Forest': anomaly_scores.iforest_anomaly,
            'Multi-Survey Agreement': anomaly_scores.multi_survey_agreement,
            'Epoch Persistence': anomaly_scores.multi_epoch_persistence,
            'Catalog Novelty': anomaly_scores.catalog_novelty,
        }

        # Build NEOWISE light curves for visualization
        neowise_lcs = self.neowise_loader.build_light_curves(
            self._data['neowise_df']
        )

        # Collect any lazily loaded Hubble light curves
        hubble_lcs = {}
        for cand in candidate_table.candidates:
            lc = self.lazy_loader.get_loaded_data(cand.object_id, 'hubble')
            if lc is not None:
                hubble_lcs[cand.object_id] = lc
        
        # Generate figures
        self.visualizer.generate_all_figures(
            candidates=candidate_table.candidates,
            embeddings=embeddings,
            anomaly_scores=anomaly_scores.final_confidence,
            coordinates=coordinates,
            score_components=score_components,
            neowise_data=neowise_lcs,
            hubble_data=hubble_lcs if hubble_lcs else None,
            categorization_results=self._results.get('categorization'),
            reference_manager=getattr(self, 'reference_manager', None),
        )
        
        print(f"    Figures saved to {self.output_dir / 'figures'}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='AGX-PIPE-01 v1.1 - Astrophysical Discovery Pipeline'
    )
    
    parser.add_argument(
        '--data', '-d',
        type=Path,
        help='Path to NEOWISE data file (CSV/Parquet)',
    )
    
    parser.add_argument(
        '--output', '-o',
        type=Path,
        default=Path('./outputs'),
        help='Output directory',
    )
    
    parser.add_argument(
        '--config', '-c',
        type=Path,
        help='Path to config file (optional)',
    )
    
    parser.add_argument(
        '--no-figures',
        action='store_true',
        help='Skip figure generation',
    )
    
    parser.add_argument(
        '--no-lazy-hubble',
        action='store_true',
        help='Disable lazy-loading of Hubble data for top candidates',
    )
    
    parser.add_argument(
        '--mast-token',
        type=str,
        help='MAST API token (optional)',
    )
    
    args = parser.parse_args()
    
    # Load config
    config = DEFAULT_CONFIG
    
    if args.config:
        # Could load from YAML/JSON here
        print(f"Loading config from {args.config}")
    
    if args.mast_token:
        config.mast_token = args.mast_token
    
    if args.no_lazy_hubble:
        config.candidate.lazy_load_hubble = False
    
    # Create and run pipeline
    pipeline = AGXPipeline(
        config=config,
        output_dir=args.output,
    )
    
    candidate_table = pipeline.run(
        neowise_data_path=args.data,
        generate_figures=not args.no_figures,
    )
    
    # Print summary
    print("\n" + "=" * 60)
    print("TOP 10 CANDIDATES")
    print("=" * 60)
    
    df = candidate_table.to_dataframe()
    for i, row in df.head(10).iterrows():
        print(f"\n#{row['rank']}: {row['object_id']}")
        print(f"    Confidence: {row['discovery_confidence']:.4f}")
        print(f"    RA/Dec: {row['ra']:.4f}, {row['dec']:.4f}")
        print(f"    Flags: {', '.join(row['flags'])}")


if __name__ == '__main__':
    main()
