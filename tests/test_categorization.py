"""
Integration smoke test for the probabilistic categorization module.

Tests the categorization pipeline components independently to verify
they produce valid outputs without errors.
"""

import sys
import os
import numpy as np

# Fix for PermissionError in some Windows environments when creating SSL context
# This unsets SSLKEYLOGFILE which can cause issues with Avast/AVG or security proxies
if 'SSLKEYLOGFILE' in os.environ:
    del os.environ['SSLKEYLOGFILE']

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_physics_feature_extraction():
    """Test physics-aware feature extraction."""
    from agx_pipe_01.categorization.features import PhysicsFeatureExtractor, PhysicsFeatures

    extractor = PhysicsFeatureExtractor(use_astropy=False)

    # Create synthetic data: 20 objects, 16 epochs, 2 bands
    np.random.seed(42)
    n_objects = 20
    n_epochs = 16
    sequences = np.random.randn(n_objects, n_epochs, 2) * 0.5 + 15.0  # ~15 mag
    masks = np.ones((n_objects, n_epochs), dtype=bool)
    # mask out some epochs to test robustness
    masks[0, 12:] = False
    masks[5, :3] = False

    object_ids = [f"OBJ_{i:03d}" for i in range(n_objects)]
    coordinates = np.column_stack([
        np.random.uniform(0, 360, n_objects),
        np.random.uniform(-90, 90, n_objects),
    ])

    features = extractor.extract_all(
        sequences, masks, object_ids, coordinates
    )

    assert len(features) == n_objects, f"Expected {n_objects} features, got {len(features)}"

    for feat in features:
        assert isinstance(feat, PhysicsFeatures)
        vec = feat.to_vector()
        assert len(vec) == len(PhysicsFeatures.feature_names())
        assert not np.any(np.isnan(vec)), f"NaN in features for {feat.object_id}"
        d = feat.to_dict()
        assert 'w1_amplitude' in d

    print("  [PASS] Physics feature extraction")


def test_reference_populations():
    """Test latent-space reference comparison."""
    from agx_pipe_01.categorization.reference import ReferencePopulationManager

    np.random.seed(42)
    latent_dim = 20
    n_objects = 30
    embeddings = np.random.randn(n_objects, latent_dim)
    labels = np.array([0] * 10 + [1] * 10 + [-1] * 10)
    object_ids = [f"OBJ_{i:03d}" for i in range(n_objects)]

    manager = ReferencePopulationManager(latent_dim=latent_dim)
    manager.fit(embeddings, labels=labels)

    comparisons = manager.compute_distances(embeddings, object_ids)

    assert len(comparisons) == n_objects
    for comp in comparisons:
        assert comp.nearest_class != "", f"No nearest class for {comp.object_id}"
        assert comp.nearest_sigma >= 0, f"Negative sigma for {comp.object_id}"
        assert len(comp.distances) == len(manager.population_names)

    print("  [PASS] Reference population comparison")


def test_soft_classifier():
    """Test soft probabilistic classification."""
    from agx_pipe_01.categorization.features import PhysicsFeatureExtractor
    from agx_pipe_01.categorization.reference import ReferencePopulationManager
    from agx_pipe_01.categorization.classifier import (
        SoftProbabilisticClassifier,
        MetaCategoryAssigner,
        HYPOTHESIS_CATEGORIES,
    )

    np.random.seed(42)
    n_objects = 10
    latent_dim = 20

    # Create test data
    sequences = np.random.randn(n_objects, 16, 2) * 0.5 + 15.0
    masks = np.ones((n_objects, 16), dtype=bool)
    object_ids = [f"OBJ_{i:03d}" for i in range(n_objects)]
    embeddings = np.random.randn(n_objects, latent_dim)

    # Extract features
    extractor = PhysicsFeatureExtractor(use_astropy=False)
    features = extractor.extract_all(sequences, masks, object_ids)

    # Build references
    manager = ReferencePopulationManager(latent_dim=latent_dim)
    manager.fit(embeddings)
    comparisons = manager.compute_distances(embeddings, object_ids)

    # Classify
    classifier = SoftProbabilisticClassifier()
    probabilities = classifier.classify(features, comparisons)

    assert len(probabilities) == n_objects
    for probs in probabilities:
        total = sum(probs.values())
        assert abs(total - 1.0) < 1e-6, f"Probabilities sum to {total}, not 1.0"
        assert all(v >= 0 for v in probs.values()), "Negative probability found"

    # Top hypotheses
    top = classifier.get_top_hypotheses(probabilities[0], k=3)
    assert len(top) == 3
    assert top[0][1] >= top[1][1] >= top[2][1], "Not sorted by probability"

    # Meta-categories
    assigner = MetaCategoryAssigner()
    persistence = np.random.rand(n_objects)
    meta_cats = assigner.assign_all(features, persistence)
    assert len(meta_cats) == n_objects

    print("  [PASS] Soft probabilistic classification")


def test_uncertainty():
    """Test uncertainty estimation."""
    from agx_pipe_01.categorization.uncertainty import UncertaintyEstimator
    from agx_pipe_01.categorization.features import PhysicsFeatures
    from agx_pipe_01.categorization.reference import ReferenceComparison, ReferenceDistance

    estimator = UncertaintyEstimator(entropy_threshold=1.5)

    # Test case: uniform distribution (high entropy)
    probs_uniform = {
        'AGN-like': 0.2, 'Variable-star-like': 0.2,
        'Transient-like': 0.2, 'Extragalactic-irregular': 0.2,
        'Instrumental/artifact-like': 0.1, 'Unclassified': 0.1,
    }

    comparison = ReferenceComparison(
        object_id='TEST_001',
        distances=[
            ReferenceDistance('AGN-like', 3.0, 3.0, 5.0),
            ReferenceDistance('Variable-star-like', 4.0, 4.0, 6.0),
        ],
    )

    feat = PhysicsFeatures(object_id='TEST_001', w1_amplitude=0.5, w2_amplitude=0.3)

    metrics = estimator.compute(probs_uniform, comparison, feat, 'TEST_001')
    assert metrics.classification_entropy > 0, "Entropy should be positive"
    assert metrics.novelty_score >= 0, "Novelty should be non-negative"
    assert isinstance(metrics.explanation, dict), "Explanation should be a dict"

    # Test case: peaked distribution (low entropy)
    probs_peaked = {
        'AGN-like': 0.85, 'Variable-star-like': 0.05,
        'Transient-like': 0.05, 'Extragalactic-irregular': 0.02,
        'Instrumental/artifact-like': 0.02, 'Unclassified': 0.01,
    }
    metrics2 = estimator.compute(probs_peaked, comparison, feat, 'TEST_002')
    assert metrics2.classification_entropy < metrics.classification_entropy, \
        "Peaked distribution should have lower entropy"

    print("  [PASS] Uncertainty estimation")


def test_output_and_notes():
    """Test output formatting and discovery notes."""
    from agx_pipe_01.categorization.output import (
        CategorizationResult,
        CategorizationReportGenerator,
    )
    from agx_pipe_01.categorization.features import PhysicsFeatures
    from agx_pipe_01.categorization.reference import ReferenceComparison, ReferenceDistance
    from agx_pipe_01.categorization.uncertainty import UncertaintyMetrics

    reporter = CategorizationReportGenerator()

    feat = PhysicsFeatures(object_id='TEST_001', w1_amplitude=1.2)
    comparison = ReferenceComparison(
        object_id='TEST_001',
        distances=[ReferenceDistance('AGN-like', 2.3, 2.3, 4.0)],
    )
    uncertainty = UncertaintyMetrics(
        object_id='TEST_001',
        classification_entropy=1.2,
        novelty_score=2.3,
        explanation={'w1_amplitude': 0.4, 'w2_amplitude': 0.3},
        does_not_fit=False,
    )

    result = reporter.build_result(
        object_id='TEST_001',
        anomaly_score=0.85,
        probabilities={'AGN-like': 0.6, 'Transient-like': 0.3, 'Unclassified': 0.1},
        top_hypotheses=[('AGN-like', 0.6), ('Transient-like', 0.3), ('Unclassified', 0.1)],
        comparison=comparison,
        features=feat,
        uncertainty=uncertainty,
        meta_categories=['Persistent irregular variable'],
    )

    assert isinstance(result, CategorizationResult)
    assert result.object_id == 'TEST_001'
    assert result.anomaly_score == 0.85
    assert len(result.top_hypotheses) == 3
    assert result.discovery_note != ""
    assert 'AGN-like' in result.discovery_note

    d = result.to_dict()
    assert 'top_hypotheses' in d
    assert 'discovery_note' in d

    print("  [PASS] Output formatting and discovery notes")


def test_config():
    """Test config extensions."""
    from agx_pipe_01.config import PipelineConfig, CategorizationConfig

    config = PipelineConfig()
    assert hasattr(config, 'categorization')
    assert isinstance(config.categorization, CategorizationConfig)
    assert config.categorization.enabled is True
    assert config.categorization.top_k_hypotheses == 3

    print("  [PASS] Config extensions")


def test_candidate_extension():
    """Test candidate dataclass extensions."""
    from agx_pipe_01.utils.candidates import Candidate

    cand = Candidate(
        object_id='TEST_001',
        ra=180.0, dec=45.0,
        discovery_confidence=0.85,
        hdbscan_anomaly=0.7,
        iforest_anomaly=0.8,
        multi_survey_agreement=0.5,
        multi_epoch_persistence=0.6,
        catalog_novelty=0.9,
    )

    # New fields should have defaults
    assert cand.top_hypotheses == []
    assert cand.classification_entropy == 0.0
    assert cand.novelty_score == 0.0
    assert cand.nearest_ref_class == ""
    assert cand.meta_categories == []
    assert cand.discovery_note == ""

    # Set categorization fields
    cand.top_hypotheses = [('AGN-like', 0.6)]
    cand.classification_entropy = 1.2
    cand.novelty_score = 2.5

    d = cand.to_dict()
    assert 'top_hypotheses' in d
    assert d['top_hypotheses'][0]['category'] == 'AGN-like'

    print("  [PASS] Candidate dataclass extension")


if __name__ == '__main__':
    print("\n" + "=" * 55)
    print("AGX-PIPE-01  Categorization Module — Smoke Tests")
    print("=" * 55 + "\n")

    tests = [
        test_physics_feature_extraction,
        test_reference_populations,
        test_soft_classifier,
        test_uncertainty,
        test_output_and_notes,
        test_config,
        test_candidate_extension,
    ]

    passed = 0
    failed = 0

    for test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {test_fn.__name__}: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print(f"\n{'=' * 55}")
    print(f"Results: {passed} passed, {failed} failed")
    print(f"{'=' * 55}\n")

    sys.exit(0 if failed == 0 else 1)
