import numpy as np
from src.evaluate import compute_metrics, find_best_threshold
from src.model import load_artifact, save_artifact, train_model
from src.preprocessing import split_data


def test_reproducibility_with_fixed_seed(synthetic_fraud_df):
    X_tr1, X_te1, y_tr1, _ = split_data(synthetic_fraud_df, random_state=42)
    X_tr2, X_te2, y_tr2, _ = split_data(synthetic_fraud_df, random_state=42)

    assert X_tr1.equals(X_tr2)
    m1 = train_model(X_tr1, y_tr1, random_state=42)
    m2 = train_model(X_tr2, y_tr2, random_state=42)

    assert np.allclose(m1.predict_proba(X_te1), m2.predict_proba(X_te2))


def test_smoke_shape_and_probability_bounds(trained_pipeline):
    model, _, X_test, _, _ = trained_pipeline
    proba = model.predict_proba(X_test)

    assert proba.shape == (len(X_test), 2)
    assert np.all((proba >= 0.0) & (proba <= 1.0))
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_serialization_round_trip(trained_pipeline, tmp_path):
    model, _, X_test, _, _ = trained_pipeline
    artifact_path = save_artifact(model, tmp_path / "fraud_pipeline.joblib")
    reloaded = load_artifact(artifact_path)

    assert np.allclose(model.predict_proba(X_test), reloaded.predict_proba(X_test), atol=1e-6)


def test_imbalance_metrics_and_regression_gates(trained_pipeline):
    model, _, X_test, _, y_test = trained_pipeline
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = compute_metrics(y_test, y_proba, threshold=0.5)

    for key in ["pr_auc", "roc_auc", "f1", "precision", "recall", "mcc"]:
        assert key in metrics

    # Baseline regression gates
    assert metrics["pr_auc"] >= 0.85
    assert metrics["roc_auc"] >= 0.90
    assert metrics["recall"] >= 0.80
    assert metrics["mcc"] >= 0.70


def test_threshold_tuning_edge_cases(trained_pipeline):
    _, _, _, _, y_test = trained_pipeline
    y_arr = y_test.to_numpy()

    # Edge cases: all-zero and all-one probability predictions must not crash
    t_zero, f1_zero = find_best_threshold(y_arr, np.zeros_like(y_arr, dtype=float))
    t_one, f1_one = find_best_threshold(y_arr, np.ones_like(y_arr, dtype=float))

    assert 0.0 < t_zero < 1.0 and f1_zero == 0.0
    assert 0.0 < t_one < 1.0 and f1_one > 0.0