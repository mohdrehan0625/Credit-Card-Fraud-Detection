import numpy as np
from sklearn.preprocessing import RobustScaler
from src.preprocessing import SCALE_COLS, build_fraud_pipeline, split_data


def test_train_test_split_zero_overlap(synthetic_fraud_df):
    X_train, X_test, y_train, y_test = split_data(synthetic_fraud_df, test_size=0.2, random_state=42)
    overlap = set(X_train.index).intersection(set(X_test.index))
    assert len(overlap) == 0
    assert len(X_train) + len(X_test) == len(synthetic_fraud_df)


def test_smote_mutates_train_only_and_preserves_test(synthetic_fraud_df):
    X_train, X_test, y_train, y_test = split_data(synthetic_fraud_df, test_size=0.2, random_state=42)
    original_test_counts = y_test.value_counts().to_dict()

    pipeline = build_fraud_pipeline(random_state=42, k_neighbors=3)
    X_res, y_res = pipeline.named_steps["smote"].fit_resample(X_train, y_train)

    # SMOTE balances training classes to equal counts
    assert (y_res == 0).sum() == (y_res == 1).sum()
    assert len(X_res) > len(X_train)

    # Full fit + predict never alters test labels or length
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    assert len(preds) == len(X_test)
    assert y_test.value_counts().to_dict() == original_test_counts


def test_scaler_fits_on_train_only(synthetic_fraud_df):
    X_train, X_test, y_train, y_test = split_data(synthetic_fraud_df, test_size=0.2, random_state=42)
    pipeline = build_fraud_pipeline(random_state=42, k_neighbors=3)
    pipeline.fit(X_train, y_train)

    fitted_scaler = pipeline.named_steps["scaler"].named_transformers_["robust"]
    expected_train_scaler = RobustScaler().fit(X_train[SCALE_COLS])
    full_data_scaler = RobustScaler().fit(synthetic_fraud_df[SCALE_COLS])

    assert np.allclose(fitted_scaler.center_, expected_train_scaler.center_)
    assert np.allclose(fitted_scaler.scale_, expected_train_scaler.scale_)
    assert not np.allclose(fitted_scaler.center_, full_data_scaler.center_)