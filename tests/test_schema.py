import pandas as pd
import numpy as np
import pytest
from src.preprocessing import TARGET_COL, validate_dataframe


def test_valid_schema_passes(synthetic_fraud_df):
    validated = validate_dataframe(synthetic_fraud_df)
    assert validated.shape == synthetic_fraud_df.shape


def test_missing_required_column_fails(synthetic_fraud_df):
    broken = synthetic_fraud_df.drop(columns=["Amount"])
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_dataframe(broken)


def test_wrong_dtype_fails(synthetic_fraud_df):
    broken = synthetic_fraud_df.copy()
    broken["Amount"] = broken["Amount"].astype(str)
    with pytest.raises(TypeError, match="must be numeric"):
        validate_dataframe(broken)


def test_nan_and_infinite_values_fail(synthetic_fraud_df):
    nan_df = synthetic_fraud_df.copy()
    nan_df.loc[0, "V1"] = np.nan
    with pytest.raises(ValueError, match="NaN or null"):
        validate_dataframe(nan_df)

    inf_df = synthetic_fraud_df.copy()
    inf_df.loc[0, "Amount"] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        validate_dataframe(inf_df)


def test_label_binary_and_minority_presence(synthetic_fraud_df):
    bad_label = synthetic_fraud_df.copy()
    bad_label.loc[0, TARGET_COL] = 2
    with pytest.raises(ValueError, match="binary"):
        validate_dataframe(bad_label)

    single_class = synthetic_fraud_df[synthetic_fraud_df[TARGET_COL] == 0].copy()
    with pytest.raises(ValueError, match="both majority"):
        validate_dataframe(single_class)


def test_duplicate_rows_fail(synthetic_fraud_df):
    dup_df = pd.concat([synthetic_fraud_df, synthetic_fraud_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate rows"):
        validate_dataframe(dup_df)