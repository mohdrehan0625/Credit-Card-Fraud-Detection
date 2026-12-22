import numpy as np
import pandas as pd
import pytest
from src.model import train_model
from src.preprocessing import FEATURE_COLS, TARGET_COL, split_data


@pytest.fixture
def synthetic_fraud_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n_legit, n_fraud = 900, 100

    legit_v = rng.normal(loc=0.0, scale=1.0, size=(n_legit, 28))
    fraud_v = rng.normal(loc=-2.5, scale=1.0, size=(n_fraud, 28))

    time_col = np.linspace(0, 172800, n_legit + n_fraud)
    amount_legit = rng.uniform(5.0, 200.0, size=n_legit)
    amount_fraud = rng.uniform(300.0, 1500.0, size=n_fraud)

    X_raw = np.column_stack([
        time_col,
        np.vstack([legit_v, fraud_v]),
        np.concatenate([amount_legit, amount_fraud]),
    ])
    y_raw = np.concatenate([np.zeros(n_legit, dtype=int), np.ones(n_fraud, dtype=int)])

    df = pd.DataFrame(X_raw, columns=FEATURE_COLS)
    df[TARGET_COL] = y_raw
    return df.sample(frac=1.0, random_state=42).reset_index(drop=True)


@pytest.fixture
def trained_pipeline(synthetic_fraud_df):
    X_train, X_test, y_train, y_test = split_data(synthetic_fraud_df, random_state=42)
    model = train_model(X_train, y_train, random_state=42)
    return model, X_train, X_test, y_train, y_test