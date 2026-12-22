from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from src.preprocessing import FEATURE_COLS, build_fraud_pipeline, validate_dataframe


def train_model(X_train: pd.DataFrame, y_train: pd.Series, random_state: int = 42):
    minority_count = int((y_train == 1).sum())
    k_neighbors = min(5, max(1, minority_count - 1))
    pipeline = build_fraud_pipeline(random_state=random_state, k_neighbors=k_neighbors)
    pipeline.fit(X_train, y_train)
    return pipeline


def save_artifact(model, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_artifact(path: str | Path):
    return joblib.load(path)


def predict_batch(model, df: pd.DataFrame) -> np.ndarray:
    """Validate incoming inference payload and return fraud probabilities."""
    clean_df = validate_dataframe(df, require_target=False)
    return model.predict_proba(clean_df[FEATURE_COLS])[:, 1]