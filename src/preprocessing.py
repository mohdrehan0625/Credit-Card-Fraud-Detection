import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

FEATURE_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET_COL = "Class"
SCALE_COLS = ["Time", "Amount"]


def validate_dataframe(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Validate schema, types, missing/infinite values, duplicates, and labels."""
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    required = FEATURE_COLS + ([TARGET_COL] if require_target else [])
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    subset = df[required].copy()

    for col in FEATURE_COLS:
        if not pd.api.types.is_numeric_dtype(subset[col]):
            raise TypeError(f"Column '{col}' must be numeric, got {subset[col].dtype}")

    if subset.isna().any().any():
        raise ValueError("Dataset contains NaN or null values.")

    if not np.isfinite(subset[FEATURE_COLS].to_numpy()).all():
        raise ValueError("Dataset contains infinite (-inf or inf) values.")

    if subset.duplicated().any():
        raise ValueError(f"Dataset contains {int(subset.duplicated().sum())} duplicate rows.")

    if require_target:
        unique_labels = set(subset[TARGET_COL].unique())
        if not unique_labels.issubset({0, 1}):
            raise ValueError(f"Target '{TARGET_COL}' must be binary {{0, 1}}, got {unique_labels}")
        if len(unique_labels) < 2:
            raise ValueError("Dataset must contain both majority (0) and minority (1) classes.")

    return subset


def split_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Stratified train/test split with zero row overlap."""
    clean_df = validate_dataframe(df, require_target=True)
    X = clean_df[FEATURE_COLS]
    y = clean_df[TARGET_COL].astype(int)
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def build_fraud_pipeline(random_state: int = 42, k_neighbors: int = 5) -> ImbPipeline:
    """Build an imblearn Pipeline so RobustScaler and SMOTE only fit on training folds."""
    preprocessor = ColumnTransformer(
        transformers=[("robust", RobustScaler(), SCALE_COLS)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    smote = SMOTE(random_state=random_state, k_neighbors=k_neighbors)
    clf = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=1,
    )
    return ImbPipeline(steps=[("scaler", preprocessor), ("smote", smote), ("model", clf)])