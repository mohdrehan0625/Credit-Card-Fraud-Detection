import numpy as np
import pandas as pd
import pytest
from src.model import predict_batch
from src.preprocessing import FEATURE_COLS


def test_boundary_inputs_and_single_row(trained_pipeline, synthetic_fraud_df):
    model, _, _, _, _ = trained_pipeline

    # Single-row batch inference with Amount = 0.0
    zero_row = synthetic_fraud_df[FEATURE_COLS].iloc[[0]].copy()
    zero_row["Amount"] = 0.0
    p_zero = predict_batch(model, zero_row)
    assert p_zero.shape == (1,)
    assert 0.0 <= p_zero[0] <= 1.0

    # Extreme transaction amount (Amount = 10,000,000)
    huge_row = zero_row.copy()
    huge_row["Amount"] = 1e7
    p_huge = predict_batch(model, huge_row)
    assert p_huge.shape == (1,)
    assert 0.0 <= p_huge[0] <= 1.0


def test_malformed_csv_payload_raises_clean_error(trained_pipeline):
    model, _, _, _, _ = trained_pipeline
    malformed_df = pd.DataFrame({"Amount": [120.5], "WrongCol": [1.0]})

    with pytest.raises(ValueError, match="Missing required columns"):
        predict_batch(model, malformed_df)


@pytest.mark.parametrize("batch_size", [1, 100, 1000])
def test_inference_latency_benchmark(benchmark, trained_pipeline, synthetic_fraud_df, batch_size):
    model, _, _, _, _ = trained_pipeline
    base = synthetic_fraud_df[FEATURE_COLS]
    # Replicate and perturb slightly so rows are unique for schema validation
    reps = int(np.ceil(batch_size / len(base)))
    batch = pd.concat([base] * reps, ignore_index=True).iloc[:batch_size].copy()
    batch["Time"] = np.arange(batch_size, dtype=float)

    probs = benchmark(predict_batch, model, batch)
    assert len(probs) == batch_size