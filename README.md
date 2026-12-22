# 💳 Credit Card Fraud Detection System

An end-to-end machine learning system designed to detect fraudulent credit card transactions from highly skewed tabular data using unsupervised anomaly detection, supervised gradient boosting, and an interactive Streamlit dashboard.

---

## 📌 Project Overview

Credit card fraud represents significant annual losses across global banking networks. Detecting fraudulent events is uniquely challenging because legitimate transactions vastly outnumber fraudulent ones. 

This project explores the Kaggle Credit Card Fraud dataset (284,807 transactions with only 492 fraud cases, representing a severe 0.17% class imbalance). The repository covers the full pipeline:
1. **Data Preprocessing & Balancing**: Outlier-resilient scaling (`RobustScaler`) and synthetic minority sampling (`SMOTE`).
2. **Unsupervised Anomaly Detection**: Evaluation of baseline models (`Isolation Forest` and `Local Outlier Factor`).
3. **Supervised Classification**: Training an optimized `XGBoost` classifier evaluated on Area Under the ROC Curve (AUC-ROC) and confusion matrices.
4. **Web Dashboard**: An interactive application built with `Streamlit` for real-time transaction scoring.

---

## 🛠️ Tech Stack & Dependencies

* **Language**: Python 3.10+
* **Data Manipulation & Analysis**: Pandas, NumPy
* **Machine Learning**: Scikit-Learn, XGBoost, Imbalanced-Learn
* **Data Visualization**: Matplotlib, Seaborn
* **Model Deployment & UI**: Streamlit

---

## 📊 Dataset Description

The dataset consists of credit card transactions made by European cardholders in September 2013:
* **Total Transactions**: 284,807
* **Fraudulent Transactions**: 492 (0.172%)
* **Legitimate Transactions**: 284,315 (99.828%)
* **Features**:
  * `Time`: Seconds elapsed between this transaction and the first transaction in the dataset.
  * `Amount`: Transaction amount.
  * `V1 - V28`: 28 numerical principal components obtained via Principal Component Analysis (PCA) for confidentiality.
  * `Class`: Target variable (1 for fraud, 0 for legitimate).

---

## 📂 Repository Structure

```
Credit-Card-Fraud-Detection/
├── .github/
│   └── workflows/
│       └── ci.yml                       # Automated GitHub Actions CI workflow
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                 # Schema validation, RobustScaler, stratified split, imblearn Pipeline
│   ├── model.py                         # XGBClassifier training, joblib serialization, batch inference
│   └── evaluate.py                      # PR-AUC, ROC-AUC, F1, MCC, and safe threshold tuning
├── tests/
│   ├── conftest.py                      # 1,000-row synthetic imbalanced dataset & trained model fixtures
│   ├── test_schema.py                   # Data & schema validation tests (6 tests)
│   ├── test_leakage.py                  # Split isolation, SMOTE & RobustScaler fit-boundary tests (3 tests)
│   ├── test_model.py                    # Determinism, probability bounds, serialization & metric gates (5 tests)
│   └── test_inference.py                # Boundary inputs, malformed CSV error handling & latency benchmarks (5 tests)
├── 01_Data_Preprocessing.ipynb          # Scaling, distribution analysis, and SMOTE balancing notebook
├── 02_Anomaly_Detection.ipynb           # Isolation Forest & Local Outlier Factor (LOF) notebook
├── 03_XGBoost_Classifier.ipynb          # Supervised XGBoost training, ROC-AUC & Confusion Matrix notebook
├── app.py                               # Interactive Streamlit real-time transaction scoring dashboard
├── benchmark.json                       # Saved pytest-benchmark latency metrics (batch sizes 1, 100, 1000)
├── requirements.txt                     # Python dependencies (including pytest & pytest-benchmark)
└── README.md                            # Project documentation, metrics, and CI test summary
```

## 🧪 Automated Testing & Latency Benchmarks

This repository includes an automated 19-test `pytest` and `pytest-benchmark` suite validating data schema integrity, leakage prevention (`RobustScaler` and `SMOTE` train-only isolation), deterministic reproducibility, imbalance-aware metric gates, and scoring latency:

* **Test Suite:** 19/19 passed via GitHub Actions CI
* **Inference Latency (`pytest-benchmark`):**
  * **Single Transaction (Batch = 1):** ~14.04 ms median (70.64 ops/sec)
  * **Medium Batch (Batch = 100):** ~14.17 ms median (67.20 ops/sec)
  * **Large Batch (Batch = 1,000):** ~16.88 ms median (58.79 ops/sec)

```bash
# Run the test suite locally
PYTHONPATH=. pytest -v
