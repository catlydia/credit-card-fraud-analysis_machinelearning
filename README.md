
# 💳 Credit Card Fraud Detection Pipeline

An end-to-end machine learning pipeline built with Python, `scikit-learn`, `XGBoost`, and `CatBoost` to detect fraudulent credit card transactions on highly imbalanced financial data. This project demonstrates domain-driven feature engineering, leak-free preprocessing pipelines, cost-sensitive class imbalance handling, multi-model benchmarking, and production model serialization.

---

## 🎯 Project Overview

Credit card fraud datasets are heavily skewed toward genuine transactions, making standard accuracy metrics misleading. This project addresses severe class imbalance while engineering geospatial and temporal behavioral features to accurately flag fraudulent activity across four classification algorithms.

### Core Engineering Highlights:
* **Geospatial & Temporal Feature Engineering:** Calculated the physical distance (`dis_km`) between cardholders and merchants using the **Haversine formula**, derived cardholder `age` at transaction time, and extracted cyclical time features (`trans_hours`, `trans_day`, `trans_month`, `trans_weekday`).
* **Leak-Free `scikit-learn` Architecture:** Encapsulated median imputation, standard scaling, and one-hot encoding inside a `ColumnTransformer` and `Pipeline` to prevent data leakage across training, validation, and test splits.
* **Imbalanced Class Mitigation:** Applied stratified splitting (`stratify=y`) alongside cost-sensitive weighting (`class_weight="balanced"`, `scale_pos_weight`, and dynamic `class_weights`) to penalize missed fraud cases.
* **Comprehensive Benchmarking & Persistence:** Evaluated models using **PR-AUC**, **ROC-AUC**, **F1-Score**, **Recall**, and **Precision**, exporting benchmark metrics (`fraud_compare.csv`) and serialized model artifacts (`job_lib_fraud.pkl`, `fraud_catboost.cbm`).

---

## 📊 Model Comparison Results

All models were evaluated on the unseen test dataset (`fraudTest.csv`):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 99.34% | 3.26% | 2.47% | 0.028 | 0.589 | 0.010 |
| **Random Forest** | 97.55% | 10.71% | 72.82% | 0.187 | 0.938 | 0.518 |
| **XGBoost** | 99.17% | 30.83% | **93.10%** | 0.463 | 0.997 | 0.850 |
| **CatBoost (Winner)** | **99.75%** | **62.63%** | 85.17% | **0.722** | **0.997** | **0.866** |
