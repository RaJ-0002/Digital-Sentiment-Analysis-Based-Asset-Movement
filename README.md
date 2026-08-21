
# Digital Sentiment Analysis-Based Asset Movement Prediction

![Northumbria University](https://img.shields.io/badge/Northumbria%20University-Newcastle-black)
![Degree](https://img.shields.io/badge/MSc-Big%20Data%20%26%20Data%20Science%20Technologies-blue)
![Python](https://img.shields.io/badge/Python-3.8%2B-brightgreen)
![PySpark](https://img.shields.io/badge/PySpark-Supported-orange)
![License](https://img.shields.io/badge/License-Academic-lightgrey)

This repository contains the official codebase and experimental setup for the MSc dissertation titled **"Digital Sentiment Analysis-Based Asset Movement Prediction"** submitted to the Department of Computer and Information Sciences at Northumbria University.

## 📌 Project Overview

Traditional financial market forecasting heavily relies on historical price trends and technical indicators. This project investigates whether incorporating large-scale, real-time global news sentiment from the **GDELT Global Knowledge Graph (GKG 2.1)** improves the prediction accuracy of short-term stock index returns (specifically the **S&P 500**).

The system pipeline aggregates 15-minute global news sentiment into daily sentiment indicators, engineered with time-lagged structures and volume-weighted features, and evaluates machine learning frameworks against price-only baselines.

---

## 🔑 Key Features & Findings

* **GDELT GKG 2.1 Data Ingestion:** Processed multi-year news sentiment data aggregated daily with tone, optimism, volume, and actor metrics.
* **Feature Engineering:** 
  * Volume-adjusted **Compound Sentiment Score**: $\text{Tone} \times \log(1 + \log(1 + \text{Volume}))$
  * Cyclic Day-of-Week encoding ($\sin/\cos$)
  * 1-day, 2-day, and 3-day sentiment lag structures
* **Comparative Modelling:** Built and evaluated Decision Trees, Random Forests, Gradient Boosted Trees (GBT), and Linear Regression models using PySpark ML / Python.
* **Core Result:** Non-linear tree-based models significantly outperformed linear regression. While GDELT sentiment features provide valuable contextual signals for risk monitoring, prior closing prices retain the primary predictive weight for next-day return direction.

---

## 📊 Model Performance Summary

Evaluated on out-of-sample test data (2023–2025; 738 observations) using a temporal split to prevent look-ahead bias:

| Model | Target Data Source | RMSE | MAE | R² Score |
| :--- | :--- | :--- | :--- | :--- |
| **Decision Tree** | Price + GDELT Sentiment | **0.009725** | **0.006152** | **0.231139** |
| **Random Forest** | Price + GDELT Sentiment | 0.010787 | 0.006482 | 0.053909 |
| **Gradient Boosted Trees** | Price + GDELT Sentiment | 0.010828 | 0.007130 | 0.046865 |
| **Linear Regression** | Price + GDELT Sentiment | 0.015752 | 0.012415 | -1.017174 |

---

## 📁 Repository Structure

```text
├── data/
│   ├── raw/                 # Placeholder for raw GDELT and YFinance files
│   └── processed/           # Filtered, aggregated, and merged daily dataset
├── notebooks/
│   ├── 01_gdelt_preprocessing.ipynb     # Filtering, daily aggregation & cleaning
│   ├── 02_yfinance_and_merge.ipynb     # Price data extraction & temporal alignment
│   ├── 03_feature_engineering.ipynb   # Compound scores, lags, & cyclic encoding
│   └── 04_model_training_eval.ipynb   # ML pipelines & evaluation metrics
├── src/
│   ├── data_loader.py       # Functions to ingest Parquet/CSV data
│   ├── features.py          # Feature transformation modules
│   └── models.py            # Model training pipelines (PySpark / Scikit-Learn)
├── README.md                # Project documentation
├── requirements.txt         # Project dependencies
└── LICENSE                  # License information
