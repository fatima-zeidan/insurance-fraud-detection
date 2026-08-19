# Cost-Sensitive Learning for Insurance Fraud Detection

Built by [Fatima Zeidan](https://github.com/fatima-zeidan), with Leen ElSakka.

## Overview
A machine learning system for detecting insurance fraud on a real-world claims 
dataset (15,420 records, ~6% fraud rate) — where the real challenge isn't just 
accuracy, but making models that actually catch fraud without drowning in false 
alarms. We benchmark 5 algorithms and show that cost-sensitive Logistic Regression 
cuts operational cost by 26.4% while catching 86% of fraud cases, versus 
near-zero recall for standard baselines.

## Live Demo
🛡️ [Fraud Detection App](https://fraudgit-uckx2kjzatv6ax8bbczvam.streamlit.app/)

## Key Results
| Model | Fraud Recall | Cost |
|---|---|---|
| Logistic Regression (baseline) | 0.000 | 1,851 |
| Gradient Boosting (baseline) | 0.032 | 1,790 |
| Weighted LR (cost-sensitive) | 0.860 | 1,318 |
| Weighted RF (cost-sensitive) | 0.860 | 1,232 |

Full methodology, evaluation, and SHAP explainability analysis in [`report.pdf`](./report.pdf).

## Repo Contents
- `ml-fraud-final.ipynb` — full pipeline: EDA, modeling, cost-sensitive tuning, evaluation
- `app.py` — Streamlit app serving the trained model
- `report.pdf` — full write-up with methodology and results
- `model.pkl`, `scaler.pkl`, `features.pkl`, `threshold.pkl` — trained model artifacts
- `fraud_oracle.csv` — dataset
- `requirements.txt` — dependencies
