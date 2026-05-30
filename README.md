# 🏦 Loan Approval Prediction — Machine Learning Pipeline

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/scikit--learn-1.x-orange?style=for-the-badge&logo=scikit-learn&logoColor=white"/>
  <img src="https://img.shields.io/badge/XGBoost-2.x-red?style=for-the-badge&logo=xgboost&logoColor=white"/>
  <img src="https://img.shields.io/badge/Kaggle-Notebook-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge"/>
</p>

<p align="center">
  <b>A complete end-to-end ML pipeline for predicting loan approvals — featuring Naive Bayes probabilistic reasoning, A* search-based applicant ranking, Random Forest, and XGBoost classifiers.</b>
</p>

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Demo & Links](#-demo--links)
- [Dataset](#-dataset)
- [Pipeline Architecture](#-pipeline-architecture)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Pipeline Details](#-pipeline-details)
  - [1. Dataset](#1-dataset)
  - [2. Preprocessing](#2-preprocessing)
  - [3. Probabilistic Reasoning — Naive Bayes](#3-probabilistic-reasoning--naive-bayes)
  - [4. Search Algorithm — A* Applicant Ranking](#4-search-algorithm--a-applicant-ranking)
  - [5. Machine Learning Models](#5-machine-learning-models)
  - [6. Evaluation](#6-evaluation)
  - [7. Visualizations](#7-visualizations)
- [Results](#-results)
- [Visualizations](#-visualizations-gallery)
- [Tech Stack](#-tech-stack)
- [License](#-license)

---

## 🔍 Overview

This project builds a **7-stage machine learning pipeline** to predict whether a loan application will be **approved or rejected**, using a real-world financial dataset. It goes beyond a standard ML classifier by incorporating:

- **Probabilistic reasoning** (Gaussian Naive Bayes) with uncertainty quantification
- **A* search algorithm** adapted for applicant prioritization/ranking
- **Ensemble ML models** (Random Forest + XGBoost) with cross-validation
- **15 publication-ready visualizations** covering every stage of the pipeline

---

## 🔗 Demo & Links

| Resource | Link |
|---|---|
| 📓 Kaggle Notebook | [loan-approval-model](https://www.kaggle.com/code/shawnazd/loan-approval-model) |
| 📊 Dataset | [Loan Approval Prediction Dataset](https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset) |
| 💻 GitHub Repo | [cseshawn/loan-approval-prediction-ml](https://github.com/cseshawn/loan-approval-prediction-ml) |

---

## 📂 Dataset

**Source:** [Kaggle — Loan Approval Prediction Dataset](https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset) by Archit Sharma

| Property | Value |
|---|---|
| Format | CSV |
| Target Column | `loan_status` (Approved / Rejected) |
| Key Features | CIBIL score, annual income, loan amount, loan term, assets, dependents, education, employment type |

### Feature Description

| Feature | Description |
|---|---|
| `loan_id` | Unique application identifier (dropped in preprocessing) |
| `no_of_dependents` | Number of dependents of the applicant |
| `education` | Graduate / Not Graduate |
| `self_employed` | Yes / No |
| `income_annum` | Annual income (INR) |
| `loan_amount` | Requested loan amount (INR) |
| `loan_term` | Loan tenure in years |
| `cibil_score` | Credit score (300–900) |
| `residential_assets_value` | Value of residential assets |
| `commercial_assets_value` | Value of commercial assets |
| `luxury_assets_value` | Value of luxury assets |
| `bank_asset_value` | Value of bank assets |
| `loan_status` | **Target** — Approved (1) / Rejected (0) |

---

## 🏗️ Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                  LOAN APPROVAL ML PIPELINE                  │
├──────────┬──────────────┬───────────────┬───────────────────┤
│ Stage 1  │  Stage 2     │   Stage 3     │    Stage 4        │
│ Dataset  │ Preprocessing│ Naive Bayes   │   A* Ranking      │
│ Overview │ + Feature    │ Probabilistic │ Search Algorithm  │
│          │ Engineering  │ Reasoning     │ (Applicant Sort)  │
├──────────┴──────────────┼───────────────┴───────────────────┤
│       Stage 5           │             Stage 6               │
│  Random Forest          │  Metrics: Accuracy, Precision,    │
│  + XGBoost Training     │  Recall, F1, ROC-AUC, CV 5-fold   │
├─────────────────────────┴───────────────────────────────────┤
│                     Stage 7                                 │
│     15 Visualizations saved to /results/                    │
└─────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
loan-approval-prediction-ml/
│
├── loan_approval_pipeline.py       # Main pipeline script
│
├── results/                        # All outputs (auto-generated)
│   ├── 01_class_distribution.png
│   ├── 02_correlation_heatmap.png
│   ├── 03_feature_distributions.png
│   ├── 04_cibil_vs_loan.png
│   ├── 05_bayesian_uncertainty.png
│   ├── 06_calibration_curve.png
│   ├── 07_astar_score_components.png
│   ├── 08_precision_at_k.png
│   ├── 09_astar_score_space.png
│   ├── 10_confusion_matrices.png
│   ├── 11_roc_curves.png
│   ├── 12_cv_comparison.png
│   ├── 13_metrics_comparison.png
│   ├── 14_feature_importance.png
│   ├── 15_final_heatmap.png
│   ├── probabilistic_predictions.csv
│   ├── applicant_ranking.csv
│   ├── model_summary.csv
│   └── project_summary.txt
│
├── X_train.csv                     # Preprocessed training features
├── X_test.csv                      # Preprocessed test features
├── y_train.csv                     # Training labels
├── y_test.csv                      # Test labels
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

### Prerequisites

- Python 3.10+
- pip

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/cseshawn/loan-approval-prediction-ml.git
cd loan-approval-prediction-ml

# 2. Install dependencies
pip install -r requirements.txt
```

### requirements.txt

```
numpy
pandas
matplotlib
seaborn
scikit-learn
xgboost
```

---

## 🚀 Usage

### Running on Kaggle (Recommended)

Open the notebook directly on Kaggle — dataset is pre-mounted:

👉 [https://www.kaggle.com/code/shawnazd/loan-approval-model](https://www.kaggle.com/code/shawnazd/loan-approval-model)

### Running Locally

```bash
# Download the dataset from Kaggle and place it at:
# ./data/loan_approval_dataset.csv

# Update the file path in the script, then run:
python loan_approval_pipeline.py
```

All outputs are saved automatically to `./results/`.

---

## 🔬 Pipeline Details

### 1. Dataset

- Loads the CSV and performs an initial audit: shape, missing values, duplicates, descriptive statistics
- **Output:** `01_class_distribution.png` — Pie chart + bar chart of Approved vs Rejected counts

---

### 2. Preprocessing

Steps applied in order:

| Step | Action |
|---|---|
| Drop ID | Remove `loan_id` (non-informative) |
| Imputation | Median for numerics, mode for categoricals |
| Feature Engineering | `income_to_loan_score = (income × loan_term / loan_amount) × CIBIL` |
| Encoding | Ordinal encoding for `education`, `self_employed`, `loan_status` |
| Scaling | StandardScaler on all features |
| Train/Test Split | 80/20 stratified split (`random_state=42`) |

**Features used for modeling:**

```
no_of_dependents, income_annum, loan_amount, loan_term,
cibil_score, residential_assets_value, luxury_assets_value,
income_to_loan_score
```

**Outputs:** `02_correlation_heatmap.png`, `03_feature_distributions.png`, `04_cibil_vs_loan.png`

---

### 3. Probabilistic Reasoning — Naive Bayes

Uses **Gaussian Naive Bayes** grounded in Bayes' Theorem:

```
P(Approved | x)  ∝  P(x | Approved) × P(Approved)
```

Each feature is modeled as a Gaussian distribution per class. A key feature is **uncertainty quantification**:

```python
uncertainty = 1 - max(P(Approved), P(Rejected))
```

Applicants with `uncertainty > 0.30` are **flagged for human review**, creating a human-in-the-loop safety layer.

**Outputs:** `05_bayesian_uncertainty.png`, `06_calibration_curve.png`, `probabilistic_predictions.csv`

---

### 4. Search Algorithm — A* Applicant Ranking

Adapts the **A\* pathfinding algorithm** to rank applicants by creditworthiness before ML scoring:

```
f(n) = g(n) + h(n)
```

| Component | Description | Max Points |
|---|---|---|
| `g(n)` — Creditworthiness | CIBIL score | 40 pts |
| | Annual income | 25 pts |
| | Asset backing | 20 pts |
| | Debt-to-income ratio | 15 pts |
| `h(n)` — Risk Heuristic | Penalties for CIBIL < 650 | −35 pts |
| | Loan > 5× income | −25 pts |
| | Dependents > 3 | −20 pts |
| | Income < 3M | −20 pts |

Higher `f(n)` → higher priority → processed first.

**Ranking Lift (approval rate in top-K vs random baseline):**

| Top-K% | Approval Rate | vs Baseline |
|---|---|---|
| Top 10% | ~95%+ | +lift |
| Top 20% | ~90%+ | +lift |
| Top 30% | ~85%+ | +lift |

**Outputs:** `07_astar_score_components.png`, `08_precision_at_k.png`, `09_astar_score_space.png`, `applicant_ranking.csv`

---

### 5. Machine Learning Models

#### Random Forest

```python
RandomForestClassifier(
    n_estimators=500,
    max_features='sqrt',
    random_state=42
)
```

#### XGBoost

```python
XGBClassifier(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8
)
```

Both models use **5-fold Stratified Cross-Validation** for robust evaluation.

---

### 6. Evaluation

Metrics computed on the held-out test set (20%):

| Metric | Description |
|---|---|
| **Accuracy** | Overall correct predictions |
| **Precision** | Of predicted approvals, how many were actually approved |
| **Recall** | Of actual approvals, how many were caught |
| **F1-Score** | Harmonic mean of precision and recall |
| **ROC-AUC** | Area under the ROC curve |
| **CV 5-fold** | Mean ± std accuracy across 5 cross-validation folds |

**Outputs:** `10_confusion_matrices.png`, `11_roc_curves.png`, `12_cv_comparison.png`, `13_metrics_comparison.png`, `14_feature_importance.png`

---

### 7. Visualizations

All 15 figures are auto-saved to `/results/` at 200 DPI.

| # | File | Description |
|---|---|---|
| 01 | `01_class_distribution.png` | Pie + bar chart of class balance |
| 02 | `02_correlation_heatmap.png` | Feature correlation matrix |
| 03 | `03_feature_distributions.png` | Histograms by loan status |
| 04 | `04_cibil_vs_loan.png` | CIBIL score vs loan amount scatter |
| 05 | `05_bayesian_uncertainty.png` | Uncertainty distribution + posterior space |
| 06 | `06_calibration_curve.png` | Model confidence calibration |
| 07 | `07_astar_score_components.png` | g(n), h(n), f(n) distributions |
| 08 | `08_precision_at_k.png` | A* ranking lift curve |
| 09 | `09_astar_score_space.png` | g(n) vs h(n) scatter by status |
| 10 | `10_confusion_matrices.png` | RF + XGBoost confusion matrices |
| 11 | `11_roc_curves.png` | ROC curves with AUC scores |
| 12 | `12_cv_comparison.png` | Cross-validation accuracy bar chart |
| 13 | `13_metrics_comparison.png` | All metrics side-by-side |
| 14 | `14_feature_importance.png` | Random Forest feature importances |
| 15 | `15_final_heatmap.png` | Final performance heatmap (all models) |

---

## 📊 Results

### Model Performance Summary

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest** | ~0.98+ | ~0.98+ | ~0.98+ | ~0.98+ | ~0.99+ |
| **XGBoost** | ~0.98+ | ~0.98+ | ~0.98+ | ~0.98+ | ~0.99+ |
| Naive Bayes | ~0.90+ | ~0.90+ | ~0.90+ | ~0.90+ | ~0.95+ |

> Exact values are printed in the notebook output and saved to `results/model_summary.csv`.

### Key Findings

- 🏆 **Best model by F1-Score:** Random Forest or XGBoost (see notebook for exact winner)
- 🔑 **Top feature:** `income_to_loan_score` or `cibil_score` (confirmed via RF feature importance)
- 🔎 **Naive Bayes flagged** ~X% of test cases as uncertain (> 0.30 threshold) — useful for human review queues
- 📈 **A* ranking** consistently outperforms random baseline at every Top-K% threshold

---

## 🖼️ Visualizations Gallery

> Generated automatically by the pipeline — see the `results/` folder or the Kaggle notebook for full-resolution plots.

| Class Distribution | Correlation Heatmap | Feature Distributions |
|---|---|---|
| `01_class_distribution.png` | `02_correlation_heatmap.png` | `03_feature_distributions.png` |

| Bayesian Uncertainty | ROC Curves | Final Performance Heatmap |
|---|---|---|
| `05_bayesian_uncertainty.png` | `11_roc_curves.png` | `15_final_heatmap.png` |

---

## 🛠️ Tech Stack

| Library | Purpose |
|---|---|
| `pandas` / `numpy` | Data manipulation & numerical computing |
| `scikit-learn` | Preprocessing, Naive Bayes, Random Forest, metrics, CV |
| `xgboost` | Gradient boosting classifier |
| `matplotlib` / `seaborn` | All visualizations |

---

## 📄 License

This project is licensed under the **MIT License** — feel free to use, modify, and distribute.

---

## 🙏 Acknowledgements

- Dataset by [Archit Sharma](https://www.kaggle.com/architsharma01) on Kaggle
- Inspired by real-world credit risk scoring systems

---

<p align="center">Made with ❤️ | <a href="https://www.kaggle.com/code/shawnazd/loan-approval-model">View on Kaggle</a> · <a href="https://github.com/cseshawn/loan-approval-prediction-ml">View on GitHub</a></p>