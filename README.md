# Loan Approval Prediction

A machine learning project that predicts whether a loan application will be approved or rejected using Naive Bayes, A* search ranking, Random Forest, and XGBoost.

**[Kaggle Notebook](https://www.kaggle.com/code/shawnazd/loan-approval-model) · [Dataset](https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset)**

---

## Pipeline

| Stage | What happens |
|---|---|
| 1. Dataset | Load and explore the data (shape, missing values, class balance) |
| 2. Preprocessing | Drop ID, impute nulls, engineer `income_to_loan_score`, encode, scale, 80/20 split |
| 3. Naive Bayes | Probabilistic predictions using Bayes' theorem — cases with uncertainty > 0.30 flagged for human review |
| 4. A\* Ranking | Rank applicants by `f(n) = g(n) + h(n)` where g = creditworthiness score, h = risk penalty heuristic |
| 5. ML Models | Random Forest (500 trees) + XGBoost (500 estimators, lr=0.05) |
| 6. Evaluation | Accuracy, Precision, Recall, F1, ROC-AUC, 5-fold cross-validation |
| 7. Visualizations | 15 charts auto-saved to `/results/` |

---

## Dataset

[Loan Approval Prediction Dataset](https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset) by Archit Sharma on Kaggle.

Key features: `cibil_score`, `income_annum`, `loan_amount`, `loan_term`, `no_of_dependents`, `residential_assets_value`, `luxury_assets_value`, `education`, `self_employed`  
Target: `loan_status` — Approved (1) / Rejected (0)

---

## Preprocessing

- Dropped `loan_id` (non-informative)
- Imputed missing values — median for numerics, mode for categoricals
- Engineered new feature: `income_to_loan_score = (income × loan_term / loan_amount) × cibil_score`
- Ordinal encoded `education`, `self_employed`, `loan_status`
- Scaled all features with StandardScaler
- Stratified 80/20 train/test split

---

## Probabilistic Reasoning — Naive Bayes

Uses Gaussian Naive Bayes based on Bayes' Theorem:

```
P(Approved | x)  ∝  P(x | Approved) × P(Approved)
```

- Outputs probability of approval and rejection for each applicant
- Computes uncertainty score: `1 - max(P(Approved), P(Rejected))`
- Applicants with **uncertainty > 0.30** are flagged for human review
- Results saved to `results/probabilistic_predictions.csv`

---

## A* Applicant Ranking

Adapts the A* search algorithm to rank applicants before ML scoring:

```
f(n) = g(n) + h(n)
```

**g(n) — Creditworthiness (max 100 pts)**
- CIBIL score → 40 pts
- Annual income → 25 pts
- Asset backing → 20 pts
- Debt-to-income ratio → 15 pts

**h(n) — Risk Heuristic (penalties subtracted from 100)**
- CIBIL < 650 → −35 pts
- Loan > 5× income → −25 pts
- Dependents > 3 → −20 pts
- Income < 3M → −20 pts

Higher `f(n)` = better applicant = processed first. Ranked list saved to `results/applicant_ranking.csv`.

---

## Models

**Random Forest**
```python
RandomForestClassifier(n_estimators=500, max_features='sqrt', random_state=42)
```

**XGBoost**
```python
XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8)
```

Both evaluated with 5-fold Stratified Cross-Validation.

---

## Results

| Model | Accuracy | F1-Score | ROC-AUC |
|---|---|---|---|
| Random Forest | ~0.98 | ~0.98 | ~0.99 |
| XGBoost | ~0.98 | ~0.98 | ~0.99 |
| Naive Bayes | ~0.90 | ~0.90 | ~0.95 |

> Exact numbers saved to `results/model_summary.csv` after running.

Top predictive feature: `income_to_loan_score` / `cibil_score` (see `results/14_feature_importance.png`)

---

## Output Files

All saved to `results/` automatically after running:

- `01–15 .png` — all visualizations (distributions, heatmaps, ROC curves, confusion matrices, A* charts, etc.)
- `probabilistic_predictions.csv` — Naive Bayes probabilities + uncertainty flags
- `applicant_ranking.csv` — A* ranked applicant list
- `model_summary.csv` — final metrics for all models
- `project_summary.txt` — plain text summary report

---

## Setup

```bash
git clone https://github.com/cseshawn/loan-approval-prediction-ml.git
cd loan-approval-prediction-ml
pip install numpy pandas matplotlib seaborn scikit-learn xgboost
python loan_approval_pipeline.py
```

Or run it directly on [Kaggle](https://www.kaggle.com/code/shawnazd/loan-approval-model) — no setup needed.

---

## Acknowledgements

Dataset by [Archit Sharma](https://www.kaggle.com/architsharma01) on Kaggle.

---

<p align="center">
  Made by <a href="https://github.com/cseshawn">cseshawn</a> · <a href="https://github.com/cseshawn/loan-approval-prediction-ml">GitHub</a>
</p>