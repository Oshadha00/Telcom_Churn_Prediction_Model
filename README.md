# Telco Customer Churn Prediction

Predicting which telecom customers are likely to stop using the service ("churn"), using the IBM Telco Customer Churn dataset.

## Dataset

`WA_Fn-UseC_-Telco-Customer-Churn.csv` has 7,043 customers and 21 columns. They cover demographics, account details (tenure, contract, payment method, charges), subscribed services, and the target column `Churn` (Yes/No). About 26% of customers churned, so the classes are imbalanced.

## What the notebook does

`telco_churn.ipynb` walks through:

1. **Exploratory analysis:** churn by gender, contract type, payment method, internet service, tenure and charges.
2. **Preprocessing:** converting `TotalCharges` to numeric, encoding the Yes/No columns, one-hot encoding the categorical features, and a correlation heatmap.
3. **Modelling:**
   - Logistic regression (standard and `class_weight='balanced'`)
   - Random forest and XGBoost (standard, class-weighted, and trained on SMOTE-oversampled data)
4. **Evaluation:** accuracy, precision/recall, log loss, Brier score, ROC AUC, confusion matrices, and logistic regression coefficients for feature importance.

## Key results (test set, 20% hold-out)

| Model | Accuracy | Churn precision | Churn recall | ROC AUC |
|---|---|---|---|---|
| Logistic regression | 0.82 | 0.69 | 0.60 | – |
| Logistic regression (balanced) | 0.75 | 0.52 | 0.82 | – |
| Random forest | – | – | – | 0.843 |
| XGBoost | – | – | – | 0.840 |
| XGBoost (balanced) | – | 0.54 | 0.80 | 0.858 |
| XGBoost (SMOTE) | – | 0.60 | 0.59 | – |

Handling class imbalance trades precision for recall on churners. Losing a customer costs more than a false alarm, so the recommended models are **balanced XGBoost** and **balanced logistic regression**. Month-to-month contracts, fiber-optic internet and electronic-check payment are the strongest predictors of churn. Longer tenure and two-year contracts make churn less likely.

## Getting started

```bash
python -m venv venv
venv\Scripts\activate        # Windows  (source venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
jupyter notebook telco_churn.ipynb
```
