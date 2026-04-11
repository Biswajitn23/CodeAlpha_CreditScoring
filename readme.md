# Credit Scoring Model - CodeAlpha Internship

A machine learning project to predict an individual's creditworthiness from historical financial data.

## Project Objective

- Predict credit risk (good/bad) using supervised classification.
- Build models with financial profile features.
- Compare models with key classification metrics.
- Predict creditworthiness for a single individual at runtime.

## Algorithms Used

- Logistic Regression
- Decision Tree
- Random Forest

The script automatically compares these algorithms and selects the best model by **ROC-AUC** on the test set.

## Dataset

Input file: `german_credit_data.csv`

Main columns include:
- Age
- Sex
- Job
- Housing
- Saving accounts
- Checking account
- Credit amount
- Duration
- Purpose
- Credit Risk (target)

## Feature Engineering

The model creates additional financial signals:

- `MonthlyInstallment = Credit amount / Duration`
- `LoanToAgeRatio = Credit amount / Age`
- `LoanDurationPerAge = Duration / Age`
- Account strength scores:
  - `SavingAccountScore`
  - `CheckingAccountScore`

## Performance Results

Based on latest model evaluations, **Random Forest** has achieved the best overall predictive power on the given data:

- **Random Forest**: Accuracy ~75%, ROC-AUC ~0.76
- **Decision Tree**: Accuracy ~72%, ROC-AUC ~0.73
- **Logistic Regression**: Accuracy ~71%, ROC-AUC ~0.72

## Interactive Individual Prediction

After model evaluation, the script asks whether you want to enter a new applicant profile.

- If `y` (or Enter), you can provide applicant details interactively.
- If `n`, it uses a default sample profile.

Example output:
```text
Individual Creditworthiness Prediction
======================================================================
Prediction: GOOD CREDIT RISK
Probability of Good Risk: 62.95%
Probability of Bad Risk : 37.05%
```

## Requirements

- Python 3.10+
- `numpy`
- `pandas`
- `scikit-learn`

## How to Run

### Option 1: Global Environment

```bash
pip install numpy pandas scikit-learn
python model.py
```

### Option 2: Project Virtual Environment (Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install numpy pandas scikit-learn
python model.py
```