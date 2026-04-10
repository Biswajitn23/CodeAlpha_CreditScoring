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

The script selects the best model by ROC-AUC on the test set.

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

## Evaluation Metrics

Each model is evaluated on:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Full classification report

## Interactive Individual Prediction

After model evaluation, the script asks whether you want to enter a new applicant profile.

- If `y` (or Enter), you can provide applicant details interactively.
- If `n`, it uses a default sample profile.

Output includes:

- Predicted class (`GOOD CREDIT RISK` or `BAD CREDIT RISK`)
- Probability of good risk
- Probability of bad risk

## Requirements

- Python 3.10+
- `numpy`
- `pandas`
- `scikit-learn`

## Run

### Option 1: Global Python

```bash
pip install numpy pandas scikit-learn
python model.py
```

### Option 2: Project virtual environment on Windows

```powershell
c:/Users/Biswajit/Documents/CodeAlpha_CreditScoring/.venv/Scripts/python.exe model.py
```