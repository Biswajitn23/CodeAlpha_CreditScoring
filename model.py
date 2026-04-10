import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


def map_credit_risk(value):
    """Map target to 1 (good risk) and 0 (bad risk)."""
    if pd.isna(value):
        return np.nan
    as_text = str(value).strip().lower()
    if as_text in {"1", "good", "good risk"}:
        return 1
    if as_text in {"2", "bad", "bad risk", "0"}:
        return 0
    return np.nan


def add_engineered_features(df):
    """Create risk-related features from existing financial history columns."""
    engineered = df.copy()

    engineered["MonthlyInstallment"] = (
        engineered["Credit amount"] / engineered["Duration"].replace(0, np.nan)
    )
    engineered["LoanToAgeRatio"] = (
        engineered["Credit amount"] / engineered["Age"].replace(0, np.nan)
    )
    engineered["LoanDurationPerAge"] = (
        engineered["Duration"] / engineered["Age"].replace(0, np.nan)
    )

    account_strength = {
        "little": 1,
        "moderate": 2,
        "rich": 3,
        "quite rich": 4,
    }
    engineered["SavingAccountScore"] = (
        engineered["Saving accounts"].astype(str).str.lower().map(account_strength)
    )
    engineered["CheckingAccountScore"] = (
        engineered["Checking account"].astype(str).str.lower().map(account_strength)
    )

    return engineered


def build_preprocessor(X):
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def evaluate_model(name, pipeline, X_train, X_test, y_train, y_test):
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        y_pred,
        average="binary",
        zero_division=0,
    )

    print(f"\n{'=' * 70}")
    print(f"{name}")
    print(f"{'=' * 70}")
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-Score : {f1:.4f}")
    roc_auc = roc_auc_score(y_test, y_prob)
    print(f"ROC-AUC  : {roc_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4, zero_division=0))

    return {
        "name": name,
        "pipeline": pipeline,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
    }


def predict_individual_creditworthiness(trained_pipeline, profile):
    """Predict risk for one individual profile and print interpretation."""
    one_person = pd.DataFrame([profile])
    one_person = one_person.replace("NA", np.nan)
    one_person = add_engineered_features(one_person)

    prob_good = trained_pipeline.predict_proba(one_person)[:, 1][0]
    pred_label = int(trained_pipeline.predict(one_person)[0])
    risk_text = "GOOD CREDIT RISK" if pred_label == 1 else "BAD CREDIT RISK"

    print(f"\n{'=' * 70}")
    print("Individual Creditworthiness Prediction")
    print(f"{'=' * 70}")
    print("Profile:")
    for key, value in profile.items():
        print(f"- {key}: {value}")
    print(f"\nPrediction: {risk_text}")
    print(f"Probability of Good Risk: {prob_good:.2%}")
    print(f"Probability of Bad Risk : {(1 - prob_good):.2%}")


def ask_text(prompt, default_value):
    user_value = input(f"{prompt} [{default_value}]: ").strip()
    return user_value if user_value else default_value


def ask_int(prompt, default_value):
    user_value = input(f"{prompt} [{default_value}]: ").strip()
    if not user_value:
        return int(default_value)
    try:
        return int(user_value)
    except ValueError:
        print(f"Invalid input. Using default value {default_value}.")
        return int(default_value)


def get_applicant_profile_from_user(default_profile):
    print("\nEnter applicant details (press Enter to keep default value):")
    return {
        "Age": ask_int("Age", default_profile["Age"]),
        "Sex": ask_text("Sex (male/female)", default_profile["Sex"]),
        "Job": ask_int("Job level (0-3)", default_profile["Job"]),
        "Housing": ask_text("Housing (own/rent/free)", default_profile["Housing"]),
        "Saving accounts": ask_text(
            "Saving accounts (little/moderate/rich/quite rich/NA)",
            default_profile["Saving accounts"],
        ),
        "Checking account": ask_text(
            "Checking account (little/moderate/rich/quite rich/NA)",
            default_profile["Checking account"],
        ),
        "Credit amount": ask_int("Credit amount", default_profile["Credit amount"]),
        "Duration": ask_int("Duration (months)", default_profile["Duration"]),
        "Purpose": ask_text("Purpose", default_profile["Purpose"]),
    }


def main():
    df = pd.read_csv("german_credit_data.csv")

    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    df = df.replace("NA", np.nan)
    df = add_engineered_features(df)

    target_column = "Credit Risk"
    df[target_column] = df[target_column].apply(map_credit_risk)
    df = df.dropna(subset=[target_column])

    X = df.drop(columns=[target_column])
    y = df[target_column].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    preprocessor = build_preprocessor(X)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_split=8,
            random_state=42,
        ),
    }

    model_results = []

    for model_name, model in models.items():
        model_pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )
        result = evaluate_model(
            model_name,
            model_pipeline,
            X_train,
            X_test,
            y_train,
            y_test,
        )
        model_results.append(result)

    best_result = max(model_results, key=lambda item: item["roc_auc"])
    print(f"\nBest Model by ROC-AUC: {best_result['name']}")

    default_applicant_profile = {
        "Age": 32,
        "Sex": "male",
        "Job": 2,
        "Housing": "rent",
        "Saving accounts": "moderate",
        "Checking account": "little",
        "Credit amount": 3500,
        "Duration": 24,
        "Purpose": "car",
    }

    use_custom_input = input(
        "\nDo you want to enter a new applicant profile? (y/n) [y]: "
    ).strip().lower()

    if use_custom_input in {"", "y", "yes"}:
        applicant_profile = get_applicant_profile_from_user(default_applicant_profile)
    else:
        applicant_profile = default_applicant_profile

    predict_individual_creditworthiness(best_result["pipeline"], applicant_profile)


if __name__ == "__main__":
    main()