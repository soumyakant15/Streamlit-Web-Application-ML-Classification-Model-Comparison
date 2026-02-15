"""
Train and evaluate 6 ML classification models on the Breast Cancer Wisconsin (Diagnostic) dataset.

Models:
    1. Logistic Regression
    2. Decision Tree Classifier
    3. K-Nearest Neighbor Classifier
    4. Naive Bayes (Gaussian)
    5. Random Forest (Ensemble)
    6. XGBoost (Ensemble)

Evaluation Metrics:
    Accuracy, AUC, Precision, Recall, F1 Score, Matthews Correlation Coefficient (MCC)
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report,
)

# Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

def load_dataset():
    """Load Breast Cancer Wisconsin dataset and return as a DataFrame."""
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["target"] = data.target  # 0 = malignant, 1 = benign
    return df, data.target_names  # ['malignant', 'benign']


def prepare_data(df, target_col="target", test_size=0.2, random_state=42):
    """Split and scale data; return X_train, X_test, y_train, y_test, scaler."""
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X.columns, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X.columns, index=X_test.index
    )

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------

MODEL_CONFIGS = {
    "Logistic Regression": {
        "class": LogisticRegression,
        "params": {"max_iter": 10000, "random_state": 42, "solver": "lbfgs"},
    },
    "Decision Tree": {
        "class": DecisionTreeClassifier,
        "params": {"random_state": 42, "max_depth": 5},
    },
    "K-Nearest Neighbors": {
        "class": KNeighborsClassifier,
        "params": {"n_neighbors": 5},
    },
    "Naive Bayes (Gaussian)": {
        "class": GaussianNB,
        "params": {},
    },
    "Random Forest (Ensemble)": {
        "class": RandomForestClassifier,
        "params": {"n_estimators": 200, "random_state": 42, "max_depth": 10},
    },
    "XGBoost (Ensemble)": {
        "class": XGBClassifier,
        "params": {
            "n_estimators": 200,
            "learning_rate": 0.1,
            "max_depth": 5,
            "random_state": 42,
            "eval_metric": "logloss",
        },
    },
}


def get_model(model_name: str):
    """Instantiate and return a model by name."""
    cfg = MODEL_CONFIGS[model_name]
    return cfg["class"](**cfg["params"])


# ---------------------------------------------------------------------------
# Training & evaluation
# ---------------------------------------------------------------------------

def train_model(model, X_train, y_train):
    """Fit a model and return it."""
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """
    Evaluate a trained model and return a dict of metrics + confusion matrix +
    classification report string.
    """
    y_pred = model.predict(X_test)

    # For AUC we need probability scores
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = y_pred  # fallback (should not happen for these models)

    metrics = {
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "AUC": round(roc_auc_score(y_test, y_prob), 4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1 Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "MCC": round(matthews_corrcoef(y_test, y_pred), 4),
    }

    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["Malignant (0)", "Benign (1)"])

    return metrics, cm, report, y_pred


def train_and_evaluate_all(X_train, X_test, y_train, y_test):
    """Train all 6 models, evaluate, and return results dict."""
    results = {}
    for name in MODEL_CONFIGS:
        model = get_model(name)
        model = train_model(model, X_train, y_train)
        metrics, cm, report, y_pred = evaluate_model(model, X_test, y_test)
        results[name] = {
            "model": model,
            "metrics": metrics,
            "confusion_matrix": cm,
            "classification_report": report,
            "y_pred": y_pred,
        }
    return results


def evaluate_on_uploaded_data(model, X_uploaded, y_uploaded):
    """Evaluate a pre-trained model on user-uploaded test data."""
    y_pred = model.predict(X_uploaded)

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_uploaded)[:, 1]
    else:
        y_prob = y_pred

    metrics = {
        "Accuracy": round(accuracy_score(y_uploaded, y_pred), 4),
        "AUC": round(roc_auc_score(y_uploaded, y_prob), 4),
        "Precision": round(precision_score(y_uploaded, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_uploaded, y_pred, zero_division=0), 4),
        "F1 Score": round(f1_score(y_uploaded, y_pred, zero_division=0), 4),
        "MCC": round(matthews_corrcoef(y_uploaded, y_pred), 4),
    }

    cm = confusion_matrix(y_uploaded, y_pred)
    report = classification_report(
        y_uploaded, y_pred,
        target_names=["Malignant (0)", "Benign (1)"],
        zero_division=0,
    )

    return metrics, cm, report, y_pred


# ---------------------------------------------------------------------------
# Standalone run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    df, target_names = load_dataset()
    X_train, X_test, y_train, y_test, scaler = prepare_data(df)
    results = train_and_evaluate_all(X_train, X_test, y_train, y_test)

    print("\n=== Model Comparison ===\n")
    comparison = {name: res["metrics"] for name, res in results.items()}
    print(pd.DataFrame(comparison).T.to_string())

    for name, res in results.items():
        print(f"\n--- {name} ---")
        print(res["classification_report"])
