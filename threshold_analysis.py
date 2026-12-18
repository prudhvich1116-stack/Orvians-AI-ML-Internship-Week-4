import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

print("WEEK 4 - THRESHOLD ANALYSIS")

print("\nLoading model and test data...")

model = joblib.load("xgboost_model.joblib")

test_df = pd.read_csv("week4_test.csv")

X_test = test_df.drop(columns=["target"])
y_test = test_df["target"]

print("\nGenerating probabilities...")

probabilities = model.predict_proba(X_test)[:, 1]

print("\nProbability statistics:")

print(pd.Series(probabilities).describe())

print("\nROC-AUC:", roc_auc_score(y_test, probabilities))

print("PR-AUC:", average_precision_score(y_test, probabilities))

thresholds = [
    0.05,
    0.08,
    0.10,
    0.12,
    0.15,
    0.20,
    0.25,
    0.30,
    0.40,
    0.50
]

results = []

for threshold in thresholds:

    predictions = (
        probabilities >= threshold
    ).astype(int)

    results.append({
        "Threshold": threshold,
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "Predicted_Overdue": predictions.sum()
    })

results_df = pd.DataFrame(results)

print("\n===== THRESHOLD COMPARISON =====")

print(results_df.to_string(index=False))

results_df.to_csv(
    "threshold_comparison.csv",
    index=False
)

print("\nThreshold analysis saved successfully!")