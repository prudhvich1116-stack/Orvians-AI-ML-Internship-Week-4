import pandas as pd
import numpy as np

from sklearn.model_selection import TimeSeriesSplit
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

print("=" * 60)
print("WEEK 4 - TIME-AWARE VALIDATION")
print("=" * 60)

# Load training data
df = pd.read_csv("week4_train.csv")

# Reconstruct chronological order
# The original dataset was sorted by invoice date.
# Use the original invoice year/month/day fields.

df = df.sort_values(
    ["invoice_year", "invoice_month", "invoice_day"]
).reset_index(drop=True)

X = df.drop(columns=["target"])
y = df["target"]

print("\nDataset shape:", df.shape)

print("\nTarget distribution:")
print(y.value_counts())

# Time-aware cross-validation
tscv = TimeSeriesSplit(n_splits=5)

results = []

fold = 1

for train_idx, val_idx in tscv.split(X):

    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

    model = DummyClassifier(strategy="most_frequent")

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    probabilities = model.predict_proba(X_val)[:, 1]

    results.append({
        "Fold": fold,
        "Training_Rows": len(train_idx),
        "Validation_Rows": len(val_idx),
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_val, predictions, zero_division=0
        ),
        "ROC_AUC": roc_auc_score(
            y_val, probabilities
        ),
        "PR_AUC": average_precision_score(
            y_val, probabilities
        )
    })

    print(f"\nCompleted Fold {fold}")

    fold += 1

results_df = pd.DataFrame(results)

print("\n===== TIME VALIDATION RESULTS =====")

print(results_df.to_string(index=False))

results_df.to_csv(
    "time_validation_results.csv",
    index=False
)

print("\n===== VALIDATION SUMMARY =====")

print(
    results_df[
        ["Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"]
    ].mean()
)

print("\nTime-aware validation completed!")

print("Saved: time_validation_results.csv")