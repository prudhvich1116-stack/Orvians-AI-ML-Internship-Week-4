import pandas as pd
import numpy as np
import joblib
import os
import warnings

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

warnings.filterwarnings("ignore")

print("=" * 65)
print("WEEK 4 - FINAL MODEL INVESTIGATION")
print("=" * 65)

# --------------------------------------------------
# 1. LOAD DATASETS
# --------------------------------------------------

print("\n1. LOADING DATASETS")

train = pd.read_csv("week4_train.csv")
test = pd.read_csv("week4_test.csv")

X_test = test.drop(columns=["target"])
y_test = test["target"]

print("Training shape:", train.shape)
print("Testing shape:", test.shape)

# --------------------------------------------------
# 2. TARGET DISTRIBUTION
# --------------------------------------------------

print("\n2. TARGET DISTRIBUTION")

print("\nTraining:")
print(train["target"].value_counts())

print("\nTesting:")
print(test["target"].value_counts())

print("\nTarget percentages:")
print(
    train["target"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

# --------------------------------------------------
# 3. FEATURE SIGNAL INVESTIGATION
# --------------------------------------------------

print("\n3. NUMERICAL FEATURE SIGNAL")

numeric = train.select_dtypes(
    include=["number"]
).drop(columns=["target"])

results = []

for column in numeric.columns:

    on_time = numeric.loc[
        train["target"] == 0, column
    ]

    overdue = numeric.loc[
        train["target"] == 1, column
    ]

    mean0 = on_time.mean()
    mean1 = overdue.mean()

    std = numeric[column].std()

    difference = (
        abs(mean1 - mean0) / std
        if std and not np.isnan(std)
        else 0
    )

    results.append({
        "Feature": column,
        "On_Time_Mean": mean0,
        "Overdue_Mean": mean1,
        "Standardized_Difference": difference
    })

signal = pd.DataFrame(results)

signal = signal.sort_values(
    "Standardized_Difference",
    ascending=False
)

print(signal.to_string(index=False))

signal.to_csv(
    "final_feature_signal.csv",
    index=False
)

# --------------------------------------------------
# 4. CATEGORICAL FEATURE INVESTIGATION
# --------------------------------------------------

print("\n4. CATEGORICAL FEATURE SIGNAL")

categorical = train.select_dtypes(
    include=["object"]
).columns

for column in categorical:

    rates = train.groupby(
        column,
        observed=True
    )["target"].agg(
        ["count", "mean"]
    )

    rates["overdue_percentage"] = (
        rates["mean"] * 100
    )

    print(f"\nFeature: {column}")

    print(
        rates.sort_values(
            "overdue_percentage",
            ascending=False
        ).head(10).round(3)
    )

# --------------------------------------------------
# 5. MODEL PROBABILITY INVESTIGATION
# --------------------------------------------------

print("\n5. SAVED MODEL INVESTIGATION")

model_files = [
    "logistic_regression_model.joblib",
    "random_forest_model.joblib",
    "xgboost_model.joblib"
]

model_results = []

for filename in model_files:

    if not os.path.exists(filename):
        print(f"\nModel not found: {filename}")
        continue

    print(f"\nLoading: {filename}")

    try:

        model = joblib.load(filename)

        probabilities = model.predict_proba(
            X_test
        )[:, 1]

        predictions = (probabilities >= 0.50).astype(int)

        result = {
            "Model": filename,
            "Accuracy": accuracy_score(
                y_test, predictions
            ),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1": f1_score(
                y_test, predictions, zero_division=0
            ),
            "ROC_AUC": roc_auc_score(
                y_test, probabilities
            ),
            "PR_AUC": average_precision_score(
                y_test, probabilities
            ),
            "Probability_Mean": probabilities.mean(),
            "Probability_Std": probabilities.std(),
            "Probability_Min": probabilities.min(),
            "Probability_Max": probabilities.max()
        }

        model_results.append(result)

        print("\nMetrics:")

        for key, value in result.items():

            if isinstance(value, (float, np.floating)):
                print(f"{key}: {value:.6f}")
            else:
                print(f"{key}: {value}")

        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, predictions))

    except Exception as error:

        print("Model investigation failed:", error)

# --------------------------------------------------
# 6. SAVE MODEL COMPARISON
# --------------------------------------------------

print("\n6. MODEL COMPARISON")

if model_results:

    comparison = pd.DataFrame(model_results)

    print(comparison.to_string(index=False))

    comparison.to_csv(
        "final_model_comparison.csv",
        index=False
    )

else:

    print("No saved models could be evaluated.")

# --------------------------------------------------
# 7. RAW DATA TARGET VALIDATION
# --------------------------------------------------

print("\n7. ORIGINAL DATASET TARGET VALIDATION")

raw = pd.read_csv(
    "train_invoices_processed.csv",
    usecols=[
        "payment_status",
        "paid_late_flag",
        "is_overdue",
        "payment_date",
        "due_date"
    ]
)

print("\nPayment status distribution:")
print(raw["payment_status"].value_counts())

print("\nPaid late flag distribution:")
print(raw["paid_late_flag"].value_counts(dropna=False))

print("\nPayment status vs target:")

print(
    pd.crosstab(
        raw["payment_status"],
        raw["paid_late_flag"],
        dropna=False
    )
)

raw["payment_date"] = pd.to_datetime(
    raw["payment_date"],
    errors="coerce"
)

raw["due_date"] = pd.to_datetime(
    raw["due_date"],
    errors="coerce"
)

print("\nPayment date validation:")

for status in ["Paid", "Overdue", "Pending", "Cancelled"]:

    subset = raw[
        raw["payment_status"] == status
    ]

    late = (
        subset["payment_date"] > subset["due_date"]
    ).sum()

    print(
        f"{status}: {len(subset)} records | "
        f"Payment after due date: {late}"
    )

# --------------------------------------------------
# 8. FINAL FINDINGS
# --------------------------------------------------

print("\n" + "=" * 65)
print("FINAL INVESTIGATION FINDINGS")
print("=" * 65)

paid = raw[raw["payment_status"] == "Paid"]

overdue = raw[
    raw["payment_status"] == "Overdue"
]

actual_late = (
    paid["payment_date"] > paid["due_date"]
).sum()

print("\nTotal original records:", len(raw))

print("Paid invoices:", len(paid))

print("Overdue invoices:", len(overdue))

print("Actually paid after due date:", actual_late)

print(
    "\nPaid invoices with positive late-payment labels:",
    (
        paid["paid_late_flag"] == 1
    ).sum()
)

print("\nIMPORTANT OBSERVATIONS:")

print("1. The current target is derived from payment status.")

print("2. The paid_late_flag does not identify positive late payments.")

print("3. Overdue invoices are not the same as invoices")
print("   confirmed to have been paid late.")

print("4. Model probabilities must not be treated as")
print("   reliable business predictions without validation.")

print("5. A corrected historical payment dataset is needed")
print("   for genuine late-payment prediction.")

# --------------------------------------------------
# 9. SAVE INVESTIGATION REPORT
# --------------------------------------------------

with open(
    "week4_final_investigation_report.txt",
    "w",
    encoding="utf-8"
) as report:

    report.write("WEEK 4 - FINAL MODEL INVESTIGATION\n")
    report.write("=" * 55 + "\n\n")

    report.write(f"Original records: {len(raw)}\n")
    report.write(f"Paid invoices: {len(paid)}\n")
    report.write(f"Overdue invoices: {len(overdue)}\n")
    report.write(f"Paid after due date: {actual_late}\n")

    report.write("\nTarget distribution:\n")
    report.write(
        raw["paid_late_flag"]
        .value_counts(dropna=False)
        .to_string()
    )

    report.write("\n\nMODEL COMPARISON:\n")

    if model_results:
        report.write(
            pd.DataFrame(model_results).to_string(index=False)
        )

    report.write(
        "\n\nConclusion: Current dataset target requires "
        "correction before reliable late-payment prediction."
    )

print("\nInvestigation report saved successfully.")

print("\nGenerated files:")
print("1. final_feature_signal.csv")
print("2. final_model_comparison.csv")
print("3. week4_final_investigation_report.txt")

print("\n" + "=" * 65)
print("FINAL MODEL INVESTIGATION COMPLETED!")
print("=" * 65)