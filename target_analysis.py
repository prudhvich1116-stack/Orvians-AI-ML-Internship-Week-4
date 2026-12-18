import pandas as pd
import numpy as np

print("WEEK 4 - TARGET ANALYSIS")

df = pd.read_csv("week4_train.csv")

print("\n1. NUMERICAL FEATURE COMPARISON")

numeric_cols = df.select_dtypes(
    include=np.number
).columns.drop("target")

comparison = df.groupby("target")[numeric_cols].mean().T

comparison.columns = [
    "On_Time",
    "Overdue"
]

comparison["Difference_Percentage"] = (
    (comparison["Overdue"] - comparison["On_Time"])
    / comparison["On_Time"].replace(0, np.nan)
) * 100

print(comparison.round(3).to_string())

print("\n2. PAYMENT TERMS ANALYSIS")

print(
    df.groupby("target")["payment_terms_days"]
    .describe()
)

print("\n3. INVOICE AMOUNT ANALYSIS")

print(
    df.groupby("target")["total_amount"]
    .describe()
)

print("\n4. YEARLY OVERDUE DISTRIBUTION")

print(
    df.groupby("invoice_year")["target"]
    .agg(["count", "sum", "mean"])
)

print("\n5. DUPLICATE CHECK")

print(
    "Duplicate rows:",
    df.duplicated().sum()
)

print("\n6. FINAL CHECK COMPLETED")