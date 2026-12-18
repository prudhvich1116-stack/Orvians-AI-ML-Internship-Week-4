import pandas as pd
import numpy as np

print("Loading invoice datasets...")

df = pd.read_csv("train_invoices_processed.csv")

print("Original shape:", df.shape)

# Keep only paid and overdue invoices
df = df[df["payment_status"].isin(["Paid", "Overdue"])].copy()

# Create classification target
df["target"] = (df["payment_status"] == "Overdue").astype(int)

# Convert dates
df["invoice_date"] = pd.to_datetime(df["invoice_date"])
df["due_date"] = pd.to_datetime(df["due_date"])

# Remove leakage-prone columns
drop_cols = [
    "invoice_id",
    "invoice_number",
    "customer_name",
    "customer_email",
    "payment_status",
    "payment_date",
    "is_overdue",
    "paid_flag",
    "open_flag",
    "cancelled_flag",
    "days_to_pay",
    "paid_late_flag",
    "payment_method",
    "sales_rep",
    "total_difference"
]

df.drop(columns=drop_cols, inplace=True, errors="ignore")

# Sort chronologically
df = df.sort_values("invoice_date").reset_index(drop=True)

print("\n===== PREPARED DATASET =====")
print("Shape:", df.shape)

print("\nTarget distribution:")
print(df["target"].value_counts())

print("\nTarget percentages:")
print(df["target"].value_counts(normalize=True).mul(100).round(2))

print("\nRemaining columns:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum().sort_values(ascending=False).head(15))

print("\nDate range:")
print(df["invoice_date"].min(), "to", df["invoice_date"].max())

# Save prepared dataset
df.to_csv("week4_classification_dataset.csv", index=False)

print("\nSUCCESS: Classification dataset saved!")
