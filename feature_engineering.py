import pandas as pd
import numpy as np

print("Loading classification dataset...")

df = pd.read_csv("week4_classification_dataset.csv")

# Convert dates
df["invoice_date"] = pd.to_datetime(df["invoice_date"])
df["due_date"] = pd.to_datetime(df["due_date"])

# Feature engineering
df["invoice_year"] = df["invoice_date"].dt.year
df["invoice_month"] = df["invoice_date"].dt.month
df["invoice_quarter"] = df["invoice_date"].dt.quarter
df["invoice_day"] = df["invoice_date"].dt.day
df["invoice_weekday"] = df["invoice_date"].dt.weekday

df["payment_terms_days"] = (
    df["due_date"] - df["invoice_date"]
).dt.days

# Remove original date columns
df.drop(
    columns=["invoice_date", "due_date"],
    inplace=True
)

# Remove high-cardinality identifiers and names
remove_columns = [
    "customer_id",
    "vendor_id",
    "vendor_name",
    "product_id",
    "product_name"
]

df.drop(
    columns=remove_columns,
    inplace=True,
    errors="ignore"
)

# Chronological split (80% training, 20% testing)
split_index = int(len(df) * 0.80)

train_df = df.iloc[:split_index].copy()
test_df = df.iloc[split_index:].copy()

# Save datasets
train_df.to_csv("week4_train.csv", index=False)
test_df.to_csv("week4_test.csv", index=False)

print("\nFEATURE ENGINEERING COMPLETED!")
print("Training shape:", train_df.shape)
print("Testing shape:", test_df.shape)

print("\nTraining target distribution:")
print(train_df["target"].value_counts())

print("\nTesting target distribution:")
print(test_df["target"].value_counts())

print("\nTraining percentage:")
print(train_df["target"].value_counts(normalize=True) * 100)

print("\nTesting percentage:")
print(test_df["target"].value_counts(normalize=True) * 100)

print("\nFiles saved successfully!")
