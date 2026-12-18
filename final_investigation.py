import pandas as pd
import numpy as np

print("=" * 60)
print("WEEK 4 - FINAL DATA QUALITY INVESTIGATION")
print("=" * 60)

df = pd.read_csv(
    "train_invoices_processed.csv",
    usecols=[
        "invoice_date",
        "due_date",
        "payment_date",
        "payment_status",
        "is_overdue",
        "paid_flag",
        "open_flag",
        "cancelled_flag",
        "days_to_pay",
        "paid_late_flag",
        "total_amount",
        "customer_id"
    ]
)

print("\n1. PAYMENT STATUS")
print(df["payment_status"].value_counts())

print("\n2. TARGET DISTRIBUTION")
print(df["paid_late_flag"].value_counts(dropna=False))

print("\n3. PAYMENT DATE VALIDATION")

for status in ["Paid", "Overdue", "Pending", "Cancelled"]:
    subset = df[df["payment_status"] == status]

    payment = pd.to_datetime(
        subset["payment_date"], errors="coerce"
    )
    due = pd.to_datetime(
        subset["due_date"], errors="coerce"
    )

    print(f"\n{status}: {len(subset)}")
    print("Payment dates available:", payment.notna().sum())
    print("Paid after due date:", (payment > due).sum())
    print("Paid on/before due date:", (payment <= due).sum())

print("\n4. OVERDUE STATUS VALIDATION")
print(pd.crosstab(df["payment_status"], df["is_overdue"]))

print("\n5. PAYMENT DELAY DISTRIBUTION")

df["payment_date"] = pd.to_datetime(
    df["payment_date"], errors="coerce"
)

df["due_date"] = pd.to_datetime(
    df["due_date"], errors="coerce"
)

df["actual_delay_days"] = (
    df["payment_date"] - df["due_date"]
).dt.days

print(
    df[df["payment_status"] == "Paid"]
    ["actual_delay_days"].describe()
)

print("\n6. CUSTOMER DISTRIBUTION")
print("Unique customers:", df["customer_id"].nunique())

print("\nINVESTIGATION COMPLETED")
