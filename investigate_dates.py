import pandas as pd

df = pd.read_csv(
    "train_invoices_processed.csv",
    usecols=[
        "invoice_date",
        "due_date",
        "payment_date",
        "payment_status",
        "is_overdue"
    ]
)

df["due_date"] = pd.to_datetime(df["due_date"])
df["payment_date"] = pd.to_datetime(df["payment_date"])

print("\n===== PAYMENT DATE VS DUE DATE =====")

for status in ["Paid", "Overdue", "Pending", "Cancelled"]:

    subset = df[df["payment_status"] == status]

    equal = (subset["payment_date"] == subset["due_date"]).sum()

    earlier = (subset["payment_date"] < subset["due_date"]).sum()

    later = (subset["payment_date"] > subset["due_date"]).sum()

    print(f"\n{status}")
    print("Total:", len(subset))
    print("Payment date equals due date:", equal)
    print("Payment date before due date:", earlier)
    print("Payment date after due date:", later)

print("\n===== OVERDUE SAMPLE =====")

print(
    df[df["payment_status"] == "Overdue"]
    [["invoice_date", "due_date", "payment_date", "payment_status"]]
    .head(15).to_string(index=False)
)

print("\n===== INVESTIGATION COMPLETE =====")
