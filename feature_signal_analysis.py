import pandas as pd
import numpy as np

df = pd.read_csv("week4_classification_dataset.csv")

print("=" * 60)
print("WEEK 4 - FEATURE SIGNAL ANALYSIS")
print("=" * 60)

print("\n1. OVERDUE RATE BY CATEGORY")

for col in [
    "customer_country",
    "customer_city",
    "product_category",
    "currency",
    "order_channel"
]:
    print(f"\n{col}")

    result = df.groupby(col)["target"].agg(
        ["count", "mean"]
    )

    result["overdue_percentage"] = result["mean"] * 100

    print(result.sort_values(
        "overdue_percentage",
        ascending=False
    ).round(3))

print("\n2. NUMERICAL FEATURE CORRELATION")

numeric = df.select_dtypes(include=np.number)

correlations = numeric.corr()["target"].drop("target")

print(correlations.sort_values(
    key=abs,
    ascending=False
).round(5))

print("\n3. CUSTOMER HISTORY")

customer_stats = df.groupby("customer_id")["target"].agg(
    ["count", "mean"]
)

print(customer_stats.describe())

print("\n4. ANALYSIS COMPLETED")
