import pandas as pd
import numpy as np

print("WEEK 4 - MODEL DIAGNOSTICS")

train = pd.read_csv("week4_train.csv")
test = pd.read_csv("week4_test.csv")

print("\n1. DATASET SHAPES")
print("Train:", train.shape)
print("Test:", test.shape)

print("\n2. TARGET DISTRIBUTION")

for name, data in [("TRAIN", train), ("TEST", test)]:
    print(f"\n{name}")
    print(data["target"].value_counts())
    print(data["target"].value_counts(normalize=True) * 100)

print("\n3. TARGET RATE BY INVOICE YEAR")

for data in [train, test]:
    if "invoice_year" in data.columns:
        print(
            data.groupby("invoice_year")["target"]
            .agg(["count", "mean"])
        )

print("\n4. NUMERICAL FEATURE CORRELATIONS")

numeric = train.select_dtypes(include=np.number)

correlations = (
    numeric.corr()["target"]
    .drop("target")
    .sort_values(key=abs, ascending=False)
)

print(correlations)

print("\n5. CATEGORICAL TARGET RATES")

for col in train.select_dtypes(include="object").columns:

    print(f"\nFeature: {col}")

    result = (
        train.groupby(col)["target"]
        .agg(["count", "mean"])
        .sort_values("mean", ascending=False)
    )

    print(result.head(10))

print("\n6. DATE AND FEATURE CHECK")

print("Training columns:")
print(train.columns.tolist())

print("\nMissing values:")
print(train.isnull().sum().sum())

print("\n7. COMPLETED")