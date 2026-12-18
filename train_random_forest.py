import pandas as pd
import numpy as np
import joblib
import time

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

print("Loading datasets...")

train_df = pd.read_csv("week4_train.csv")
test_df = pd.read_csv("week4_test.csv")

X_train = train_df.drop(columns=["target"])
y_train = train_df["target"]

X_test = test_df.drop(columns=["target"])
y_test = test_df["target"]

numeric_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object"]
).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

model = Pipeline([
    ("preprocessor", preprocessor),

    ("classifier", RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

print("\nTraining Random Forest...")

start = time.time()

model.fit(X_train, y_train)

print(
    "Training time:",
    round(time.time() - start, 2),
    "seconds"
)

print("\nEvaluating Random Forest...")

predictions = model.predict(X_test)

probabilities = model.predict_proba(X_test)[:, 1]

print("\nRANDOM FOREST RESULTS")

print("Accuracy:", accuracy_score(y_test, predictions))

print("Precision:", precision_score(
    y_test, predictions, zero_division=0
))

print("Recall:", recall_score(
    y_test, predictions, zero_division=0
))

print("F1:", f1_score(
    y_test, predictions, zero_division=0
))

print("ROC-AUC:", roc_auc_score(
    y_test, probabilities
))

print("PR-AUC:", average_precision_score(
    y_test, probabilities
))

print("\nConfusion Matrix:")

print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")

print(classification_report(
    y_test, predictions, zero_division=0
))

joblib.dump(model, "random_forest_model.joblib")

print("\nRandom Forest model saved successfully!")