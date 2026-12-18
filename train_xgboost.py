import pandas as pd
import numpy as np
import joblib
import time

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)

from sklearn.impute import SimpleImputer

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

from xgboost import XGBClassifier

print("WEEK 4 - XGBOOST CLASSIFICATION")

print("\nLoading datasets...")

train_df = pd.read_csv("week4_train.csv")
test_df = pd.read_csv("week4_test.csv")

X_train = train_df.drop(columns=["target"])
y_train = train_df["target"]

X_test = test_df.drop(columns=["target"])
y_test = test_df["target"]

numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object"]
).columns.tolist()

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

print("\nPreparing preprocessing pipeline...")

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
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

    ("classifier", XGBClassifier(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=4,
        random_state=42
    ))
])

print("\nTraining XGBoost...")

start = time.time()

model.fit(X_train, y_train)

print(
    "\nTraining time:",
    round(time.time() - start, 2),
    "seconds"
)

print("\nEvaluating XGBoost...")

predictions = model.predict(X_test)

probabilities = model.predict_proba(X_test)[:, 1]

print("\n===== XGBOOST RESULTS =====")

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
    y_test,
    predictions,
    zero_division=0
))

joblib.dump(model, "xgboost_model.joblib")

print("\nXGBoost model saved successfully!")

print("File: xgboost_model.joblib")