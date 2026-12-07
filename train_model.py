
import csv
from pathlib import Path

import numpy as np
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

DATA_PATH = Path("data/clean/model_features.csv")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

with open(DATA_PATH, "r", newline="", encoding="utf-8-sig") as file:
    rows = list(csv.DictReader(file))

print("Loaded records:", len(rows))


# --------------------------------------------------
# 2. DEFINE FEATURES AND TARGET
# --------------------------------------------------

numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "recharge_count",
    "success_count",
    "failed_count",
    "pending_count",
    "successful_amount",
    "days_since_last_success"
]

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

feature_names = numeric_features + categorical_features

X_rows = []
y = []

for row in rows:
    X_rows.append([row.get(col, "") for col in feature_names])

    target = str(row["churned"]).strip().lower()
    y.append(1 if target in ["1", "true", "yes", "churned"] else 0)

y = np.array(y)


# --------------------------------------------------
# 3. PREPARE DATA
# --------------------------------------------------

X = []

for row in X_rows:
    converted = []

    for index, value in enumerate(row):
        value = str(value).strip()

        if index < len(numeric_features):
            try:
                converted.append(float(value) if value else np.nan)
            except ValueError:
                converted.append(np.nan)
        else:
            converted.append(value if value else np.nan)

    X.append(converted)

X = np.array(X, dtype=object)

print("Feature count:", X.shape[1])
print("Churned:", int(np.sum(y == 1)))
print("Active:", int(np.sum(y == 0)))


# --------------------------------------------------
# 4. TRAIN / VALIDATION / TEST SPLIT
# --------------------------------------------------

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nData split:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))


# --------------------------------------------------
# 5. PREPROCESSING
# --------------------------------------------------

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_transformer, list(range(len(numeric_features)))),
    (
        "categorical",
        categorical_transformer,
        list(range(len(numeric_features), len(feature_names)))
    )
])


# --------------------------------------------------
# 6. DEFINE MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=8,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}


# --------------------------------------------------
# 7. TRAIN AND COMPARE MODELS
# --------------------------------------------------

candidates = []

for model_name, classifier in models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", classifier)
    ])

    print("\nTraining:", model_name)

    pipeline.fit(X_train, y_train)

    validation_probabilities = pipeline.predict_proba(X_val)[:, 1]

    candidates.append((model_name, pipeline, validation_probabilities))


# --------------------------------------------------
# 8. RANDOM FOREST HYPERPARAMETER TUNING
# --------------------------------------------------

print("\nTuning Random Forest...")

rf_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

parameter_grid = {
    "model__max_depth": [5, 8, 10, 12, None]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

grid_search = GridSearchCV(
    rf_pipeline,
    parameter_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

best_rf = grid_search.best_estimator_

print("Best Random Forest parameters:", grid_search.best_params_)
print("Best cross-validation F1:", round(grid_search.best_score_, 4))

rf_validation_probabilities = best_rf.predict_proba(X_val)[:, 1]

candidates.append((
    "Tuned Random Forest",
    best_rf,
    rf_validation_probabilities
))


# --------------------------------------------------
# 9. SELECT THRESHOLD USING VALIDATION COST
# --------------------------------------------------

MISSED_CHURN_COST = 1200
NEEDLESS_OFFER_COST = 300

best_cost = float("inf")
best_threshold = 0.5
best_model = None
best_model_name = None

print("\nValidation model comparison:")

for model_name, pipeline, probabilities in candidates:

    model_best_cost = float("inf")
    model_best_threshold = 0.5

    for threshold in np.arange(0.10, 0.91, 0.01):

        predictions = (probabilities >= threshold).astype(int)

        false_negatives = np.sum(
            (y_val == 1) & (predictions == 0)
        )

        false_positives = np.sum(
            (y_val == 0) & (predictions == 1)
        )

        cost = (
            false_negatives * MISSED_CHURN_COST
            + false_positives * NEEDLESS_OFFER_COST
        )

        if cost < model_best_cost:
            model_best_cost = cost
            model_best_threshold = threshold

    print(
        model_name,
        "| Threshold:", round(model_best_threshold, 2),
        "| Validation cost:", int(model_best_cost)
    )

    if model_best_cost < best_cost:
        best_cost = model_best_cost
        best_threshold = model_best_threshold
        best_model = pipeline
        best_model_name = model_name


print("\nSelected model:", best_model_name)
print("Selected threshold:", round(best_threshold, 2))
print("Validation cost:", int(best_cost))


# --------------------------------------------------
# 10. FINAL TEST EVALUATION
# --------------------------------------------------

test_probabilities = best_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

accuracy = accuracy_score(y_test, test_predictions)
precision = precision_score(y_test, test_predictions, zero_division=0)
recall = recall_score(y_test, test_predictions, zero_division=0)
f1 = f1_score(y_test, test_predictions, zero_division=0)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
).ravel()

test_cost = (
    fn * MISSED_CHURN_COST
    + fp * NEEDLESS_OFFER_COST
)

print("\nFINAL TEST RESULTS")
print("---------------------------")
print("Model:", best_model_name)
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("False Positives:", int(fp))
print("False Negatives:", int(fn))
print("Test Cost: INR", int(test_cost))


# --------------------------------------------------
# 11. SAVE MODEL
# --------------------------------------------------

joblib.dump(
    {
        "pipeline": best_model,
        "threshold": best_threshold,
        "model_name": best_model_name
    },
    OUTPUT_DIR / "churn_model.joblib"
)


# --------------------------------------------------
# 12. SAVE TEST SCORES
# --------------------------------------------------

score_file = OUTPUT_DIR / "test_scores.csv"

with open(score_file, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)

    writer.writerow([
        "model",
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "true_negatives",
        "false_positives",
        "false_negatives",
        "true_positives",
        "test_cost_inr"
    ])

    writer.writerow([
        best_model_name,
        round(best_threshold, 4),
        round(accuracy, 4),
        round(precision, 4),
        round(recall, 4),
        round(f1, 4),
        int(tn),
        int(fp),
        int(fn),
        int(tp),
        int(test_cost)
    ])


print("\nPart B completed!")
print("Saved: outputs/churn_model.joblib")
print("Saved: outputs/test_scores.csv")
