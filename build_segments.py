
import csv
from pathlib import Path

import numpy as np
import joblib

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split, KFold
from sklearn.linear_model import Ridge, Lasso


CLEAN = Path("data/clean")
OUTPUT = Path("outputs")
OUTPUT.mkdir(exist_ok=True)

# --------------------------------------------------
# 1. LOAD FEATURE DATA
# --------------------------------------------------

with open(CLEAN / "model_features.csv", "r", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))

print("Loaded subscribers:", len(rows))

def number(value):
    try:
        return float(value) if value not in ("", None) else np.nan
    except ValueError:
        return np.nan

# --------------------------------------------------
# 2. CUSTOMER SEGMENTATION USING K-MEANS
# --------------------------------------------------

cluster_features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

cluster_data = np.array([
    [number(row.get(col)) for col in cluster_features]
    for row in rows
], dtype=float)

# Replace missing values with column medians
medians = np.nanmedian(cluster_data, axis=0)
missing_rows, missing_cols = np.where(np.isnan(cluster_data))
cluster_data[missing_rows, missing_cols] = medians[missing_cols]

scaler = StandardScaler()
scaled_data = scaler.fit_transform(cluster_data)

print("\nFinding the best cluster count...")

cluster_results = []

for k in [3, 4, 5]:
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(scaled_data)
    score = silhouette_score(scaled_data, labels)

    cluster_results.append((score, k, model, labels))

    print("K =", k, "| Silhouette score =", round(score, 4))

best_score, best_k, best_model, best_labels = max(
    cluster_results,
    key=lambda item: item[0]
)

print("\nSelected clusters:", best_k)
print("Best silhouette score:", round(best_score, 4))

# --------------------------------------------------
# 3. PROFILE AND NAME THE SEGMENTS
# --------------------------------------------------

overall_medians = np.median(cluster_data, axis=0)
segment_names = {}

for cluster_id in range(best_k):

    members = cluster_data[best_labels == cluster_id]
    averages = np.mean(members, axis=0)

    tenure, usage, recharge = averages

    if tenure >= overall_medians[0] and usage >= overall_medians[1]:
        name = "Loyal & Engaged"
    elif tenure < overall_medians[0] and usage < overall_medians[1]:
        name = "Low Engagement"
    elif recharge >= overall_medians[2]:
        name = "High Value"
    else:
        name = "Growing Subscribers"

    segment_names[cluster_id] = name

    print(
        "\nCluster:", cluster_id,
        "| Segment:", name,
        "| Tenure:", round(tenure, 2),
        "| Weekly hours:", round(usage, 2),
        "| Monthly recharge:", round(recharge, 2),
        "| Customers:", len(members)
    )

# --------------------------------------------------
# 4. SAVE SEGMENTS
# --------------------------------------------------

segments_file = OUTPUT / "segments.csv"

with open(segments_file, "w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "subscriber_id",
        "cluster_id",
        "segment_name",
        "tenure_months",
        "hours_watched_per_week",
        "monthly_recharge_inr"
    ])

    for index, row in enumerate(rows):
        writer.writerow([
            row["subscriber_id"],
            int(best_labels[index]),
            segment_names[int(best_labels[index])],
            row["tenure_months"],
            row["hours_watched_per_week"],
            row["monthly_recharge_inr"]
        ])

print("\nSaved:", segments_file)

# --------------------------------------------------
# 5. CORRELATION ANALYSIS
# --------------------------------------------------

print("\nCorrelation analysis:")

for i in range(len(cluster_features)):
    for j in range(i + 1, len(cluster_features)):
        correlation = np.corrcoef(
            cluster_data[:, i],
            cluster_data[:, j]
        )[0, 1]

        print(
            cluster_features[i],
            "vs",
            cluster_features[j],
            "=",
            round(float(correlation), 4)
        )

# --------------------------------------------------
# 6. RIDGE AND LASSO SPEND PREDICTION
# --------------------------------------------------

spend_target = np.array([
    number(row["monthly_recharge_inr"])
    for row in rows
])

spend_features = [
    "tenure_months",
    "age",
    "add_on_count",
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

spend_X = np.array([
    [number(row.get(col)) for col in spend_features]
    for row in rows
], dtype=float)

valid = ~np.isnan(spend_target)
spend_X = spend_X[valid]
spend_y = spend_target[valid]

# Median imputation
feature_medians = np.nanmedian(spend_X, axis=0)
missing_rows, missing_cols = np.where(np.isnan(spend_X))
spend_X[missing_rows, missing_cols] = feature_medians[missing_cols]

X_train, X_test, y_train, y_test = train_test_split(
    spend_X,
    spend_y,
    test_size=0.20,
    random_state=42
)

spend_scaler = StandardScaler()
X_train_scaled = spend_scaler.fit_transform(X_train)
X_test_scaled = spend_scaler.transform(X_test)

models = {
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=0.1, max_iter=10000)
}

print("\nSpend prediction results:")

for name, model in models.items():

    model.fit(X_train_scaled, y_train)
    predictions = model.predict(X_test_scaled)

    print(
        name,
        "| MAE:", round(mean_absolute_error(y_test, predictions), 2),
        "| R2:", round(r2_score(y_test, predictions), 4)
    )

    # Check coefficient stability across five folds
    fold = KFold(n_splits=5, shuffle=True, random_state=42)
    coefficients = []

    for train_index, val_index in fold.split(spend_X):

        fold_scaler = StandardScaler()

        fold_train = fold_scaler.fit_transform(
            spend_X[train_index]
        )

        fold_val = fold_scaler.transform(
            spend_X[val_index]
        )

        fold_model = type(model)(**model.get_params())
        fold_model.fit(fold_train, spend_y[train_index])

        coefficients.append(fold_model.coef_)

    coefficient_std = np.std(coefficients, axis=0)

    print(
        name,
        "| Mean coefficient variation:",
        round(float(np.mean(coefficient_std)), 4)
    )

# --------------------------------------------------
# 7. RETENTION PRIORITY USING CHURN MODEL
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

X_all = []

for row in rows:
    converted = []

    for index, col in enumerate(feature_names):
        value = str(row.get(col, "")).strip()

        if index < len(numeric_features):
            converted.append(number(value))
        else:
            converted.append(value if value else np.nan)

    X_all.append(converted)

X_all = np.array(X_all, dtype=object)

bundle = joblib.load(OUTPUT / "churn_model.joblib")
churn_model = bundle["pipeline"]

churn_probabilities = churn_model.predict_proba(X_all)[:, 1]

priority_rows = []

for index, row in enumerate(rows):

    probability = float(churn_probabilities[index])
    recharge = number(row["monthly_recharge_inr"])

    if np.isnan(recharge):
        recharge = 0.0

    expected_risk = probability * recharge

    if probability >= 0.70:
        tier = "High"
        action = "Urgent personal retention call"
    elif probability >= 0.40:
        tier = "Medium"
        action = "Send suitable retention offer"
    else:
        tier = "Low"
        action = "Continue regular engagement"

    priority_rows.append({
        "subscriber_id": row["subscriber_id"],
        "churn_probability": probability,
        "monthly_recharge_inr": recharge,
        "expected_revenue_at_risk": expected_risk,
        "priority_tier": tier,
        "recommended_action": action,
        "segment_name": segment_names[int(best_labels[index])]
    })

priority_rows.sort(
    key=lambda item: item["expected_revenue_at_risk"],
    reverse=True
)

# Save top 15 subscribers
priority_file = OUTPUT / "retention_priority.csv"

with open(priority_file, "w", encoding="utf-8", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(priority_rows[0].keys())
    )

    writer.writeheader()
    writer.writerows(priority_rows[:15])

print("\nSaved:", priority_file)
print("Top 15 retention priorities generated.")

print("\nPART C COMPLETED!")
