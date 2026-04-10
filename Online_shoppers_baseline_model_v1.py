"""
Baseline modeling script for the Online Shoppers Purchasing Intention dataset.

What this script does:
1. Loads the model-ready dataset
2. Splits features and target
3. Performs train-test split with stratification
4. Trains a Random Forest baseline model
5. Evaluates the model
6. Extracts feature importance
7. Creates abandonment-risk scores and bands
8. Maps each risk band to a suggested next-best action
9. Exports useful output files for the team

Expected input file:
- online_shoppers_intention_model_ready.csv

Optional:
- Place this script in the same folder as the CSV file, or update DATA_PATH below.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split


# =========================
# 1) CONFIG
# =========================
DATA_PATH = Path("/mnt/data/online_shoppers_intention_model_ready.csv")
OUTPUT_DIR = Path("/mnt/data/online_shoppers_model_outputs")
TARGET_COL = "Revenue"
TEST_SIZE = 0.20
RANDOM_STATE = 42

# Risk thresholds based on abandonment probability
HIGH_RISK_THRESHOLD = 0.70
MEDIUM_RISK_THRESHOLD = 0.40


# =========================
# 2) HELPERS
# =========================
def ensure_output_dir(path: Path) -> None:
    """Create output directory if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)


def validate_input(df: pd.DataFrame, target_col: str) -> None:
    """Validate that the target exists and is binary."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    unique_vals = sorted(df[target_col].dropna().unique().tolist())
    if unique_vals not in ([0, 1], [0], [1]):
        raise ValueError(
            f"Target column '{target_col}' must be binary 0/1. Found: {unique_vals}"
        )


def risk_level(abandonment_probability: float) -> str:
    """Map abandonment probability to Low / Medium / High risk."""
    if abandonment_probability >= HIGH_RISK_THRESHOLD:
        return "High"
    if abandonment_probability >= MEDIUM_RISK_THRESHOLD:
        return "Medium"
    return "Low"


def next_best_action(row: pd.Series) -> str:
    """
    Simple rule-based next best action for demo purposes.

    This uses a few intuitive columns if present. If a specific column does not
    exist in the model-ready dataset, the logic still falls back safely.
    """
    risk = row["abandonment_risk_level"]

    product_related = row.get("ProductRelated", 0)
    product_related_duration = row.get("ProductRelated_Duration", 0)
    page_values = row.get("PageValues", 0)
    exit_rates = row.get("ExitRates", 0)
    bounce_rates = row.get("BounceRates", 0)

    returning_visitor = 0
    # Check for common one-hot visitor type columns
    for col in ["VisitorType_Returning_Visitor", "VisitorType_RETURNING_VISITOR", "VisitorType_Returning Visitor"]:
        if col in row.index:
            returning_visitor = row.get(col, 0)
            break

    if risk == "High":
        if exit_rates > 0.15 and page_values < 5:
            return "Recommend a cheaper or top-rated alternative product"
        if product_related_duration < 50:
            return "Show a simpler product option with clear benefits"
        if bounce_rates > 0.10:
            return "Display reassurance messaging, reviews, or best-seller suggestions"
        return "Trigger a recovery offer and suggest a similar product"

    if risk == "Medium":
        if returning_visitor == 1 and product_related > 20:
            return "Recommend a complementary product or bundle"
        if page_values > 10:
            return "Recommend a similar product with social proof"
        return "Show personalized suggestions based on browsing intent"

    # Low risk
    if page_values > 15:
        return "Offer bundle or premium upsell recommendation"
    return "Offer add-on product or continue normal purchase flow"


def print_section(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# =========================
# 3) LOAD DATA
# =========================
print_section("LOADING DATA")
df = pd.read_csv(DATA_PATH)
print(f"Dataset loaded from: {DATA_PATH}")
print(f"Shape: {df.shape}")

validate_input(df, TARGET_COL)

# Separate features and target
X = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL]

print(f"Number of features: {X.shape[1]}")
print(f"Target distribution:\n{y.value_counts(normalize=True).rename('proportion')}")


# =========================
# 4) TRAIN-TEST SPLIT
# =========================
print_section("TRAIN-TEST SPLIT")
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

print(f"X_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"y_train distribution:\n{y_train.value_counts(normalize=True).rename('proportion')}")
print(f"y_test distribution:\n{y_test.value_counts(normalize=True).rename('proportion')}")


# =========================
# 5) TRAIN MODEL
# =========================
print_section("TRAINING RANDOM FOREST BASELINE")
model = RandomForestClassifier(
    n_estimators=200,
    random_state=RANDOM_STATE,
    class_weight="balanced",
    n_jobs=-1,
)
model.fit(X_train, y_train)

print("Model training completed.")


# =========================
# 6) EVALUATE MODEL
# =========================
print_section("EVALUATION")
y_pred = model.predict(X_test)
y_proba_purchase = model.predict_proba(X_test)[:, 1]
y_proba_abandonment = 1 - y_proba_purchase

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, zero_division=0)

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-score : {f1:.4f}")
print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(report)


# =========================
# 7) FEATURE IMPORTANCE
# =========================
print_section("FEATURE IMPORTANCE")
feature_importance = pd.DataFrame(
    {
        "Feature": X.columns,
        "Importance": model.feature_importances_,
    }
).sort_values(by="Importance", ascending=False)

print(feature_importance.head(15).to_string(index=False))


# =========================
# 8) CREATE DEMO-FRIENDLY OUTPUT
# =========================
print_section("CREATING DEMO OUTPUTS")
results_df = X_test.copy().reset_index(drop=True)
results_df["actual_revenue"] = y_test.reset_index(drop=True)
results_df["predicted_revenue"] = y_pred
results_df["purchase_probability"] = y_proba_purchase
results_df["abandonment_probability"] = y_proba_abandonment
results_df["abandonment_risk_level"] = results_df["abandonment_probability"].apply(risk_level)
results_df["next_best_action"] = results_df.apply(next_best_action, axis=1)

# Simple explanation string using a few intuitive columns
def explanation_text(row: pd.Series) -> str:
    reasons = []

    if row.get("ExitRates", 0) > 0.15:
        reasons.append("high exit rate")
    if row.get("BounceRates", 0) > 0.10:
        reasons.append("high bounce rate")
    if row.get("PageValues", 0) < 5:
        reasons.append("low page value")
    if row.get("ProductRelated_Duration", 0) < 50:
        reasons.append("short product engagement")
    if row.get("ProductRelated", 0) < 10:
        reasons.append("low product exploration")

    if not reasons:
        reasons.append("balanced session behavior")

    return ", ".join(reasons[:3])

results_df["risk_explanation"] = results_df.apply(explanation_text, axis=1)

risk_summary = (
    results_df["abandonment_risk_level"]
    .value_counts()
    .rename_axis("RiskLevel")
    .reset_index(name="Count")
)

performance_summary = pd.DataFrame(
    {
        "Metric": ["Accuracy", "Precision", "Recall", "F1-score"],
        "Value": [accuracy, precision, recall, f1],
    }
)

top_features = feature_importance.head(10).copy()


# =========================
# 9) EXPORT FILES
# =========================
print_section("EXPORTING FILES")
ensure_output_dir(OUTPUT_DIR)

results_csv = OUTPUT_DIR / "test_predictions_with_risk_and_actions.csv"
features_csv = OUTPUT_DIR / "feature_importance.csv"
metrics_csv = OUTPUT_DIR / "model_performance_summary.csv"
risk_csv = OUTPUT_DIR / "risk_level_summary.csv"
excel_path = OUTPUT_DIR / "baseline_model_results_pack.xlsx"
model_info_json = OUTPUT_DIR / "model_run_info.json"

results_df.to_csv(results_csv, index=False)
feature_importance.to_csv(features_csv, index=False)
performance_summary.to_csv(metrics_csv, index=False)
risk_summary.to_csv(risk_csv, index=False)

with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
    performance_summary.to_excel(writer, sheet_name="Performance Summary", index=False)
    feature_importance.to_excel(writer, sheet_name="Feature Importance", index=False)
    top_features.to_excel(writer, sheet_name="Top 10 Features", index=False)
    risk_summary.to_excel(writer, sheet_name="Risk Summary", index=False)
    results_df.head(200).to_excel(writer, sheet_name="Predictions Sample", index=False)

run_info = {
    "data_path": str(DATA_PATH),
    "output_dir": str(OUTPUT_DIR),
    "target_column": TARGET_COL,
    "test_size": TEST_SIZE,
    "random_state": RANDOM_STATE,
    "model": "RandomForestClassifier",
    "model_params": {
        "n_estimators": 200,
        "class_weight": "balanced",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    },
    "risk_thresholds": {
        "high": HIGH_RISK_THRESHOLD,
        "medium": MEDIUM_RISK_THRESHOLD,
        "low": f"< {MEDIUM_RISK_THRESHOLD}",
    },
    "dataset_shape": {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
    },
}

with open(model_info_json, "w", encoding="utf-8") as f:
    json.dump(run_info, f, indent=2)

print(f"Saved: {results_csv}")
print(f"Saved: {features_csv}")
print(f"Saved: {metrics_csv}")
print(f"Saved: {risk_csv}")
print(f"Saved: {excel_path}")
print(f"Saved: {model_info_json}")

print_section("DONE")
print("Baseline modeling pipeline completed successfully.")
print("Use the Excel pack and CSV outputs for your presentation and dashboard work.")
