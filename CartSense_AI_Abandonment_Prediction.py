# %% [markdown]
# # CartSense AI — Cart Abandonment Prediction (Project 1)
#
# **Baseline modelling script for the Online Shoppers Purchasing Intention dataset.**
#
# What this script does:
# 1. Loads the model-ready dataset
# 2. Splits features and target
# 3. Performs train-test split with stratification
# 4. Trains a Random Forest baseline model
# 5. Evaluates the model (with cross-validation)
# 6. Extracts feature importance
# 7. Creates abandonment-risk scores and bands
# 8. Visualises key results
# 9. Exports useful output files for the team
#
# Expected input file:
# - `online_shoppers_preprocessed.csv`
#
# Place this notebook in the **same folder** as the CSV file, or update
# `DATA_PATH` in the CONFIG cell below.
#
# ---
#
# ### Quick Glossary (for beginners)
#
# | Term | Meaning |
# |---|---|
# | **Feature** | An input column the model uses to make predictions (e.g. PageValues, ExitRates) |
# | **Target** | The column we want to predict — here it is `Revenue` (1 = bought, 0 = did not buy) |
# | **Training set** | Data the model learns from (80 %) |
# | **Test set** | Data held back to check the model's accuracy (20 %) |
# | **Class imbalance** | When one outcome is much more common than the other (here ~84 % didn't buy) |
# | **Abandonment probability** | 1 minus the purchase probability — how likely a user is to leave without buying |

# %% [markdown]
# # =========================
# # 0) SETTING UP THE ENVIRONMENT
# # =========================

# %%
# Install necessary libraries
# (If already installed, this simply confirms they are present.)
# After a FRESH install you may need to restart the kernel once: Kernel → Restart.

%pip install numpy pandas scikit-learn matplotlib seaborn openpyxl

# %%
# Setting up the environment and importing necessary libraries

import json                       # Save run config as structured text
from pathlib import Path          # Handle file paths (works on Windows, Mac, Linux)
import warnings                   # Suppress noisy warning messages

import numpy as np                # Numerical array operations
import pandas as pd               # Data tables — like Excel in Python

# --- scikit-learn: the core ML toolkit ---
from sklearn.ensemble import RandomForestClassifier       # The model we train
from sklearn.model_selection import (
    train_test_split,             # Split data into train / test sets
    cross_val_score,              # K-fold cross-validation for robustness check
)
from sklearn.metrics import (
    accuracy_score,               # % of correct predictions overall
    classification_report,        # Full per-class metrics table
    confusion_matrix,             # 2×2 grid of correct/wrong predictions
    precision_score,              # Of predicted buyers, how many truly bought?
    recall_score,                 # Of actual buyers, how many did we catch?
    f1_score,                     # Harmonic mean of precision & recall
    roc_auc_score,                # Area Under ROC Curve (overall quality)
    roc_curve,                    # Data points to plot the ROC curve
    precision_recall_curve,       # Data points for Precision-Recall curve
    average_precision_score,      # Summary score for Precision-Recall curve
)

# --- Visualisation ---
import matplotlib.pyplot as plt   # Chart / plot creation
import seaborn as sns             # Prettier statistical charts

# Keep output clean
warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["font.size"] = 12

print("All libraries imported successfully.")

# %% [markdown]
# # =========================
# # 1) CONFIG
# # =========================

# %%
# -------------------------------------------------------------------
# DATA_PATH    — path to the CSV dataset file
# OUTPUT_DIR   — folder where all outputs will be saved
# TARGET_COL   — the column we predict ("Revenue")
# TEST_SIZE    — fraction of data held out for testing (0.20 = 20 %)
# RANDOM_STATE — seed so results are identical every run
#
# Risk thresholds:
#   abandonment_probability ≥ 0.70  →  "High"   risk
#   abandonment_probability ≥ 0.40  →  "Medium"  risk
#   below 0.40                      →  "Low"     risk
# -------------------------------------------------------------------

DATA_PATH = Path("online_shoppers_preprocessed.csv")
OUTPUT_DIR = Path("cartsense_prediction_outputs")
TARGET_COL = "Revenue"
TEST_SIZE = 0.20
RANDOM_STATE = 42

# Risk thresholds based on abandonment probability
HIGH_RISK_THRESHOLD = 0.70
MEDIUM_RISK_THRESHOLD = 0.40

print("Config set.")
print(f"  DATA_PATH         : {DATA_PATH}")
print(f"  OUTPUT_DIR        : {OUTPUT_DIR}")
print(f"  TARGET_COL        : {TARGET_COL}")
print(f"  TEST_SIZE         : {TEST_SIZE}")
print(f"  RANDOM_STATE      : {RANDOM_STATE}")
print(f"  HIGH_RISK_THRESHOLD : {HIGH_RISK_THRESHOLD}")
print(f"  MEDIUM_RISK_THRESHOLD: {MEDIUM_RISK_THRESHOLD}")

# %% [markdown]
# # =========================
# # 2) HELPERS
# # =========================

# %%
def ensure_output_dir(path: Path) -> None:
    """Create output directory if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)


def validate_input(df: pd.DataFrame, target_col: str) -> None:
    """Validate that the target column exists and is binary (0 / 1)."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    unique_vals = sorted(df[target_col].dropna().unique().tolist())
    if unique_vals not in ([0, 1], [0], [1]):
        raise ValueError(
            f"Target column '{target_col}' must be binary 0/1. Found: {unique_vals}"
        )


def risk_level(abandonment_probability: float) -> str:
    """
    Map an abandonment probability to a human-readable risk label.

    Examples:
        0.85  →  "High"     (very likely to leave without buying)
        0.55  →  "Medium"   (on the fence)
        0.20  →  "Low"      (likely to complete the purchase)
    """
    if abandonment_probability >= HIGH_RISK_THRESHOLD:
        return "High"
    if abandonment_probability >= MEDIUM_RISK_THRESHOLD:
        return "Medium"
    return "Low"


def explanation_text(row: pd.Series) -> str:
    """
    Build a short plain-English string explaining WHY a session was
    flagged at its risk level.  Shows up to 3 reasons.

    This is useful for dashboards — it tells the business user what
    behavioural signals contributed to the risk score.
    """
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


def print_section(title: str) -> None:
    """Print a formatted section header to keep console output readable."""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


print("Helper functions defined.")

# %% [markdown]
# # =========================
# # 3) LOAD DATA
# # =========================

# %%
print_section("LOADING DATA")

# Read the CSV file into a pandas DataFrame
# encoding="latin1" handles the BOM (byte-order mark) that sometimes
# appears when the file was saved from Excel on Windows.
df = pd.read_csv(DATA_PATH, encoding="latin1")

# Fix BOM character in the first column name if present.
# BOM = invisible character sometimes prepended by Excel when saving CSV.
# It can appear as "\ufeff" (UTF-8) or as "ï»¿" (latin1-decoded UTF-8 BOM).
if df.columns[0].startswith("\ufeff") or df.columns[0].startswith("ï»¿"):
    df.columns = [col.replace("\ufeff", "").replace("ï»¿", "") for col in df.columns]
    print("(Fixed BOM character in column names)")

print(f"Dataset loaded from: {DATA_PATH}")
print(f"Shape: {df.shape}")

# Check the target column is valid
validate_input(df, TARGET_COL)

# Separate features (X) and target (y)
X = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL]

print(f"Number of features: {X.shape[1]}")
print(f"Target distribution:\n{y.value_counts(normalize=True).rename('proportion')}")

# --- IMPROVEMENT: show a quick data preview ---
print(f"\nMissing values : {df.isnull().sum().sum()}")
print(f"Duplicate rows : {df.duplicated().sum()}")
print("\nFirst 5 rows:")
df.head()

# %% [markdown]
# ### IMPROVEMENT — Target Class Visualisation
# The originals only printed numbers. A chart makes the class imbalance
# immediately obvious — important for understanding why we use `class_weight="balanced"`.

# %%
# --- Visualise target distribution (class imbalance) ---
ensure_output_dir(OUTPUT_DIR)

target_counts = y.value_counts()
target_pct = y.value_counts(normalize=True) * 100

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Bar chart
colors = ["#e74c3c", "#27ae60"]
bars = axes[0].bar(["No Purchase (0)", "Purchase (1)"], target_counts.values,
                   color=colors, edgecolor="black", linewidth=0.7)
axes[0].set_title("Purchase vs. No Purchase", fontsize=14, fontweight="bold")
axes[0].set_ylabel("Number of Sessions")
for bar, count, pct in zip(bars, target_counts.values, target_pct.values):
    axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 120,
                 f"{count:,}\n({pct:.1f}%)", ha="center", fontsize=11, fontweight="bold")

# Pie chart
axes[1].pie(target_counts, labels=["No Purchase", "Purchase"], colors=colors,
            autopct="%1.1f%%", startangle=90, textprops={"fontsize": 12},
            explode=(0, 0.05), shadow=True)
axes[1].set_title("Class Distribution", fontsize=14, fontweight="bold")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "01_target_distribution.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"Chart saved → {OUTPUT_DIR / '01_target_distribution.png'}")

# %% [markdown]
# ### IMPROVEMENT — Feature Distributions (Buyers vs. Non-Buyers)
# Comparing distributions helps us understand WHAT separates buyers from non-buyers.

# %%
# --- Feature distributions: buyers vs non-buyers ---
plot_features = [
    "PageValues", "ExitRates", "BounceRates",
    "ProductRelated_Duration", "ProductRelated", "Administrative_Duration",
]

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for i, feat in enumerate(plot_features):
    ax = axes[i]
    df[df[TARGET_COL] == 0][feat].hist(bins=40, alpha=0.6, ax=ax,
                                        color="#e74c3c", label="No Purchase")
    df[df[TARGET_COL] == 1][feat].hist(bins=40, alpha=0.6, ax=ax,
                                        color="#27ae60", label="Purchase")
    ax.set_title(feat, fontsize=13, fontweight="bold")
    ax.set_xlabel(feat)
    ax.set_ylabel("Count")
    ax.legend(fontsize=9)

plt.suptitle("Feature Distributions: Buyers (green) vs. Non-Buyers (red)",
             fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "02_feature_distributions.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"Chart saved → {OUTPUT_DIR / '02_feature_distributions.png'}")

# %% [markdown]
# ### IMPROVEMENT — Correlation Heatmap
# Shows which features relate to each other and — most importantly — to Revenue.

# %%
# --- Correlation heatmap ---
key_features = [
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues",
    "SpecialDay", "Weekend", "Revenue",
]
key_features = [f for f in key_features if f in df.columns]

corr_matrix = df[key_features].corr()

plt.figure(figsize=(12, 9))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, vmin=-1, vmax=1, linewidths=0.5, square=True)
plt.title("Feature Correlation Heatmap", fontsize=16, fontweight="bold", pad=15)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "03_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"Chart saved → {OUTPUT_DIR / '03_correlation_heatmap.png'}")

# %% [markdown]
# # =========================
# # 4) TRAIN-TEST SPLIT
# # =========================

# %%
print_section("TRAIN-TEST SPLIT")

# stratify=y ensures that both the training and test sets keep the same
# ratio of buyers to non-buyers as the full dataset.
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

# %% [markdown]
# # =========================
# # 5) TRAIN MODEL
# # =========================

# %%
print_section("TRAINING RANDOM FOREST BASELINE")

# RandomForestClassifier builds many decision trees and combines their votes.
#   n_estimators=200       → build 200 trees
#   class_weight="balanced"→ pay more attention to the minority class (buyers)
#   random_state=42        → reproducibility (same result every run)
#   n_jobs=-1              → use all available CPU cores for speed
model = RandomForestClassifier(
    n_estimators=200,
    random_state=RANDOM_STATE,
    class_weight="balanced",
    n_jobs=-1,
)
model.fit(X_train, y_train)

print("Model training completed.")
print(f"  Trees built      : {model.n_estimators}")
print(f"  Features per tree: {model.max_features}")
print(f"  Training samples : {X_train.shape[0]:,}")

# %% [markdown]
# ### IMPROVEMENT — 5-Fold Cross-Validation
# Cross-validation checks whether the model performs CONSISTENTLY across
# different random subsets of the data, not just our one lucky split.

# %%
print_section("CROSS-VALIDATION (5-Fold)")

print("Running 5-fold cross-validation on the training set...")
cv_accuracy = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
cv_f1       = cross_val_score(model, X_train, y_train, cv=5, scoring="f1")
cv_roc_auc  = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc")

print(f"\n  {'Metric':<12s}  {'Mean':>8s}  {'Std':>8s}  {'Min':>8s}  {'Max':>8s}")
print(f"  {'-'*12}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*8}")
for name, scores in [("Accuracy", cv_accuracy), ("F1-Score", cv_f1), ("ROC-AUC", cv_roc_auc)]:
    print(f"  {name:<12s}  {scores.mean():>8.4f}  {scores.std():>8.4f}"
          f"  {scores.min():>8.4f}  {scores.max():>8.4f}")

print("\n  Low standard deviation → model generalises well (not just lucky).")

# %% [markdown]
# # =========================
# # 6) EVALUATE MODEL
# # =========================

# %%
print_section("EVALUATION")

# --- Predictions ---
y_pred = model.predict(X_test)                         # Hard labels: 0 or 1
y_proba_purchase = model.predict_proba(X_test)[:, 1]   # Probability of Revenue = 1
y_proba_abandonment = 1 - y_proba_purchase              # Probability of NOT buying

# --- Metrics ---
accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall    = recall_score(y_test, y_pred, zero_division=0)
f1        = f1_score(y_test, y_pred, zero_division=0)
roc_auc   = roc_auc_score(y_test, y_proba_purchase)            # IMPROVEMENT: added
avg_prec  = average_precision_score(y_test, y_proba_purchase)   # IMPROVEMENT: added
cm        = confusion_matrix(y_test, y_pred)
report    = classification_report(y_test, y_pred, zero_division=0,
                                  target_names=["No Purchase (0)", "Purchase (1)"])

# Print all metrics
print(f"Accuracy          : {accuracy:.4f}")
print(f"Precision         : {precision:.4f}")
print(f"Recall            : {recall:.4f}")
print(f"F1-score          : {f1:.4f}")
print(f"ROC-AUC           : {roc_auc:.4f}")      # IMPROVEMENT: added
print(f"Avg Precision (PR): {avg_prec:.4f}")      # IMPROVEMENT: added

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(report)

# %% [markdown]
# ### IMPROVEMENT — Confusion Matrix Heatmap + ROC Curve
# The original only printed the raw confusion matrix numbers.
# A heatmap and ROC curve make the results much easier to interpret.

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# --- Left: Confusion Matrix Heatmap ---
sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues",
            xticklabels=["No Purchase", "Purchase"],
            yticklabels=["No Purchase", "Purchase"],
            ax=axes[0], annot_kws={"size": 16}, linewidths=0.8)
axes[0].set_title("Confusion Matrix", fontsize=14, fontweight="bold")
axes[0].set_xlabel("Predicted Label", fontsize=12)
axes[0].set_ylabel("Actual Label", fontsize=12)

# --- Right: ROC Curve ---
fpr, tpr, _ = roc_curve(y_test, y_proba_purchase)
axes[1].plot(fpr, tpr, color="#2980b9", lw=2.5,
             label=f"Random Forest  (AUC = {roc_auc:.3f})")
axes[1].plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle="--",
             label="Random Guessing (AUC = 0.500)")
axes[1].fill_between(fpr, tpr, alpha=0.1, color="#2980b9")
axes[1].set_xlabel("False Positive Rate", fontsize=12)
axes[1].set_ylabel("True Positive Rate (Recall)", fontsize=12)
axes[1].set_title("ROC Curve", fontsize=14, fontweight="bold")
axes[1].legend(loc="lower right", fontsize=11)
axes[1].set_xlim([0, 1]); axes[1].set_ylim([0, 1.02])

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "04_confusion_matrix_roc.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"Chart saved → {OUTPUT_DIR / '04_confusion_matrix_roc.png'}")

# %% [markdown]
# ### IMPROVEMENT — Precision-Recall Curve
# For imbalanced datasets the PR curve is often more informative than the
# ROC curve because it focuses on performance for the minority class.

# %%
prec_vals, rec_vals, _ = precision_recall_curve(y_test, y_proba_purchase)

plt.figure(figsize=(8, 6))
plt.plot(rec_vals, prec_vals, color="#e67e22", lw=2.5,
         label=f"Random Forest  (AP = {avg_prec:.3f})")
plt.axhline(y=y_test.mean(), color="gray", linestyle="--", lw=1.5,
            label=f"Baseline (prevalence = {y_test.mean():.3f})")
plt.fill_between(rec_vals, prec_vals, alpha=0.1, color="#e67e22")
plt.xlabel("Recall", fontsize=12)
plt.ylabel("Precision", fontsize=12)
plt.title("Precision-Recall Curve", fontsize=14, fontweight="bold")
plt.legend(fontsize=11)
plt.xlim([0, 1]); plt.ylim([0, 1.02])
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "05_precision_recall_curve.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"Chart saved → {OUTPUT_DIR / '05_precision_recall_curve.png'}")

# %% [markdown]
# # =========================
# # 7) FEATURE IMPORTANCE
# # =========================

# %%
print_section("FEATURE IMPORTANCE")

feature_importance = pd.DataFrame(
    {
        "Feature": X.columns,
        "Importance": model.feature_importances_,
    }
).sort_values(by="Importance", ascending=False)

print(feature_importance.head(15).to_string(index=False))

# --- IMPROVEMENT: bar chart ---
top_features = feature_importance.head(10).copy()

plt.figure(figsize=(10, 7))
top_n = 15
top_df = feature_importance.head(top_n).sort_values("Importance")
colors_bar = plt.cm.viridis(np.linspace(0.25, 0.85, top_n))
plt.barh(range(top_n), top_df["Importance"], color=colors_bar,
         edgecolor="black", linewidth=0.5)
plt.yticks(range(top_n), top_df["Feature"], fontsize=11)
plt.xlabel("Importance Score", fontsize=12)
plt.title("Top 15 Feature Importances — Random Forest",
          fontsize=14, fontweight="bold")
for i, val in enumerate(top_df["Importance"]):
    plt.text(val + 0.003, i, f"{val:.4f}", va="center", fontsize=10)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "06_feature_importance.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"Chart saved → {OUTPUT_DIR / '06_feature_importance.png'}")

# %% [markdown]
# # =========================
# # 8) CREATE DEMO-FRIENDLY OUTPUT
# # =========================
#
# This section builds the scored results table that Project 2 (the
# recommendation engine) will consume. For each test session we produce:
# - `purchase_probability` — the model's estimated chance the user will buy
# - `abandonment_probability` — 1 minus purchase probability
# - `abandonment_risk_level` — High / Medium / Low label
# - `risk_explanation` — short plain-English reason for the risk level
#
# **Note:** the `next_best_action` column is NOT generated here — that
# belongs to Project 2 (Recommendation Engine).

# %%
print_section("CREATING DEMO OUTPUTS")

results_df = X_test.copy().reset_index(drop=True)
results_df["actual_revenue"] = y_test.reset_index(drop=True)
results_df["predicted_revenue"] = y_pred
results_df["purchase_probability"] = y_proba_purchase
results_df["abandonment_probability"] = y_proba_abandonment
results_df["abandonment_risk_level"] = results_df["abandonment_probability"].apply(risk_level)
results_df["risk_explanation"] = results_df.apply(explanation_text, axis=1)

# Summarise risk distribution
risk_summary = (
    results_df["abandonment_risk_level"]
    .value_counts()
    .reindex(["High", "Medium", "Low"])       # IMPROVEMENT: consistent order
    .fillna(0).astype(int)
    .rename_axis("RiskLevel")
    .reset_index(name="Count")
)
risk_summary["Percentage"] = (risk_summary["Count"] / risk_summary["Count"].sum() * 100).round(1)

performance_summary = pd.DataFrame(
    {
        "Metric": ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "Avg Precision"],
        "Value": [accuracy, precision, recall, f1, roc_auc, avg_prec],
    }
)

# IMPROVEMENT: cross-validation summary table
cv_summary = pd.DataFrame(
    {
        "Metric": ["Accuracy", "F1-Score", "ROC-AUC"],
        "CV Mean": [cv_accuracy.mean(), cv_f1.mean(), cv_roc_auc.mean()],
        "CV Std": [cv_accuracy.std(), cv_f1.std(), cv_roc_auc.std()],
    }
)

print("Risk Level Distribution (Test Set):")
for _, r in risk_summary.iterrows():
    print(f"  {r['RiskLevel']:8s}: {r['Count']:>5,} sessions ({r['Percentage']}%)")

# IMPROVEMENT: show sample high-risk sessions
print("\nSample HIGH-risk sessions:")
high_risk = results_df[results_df["abandonment_risk_level"] == "High"].head(5)
for idx, row in high_risk.iterrows():
    bought = "YES" if row["actual_revenue"] == 1 else "No"
    print(f"  #{idx:<4}  Abandon prob: {row['abandonment_probability']:.1%}"
          f"   Bought: {bought:3s}   Why: {row['risk_explanation']}")

# %% [markdown]
# ### IMPROVEMENT — Risk Distribution Charts

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# --- Left: Risk Level Bar Chart ---
risk_colors = {"High": "#e74c3c", "Medium": "#f39c12", "Low": "#27ae60"}
bars = axes[0].bar(risk_summary["RiskLevel"], risk_summary["Count"],
                   color=[risk_colors[r] for r in risk_summary["RiskLevel"]],
                   edgecolor="black", linewidth=0.7)
axes[0].set_title("Abandonment Risk Level Distribution",
                  fontsize=14, fontweight="bold")
axes[0].set_ylabel("Number of Sessions")
for bar, (_, r) in zip(bars, risk_summary.iterrows()):
    axes[0].text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + max(risk_summary["Count"])*0.02,
                 f"{r['Count']:,}\n({r['Percentage']}%)",
                 ha="center", fontsize=11, fontweight="bold")

# --- Right: Abandonment Probability Histogram ---
axes[1].hist(results_df["abandonment_probability"], bins=40,
             color="#3498db", edgecolor="black", alpha=0.7, linewidth=0.5)
axes[1].axvline(HIGH_RISK_THRESHOLD, color="#e74c3c", ls="--", lw=2,
                label=f"High Risk >= {HIGH_RISK_THRESHOLD}")
axes[1].axvline(MEDIUM_RISK_THRESHOLD, color="#f39c12", ls="--", lw=2,
                label=f"Medium Risk >= {MEDIUM_RISK_THRESHOLD}")
axes[1].set_title("Abandonment Probability Distribution",
                  fontsize=14, fontweight="bold")
axes[1].set_xlabel("Abandonment Probability")
axes[1].set_ylabel("Number of Sessions")
axes[1].legend(fontsize=10)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "07_risk_distribution.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"Chart saved → {OUTPUT_DIR / '07_risk_distribution.png'}")

# %% [markdown]
# # =========================
# # 8b) VIEW OUTPUTS — Preview Before Exporting
# # =========================
#
# Before saving everything to files, let's inspect the key outputs
# so you can verify they look correct. This section displays:
# 1. Model Performance Summary
# 2. Cross-Validation Results
# 3. Top 10 Feature Importances
# 4. Risk Level Summary
# 5. Sample predictions (first 20 rows of the scored test set)

# %%
print_section("VIEWING OUTPUTS — Model Performance Summary")

# ---- 1. Performance metrics table ----
print("\n  Model Performance on Test Set:")
print("  " + "-" * 55)
metric_explanations = {
    "Accuracy":     "% of all predictions that were correct",
    "Precision":    "Of predicted buyers, what % actually bought",
    "Recall":       "Of actual buyers, what % did we catch",
    "F1-score":     "Balance between precision and recall",
    "ROC-AUC":      "Overall ranking quality (1.0 = perfect)",
    "Avg Precision": "Area under Precision-Recall curve",
}
for metric_name, metric_val in zip(
    ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "Avg Precision"],
    [accuracy, precision, recall, f1, roc_auc, avg_prec]
):
    expl = metric_explanations.get(metric_name, "")
    print(f"  {metric_name:18s}: {metric_val:.4f}   ({expl})")

print("\n  Confusion Matrix Breakdown:")
print(f"    True Negatives  (correctly predicted NO purchase) : {cm[0,0]:>5,}")
print(f"    False Positives (wrongly predicted purchase)      : {cm[0,1]:>5,}")
print(f"    False Negatives (missed actual buyers)            : {cm[1,0]:>5,}")
print(f"    True Positives  (correctly caught buyers)         : {cm[1,1]:>5,}")

# %%
print_section("VIEWING OUTPUTS — Cross-Validation Results")

# ---- 2. Cross-validation results ----
print("\n  5-Fold Cross-Validation (on training data):")
print("  " + "-" * 55)
print(f"  {'Metric':<14s}  {'Mean':>8s}  {'Std':>8s}  {'Min':>8s}  {'Max':>8s}")
print(f"  {'─'*14}  {'─'*8}  {'─'*8}  {'─'*8}  {'─'*8}")
for name, scores in [("Accuracy", cv_accuracy), ("F1-Score", cv_f1), ("ROC-AUC", cv_roc_auc)]:
    print(f"  {name:<14s}  {scores.mean():>8.4f}  {scores.std():>8.4f}"
          f"  {scores.min():>8.4f}  {scores.max():>8.4f}")
print("\n  Interpretation: Low Std means the model is stable across different data splits.")

# %%
print_section("VIEWING OUTPUTS — Top 10 Feature Importances")

# ---- 3. Feature importance table ----
print("\n  These are the features the model relies on most to make predictions.")
print("  Higher importance = stronger influence on the purchase/abandon decision.\n")
print(f"  {'Rank':<6s} {'Feature':<35s} {'Importance':>12s}  {'Bar':>20s}")
print(f"  {'─'*6} {'─'*35} {'─'*12}  {'─'*20}")
for rank, (_, row) in enumerate(feature_importance.head(10).iterrows(), 1):
    bar = "█" * int(row["Importance"] * 80)
    print(f"  {rank:<6d} {row['Feature']:<35s} {row['Importance']:>12.4f}  {bar}")

# %%
print_section("VIEWING OUTPUTS — Risk Level Summary")

# ---- 4. Risk level distribution ----
print("\n  How the test set users are distributed across risk levels:\n")
for _, r in risk_summary.iterrows():
    bar = "█" * int(r["Percentage"] * 0.6)
    print(f"  {r['RiskLevel']:8s}:  {r['Count']:>5,} sessions  ({r['Percentage']:>5.1f}%)  {bar}")
print(f"\n  Total test sessions: {risk_summary['Count'].sum():,}")

# %%
print_section("VIEWING OUTPUTS — Sample Predictions (First 20 Rows)")

# ---- 5. Preview of the scored predictions table ----
# Show only the most relevant columns so the table fits on screen.
preview_cols = [
    "PageValues", "ExitRates", "BounceRates",
    "ProductRelated", "ProductRelated_Duration",
    "actual_revenue", "predicted_revenue",
    "purchase_probability", "abandonment_probability",
    "abandonment_risk_level", "risk_explanation",
]
# Only include columns that exist (safety check)
preview_cols = [c for c in preview_cols if c in results_df.columns]

print("\n  Showing key columns for the first 20 test sessions.")
print("  Full table has", len(results_df.columns), "columns and",
      len(results_df), "rows — exported in the next step.\n")

# Display the table (in a notebook this renders as a nice HTML table)
results_df[preview_cols].head(20)

# %%
# --- Also print a text version for non-notebook environments ---
print(results_df[preview_cols].head(20).to_string(index=True))

print(f"\n  ... {len(results_df) - 20:,} more rows will be saved in the export step.")

# %% [markdown]
# # =========================
# # 9) EXPORT FILES
# # =========================

# %%
print_section("EXPORTING FILES")
ensure_output_dir(OUTPUT_DIR)

# Define output file paths
results_csv    = OUTPUT_DIR / "test_predictions_with_risk_scores.csv"
features_csv   = OUTPUT_DIR / "feature_importance.csv"
metrics_csv    = OUTPUT_DIR / "model_performance_summary.csv"
risk_csv       = OUTPUT_DIR / "risk_level_summary.csv"
cv_csv         = OUTPUT_DIR / "cross_validation_results.csv"          # IMPROVEMENT: added
excel_path     = OUTPUT_DIR / "abandonment_model_results_pack.xlsx"
model_info_json = OUTPUT_DIR / "model_run_info.json"

# --- Save CSV files ---
results_df.to_csv(results_csv, index=False)
feature_importance.to_csv(features_csv, index=False)
performance_summary.to_csv(metrics_csv, index=False)
risk_summary.to_csv(risk_csv, index=False)
cv_summary.to_csv(cv_csv, index=False)

# --- Save combined Excel workbook ---
with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
    performance_summary.to_excel(writer, sheet_name="Performance Summary", index=False)
    cv_summary.to_excel(writer, sheet_name="Cross Validation", index=False)   # IMPROVEMENT
    feature_importance.to_excel(writer, sheet_name="Feature Importance", index=False)
    top_features.to_excel(writer, sheet_name="Top 10 Features", index=False)
    risk_summary.to_excel(writer, sheet_name="Risk Summary", index=False)
    results_df.head(200).to_excel(writer, sheet_name="Predictions Sample", index=False)

# --- Save run config as JSON ---
run_info = {
    "project": "CartSense AI — Cart Abandonment Prediction (Project 1)",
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
    "test_results": {                                          # IMPROVEMENT: added
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "avg_precision": round(avg_prec, 4),
    },
    "cross_validation_5fold": {                                # IMPROVEMENT: added
        "accuracy_mean": round(cv_accuracy.mean(), 4),
        "f1_mean": round(cv_f1.mean(), 4),
        "roc_auc_mean": round(cv_roc_auc.mean(), 4),
    },
}

with open(model_info_json, "w", encoding="utf-8") as f:
    json.dump(run_info, f, indent=2)

print(f"Saved: {results_csv}")
print(f"Saved: {features_csv}")
print(f"Saved: {metrics_csv}")
print(f"Saved: {risk_csv}")
print(f"Saved: {cv_csv}")
print(f"Saved: {excel_path}")
print(f"Saved: {model_info_json}")

print_section("DONE")
print("Cart abandonment prediction pipeline completed successfully.")
print("Use the Excel pack and CSV outputs for your presentation and dashboard work.")
print(f"\nThe file '{results_csv.name}' contains risk scores that")
print("Project 2 (Recommendation Engine) will consume to generate next-best actions.")

# %% [markdown]
# # =========================
# # 10) FINAL SUMMARY
# # =========================
#
# A quick overview of everything — copy this into your pitch deck or README.

# %%
print_section("CARTSENSE AI — PROJECT 1 FINAL SUMMARY")

print(f"""
  PROJECT : CartSense AI — Cart Abandonment Prediction
  GOAL    : Predict whether an online shopper will leave without purchasing

  DATASET
    Source            : Online Shoppers Purchasing Intention
    Total sessions    : {df.shape[0]:,}
    Features          : {df.shape[1] - 1}
    Target            : Revenue (1 = bought, 0 = did not buy)
    Class balance     : {(y==0).sum():,} non-buyers ({(y==0).mean()*100:.1f}%)
                        vs {(y==1).sum():,} buyers ({(y==1).mean()*100:.1f}%)

  MODEL
    Algorithm         : Random Forest (200 trees, balanced class weights)
    Training samples  : {X_train.shape[0]:,}
    Test samples      : {X_test.shape[0]:,}

  TEST PERFORMANCE
    Accuracy          : {accuracy:.4f}
    Precision         : {precision:.4f}
    Recall            : {recall:.4f}
    F1-Score          : {f1:.4f}
    ROC-AUC           : {roc_auc:.4f}
    Avg Precision (PR): {avg_prec:.4f}

  CROSS-VALIDATION (5-Fold)
    Accuracy (mean)   : {cv_accuracy.mean():.4f}  +/- {cv_accuracy.std():.4f}
    F1-Score (mean)   : {cv_f1.mean():.4f}  +/- {cv_f1.std():.4f}
    ROC-AUC  (mean)   : {cv_roc_auc.mean():.4f}  +/- {cv_roc_auc.std():.4f}

  TOP 3 PREDICTIVE FEATURES
    1. {feature_importance.iloc[0]['Feature']:30s} ({feature_importance.iloc[0]['Importance']:.4f})
    2. {feature_importance.iloc[1]['Feature']:30s} ({feature_importance.iloc[1]['Importance']:.4f})
    3. {feature_importance.iloc[2]['Feature']:30s} ({feature_importance.iloc[2]['Importance']:.4f})

  RISK DISTRIBUTION (Test Set)
    High   : {risk_summary[risk_summary['RiskLevel']=='High']['Count'].values[0]:>5,} sessions ({risk_summary[risk_summary['RiskLevel']=='High']['Percentage'].values[0]}%)
    Medium : {risk_summary[risk_summary['RiskLevel']=='Medium']['Count'].values[0]:>5,} sessions ({risk_summary[risk_summary['RiskLevel']=='Medium']['Percentage'].values[0]}%)
    Low    : {risk_summary[risk_summary['RiskLevel']=='Low']['Count'].values[0]:>5,} sessions ({risk_summary[risk_summary['RiskLevel']=='Low']['Percentage'].values[0]}%)

  OUTPUT FILES SAVED TO: {OUTPUT_DIR}/
    - 5 CSV files   (predictions, features, metrics, risk, cross-val)
    - 1 Excel file   (multi-sheet workbook for presentations)
    - 1 JSON file    (run config for reproducibility)
    - 7 PNG charts   (for slides / dashboard)

  NEXT STEP → Project 2: Recommendation Engine
    The file "{results_csv.name}" contains the risk scores
    that Project 2 will use to generate next-best-action recommendations.
""")
