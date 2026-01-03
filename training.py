import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# -------------------------------------------------------------------
# 1. READ DATA
# -------------------------------------------------------------------

df = pd.read_csv("./churn_data_check.csv")

# -------------------------------------------------------------------
# 1. BASIC FEATURE ENGINEERING (minimal, intentional)
# -------------------------------------------------------------------

# Assumes `df` is already loaded from synthetic data generator

# Map volume trend to ordinal values so the model understands directionality
# This is business-meaningful and easy to explain in the UI (↓ → ↑)
volume_trend_map = {
    "Decreasing": -1,
    "Stable": 0,
    "Increasing": 1
}
df["volume_trend_3m"] = df["volume_trend_3m"].map(volume_trend_map)

# Ensure ratio-based features stay within valid bounds
df["enforcement_conversion_rate"] = df["enforcement_conversion_rate"].clip(0, 1)
df["customer_action_rate"] = df["customer_action_rate"].clip(0, 1)

# Log-transform revenue to handle skew and stabilize linear models
# Original revenue is retained elsewhere for UI display if needed
df["log_monthly_revenue"] = np.log1p(df["monthly_revenue"])


# -------------------------------------------------------------------
# 2. FEATURE / TARGET SPLIT
# -------------------------------------------------------------------

# Target: churn in the *subsequent* month
y = df["churned"]

# Drop raw revenue (use log version instead) and target
X = df.drop(columns=["churned", "monthly_revenue"])

# -------------------------------------------------------------------
# 3. TRAIN / VALIDATION / TEST SPLIT
# -------------------------------------------------------------------

# First split: Train (60%) vs Temp (40%)
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.4,
    stratify=y,           # Maintain churn distribution
    random_state=42
)

# Second split: Validation (20%) vs Test (20%)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.5,
    stratify=y_temp,
    random_state=42
)

# -------------------------------------------------------------------
# 4. ENCODING + SCALING PIPELINE
# -------------------------------------------------------------------

# Categorical features that require encoding
categorical_features = ["contract_type"]

# All remaining features are numeric
numeric_features = [col for col in X_train.columns if col not in categorical_features]

# ColumnTransformer ensures:
# - Numeric features are standardized
# - Categorical features are one-hot encoded
# - All transformations are applied consistently at inference time
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# -------------------------------------------------------------------
# 5. MODEL DEFINITION
# -------------------------------------------------------------------

# Logistic Regression is intentionally chosen:
# - Interpretable coefficients
# - Stable for production
# - Works well with SHAP
model = LogisticRegression(
    max_iter=1000,
    solver="lbfgs"
)

# -------------------------------------------------------------------
# 6. FULL TRAINING PIPELINE
# -------------------------------------------------------------------

# Pipeline guarantees:
# - No data leakage
# - Identical transformations in train / val / test / prod
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])

# Train model
pipeline.fit(X_train, y_train)

# -------------------------------------------------------------------
# 7. VALIDATION CHECK (no tuning yet)
# -------------------------------------------------------------------

# Predict churn probabilities on validation set
val_probs = pipeline.predict_proba(X_val)[:, 1]

# ROC-AUC is appropriate for imbalanced churn problems
val_auc = roc_auc_score(y_val, val_probs)

print(f"Validation ROC-AUC: {val_auc:.3f}")


# -------------------------------------------------------------------
# 8. TEST SET (for final reporting later)
# -------------------------------------------------------------------

test_probs = pipeline.predict_proba(X_test)[:, 1]
test_auc = roc_auc_score(y_test, test_probs)

print(f"Test ROC-AUC: {test_auc:.3f}")

# -------------------------------------------------------------------
# 9. SAVE TEST SET BACK WITH PROBS FOR UI
# -------------------------------------------------------------------

scored_df = X_test.copy()
scored_df["churn_risk"] = test_probs

# Simple risk buckets (UI-friendly)
def bucket(p):
    if p >= 0.7:
        return "High"
    elif p >= 0.4:
        return "Medium"
    return "Low"

scored_df["risk_bucket"] = scored_df["churn_risk"].apply(bucket)

# Pick a subset for demo UI
scored_df = scored_df.sample(50, random_state=42)
scored_df.reset_index(drop=True, inplace=True)

scored_df["churn_risk_pct"] = (scored_df["churn_risk"] * 100).round(0).astype(int)
    
trend_label_map = {
    1: "Increasing",
    0: "Stable",
    -1: "Decreasing"
}

scored_df["volume_trend_label"] = scored_df["volume_trend_3m"].map(trend_label_map)

scored_df.to_csv("ui_data.csv", index=False)

