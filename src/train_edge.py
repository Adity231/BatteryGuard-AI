
import os
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# 1. Load healthy battery dataset
df = pd.read_csv("data/processed/clean_with_ecm.csv")
df = df.sort_values(["cycle", "time"]).reset_index(drop=True)

# 2. Define ML inputs and target
FEATURES = [
    "current",
    "temperature",
    "soc",
    "ecm_pred",
    "v_rc"
]

TARGET = "ecm_residual"

# 3. Chronological split by cycle
train_df = df[df["cycle"] <= 117].copy()
val_df = df[df["cycle"].between(118, 142)].copy()
test_df = df[df["cycle"].between(143, 168)].copy()

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_val = val_df[FEATURES]
y_val = val_df[TARGET]

X_test = test_df[FEATURES]
y_test = test_df[TARGET]

print("Dataset split:")
print("Training:", len(train_df), "samples")
print("Validation:", len(val_df), "samples")
print("Testing:", len(test_df), "samples")

# 4. Train Random Forest regressor
model = RandomForestRegressor(
    n_estimators=10,
    max_depth=4,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# 5. Evaluate ECM-only and Hybrid predictions
def evaluate(name, actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    print(f"\n{name}")
    print(f"MAE:  {mae:.6f} V")
    print(f"RMSE: {rmse:.6f} V")

    return {"MAE": float(mae), "RMSE": float(rmse)}

# Validation
val_residual_prediction = model.predict(X_val)

val_ecm_prediction = val_df["ecm_pred"].to_numpy()
val_hybrid_prediction = (
    val_ecm_prediction + val_residual_prediction
)
val_actual = val_df["voltage"].to_numpy()

val_ecm_metrics = evaluate(
    "Validation - ECM only",
    val_actual,
    val_ecm_prediction
)

val_hybrid_metrics = evaluate(
    "Validation - Hybrid",
    val_actual,
    val_hybrid_prediction
)

# 6. Calibrate threshold using healthy validation data
val_hybrid_error = np.abs(
    val_actual - val_hybrid_prediction
)

threshold = float(np.percentile(val_hybrid_error, 99))

print("\nHealthy validation P99 threshold:", threshold, "V")

# 7. Final independent test evaluation
test_residual_prediction = model.predict(X_test)

test_ecm_prediction = test_df["ecm_pred"].to_numpy()
test_hybrid_prediction = (
    test_ecm_prediction + test_residual_prediction
)
test_actual = test_df["voltage"].to_numpy()

test_ecm_metrics = evaluate(
    "Test - ECM only",
    test_actual,
    test_ecm_prediction
)

test_hybrid_metrics = evaluate(
    "Test - Hybrid",
    test_actual,
    test_hybrid_prediction
)

improvement = (
    (test_ecm_metrics["MAE"] - test_hybrid_metrics["MAE"])
    / test_ecm_metrics["MAE"]
) * 100

print(f"\nTest MAE improvement: {improvement:.2f}%")

# 8. Save model and threshold
os.makedirs("results", exist_ok=True)

joblib.dump(model, "results/correction_model.pkl")

with open("results/thresholds.json", "w") as f:
    json.dump({
        "healthy_validation_p99": threshold
    }, f, indent=4)

# Save evaluation results
with open("results/model_metrics.json", "w") as f:
    json.dump({
        "validation": {
            "ecm": val_ecm_metrics,
            "hybrid": val_hybrid_metrics
        },
        "test": {
            "ecm": test_ecm_metrics,
            "hybrid": test_hybrid_metrics,
            "mae_improvement_percent": float(improvement)
        }
    }, f, indent=4)

print("\nModel saved: results/correction_model.pkl")
print("Threshold saved: results/thresholds.json")
print("Metrics saved: results/model_metrics.json")
