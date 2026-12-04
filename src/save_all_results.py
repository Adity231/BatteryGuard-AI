
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error
)

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

os.makedirs("results", exist_ok=True)
os.makedirs("results/predictions", exist_ok=True)
os.makedirs("results/plots", exist_ok=True)

FEATURES = [
    "current",
    "temperature",
    "soc",
    "ecm_pred",
    "v_rc"
]

FAULTS = [
    "isc",
    "self_discharge",
    "overvoltage",
    "sensor_glitch"
]

# --------------------------------------------------
# 2. LOAD EXISTING MODEL AND HEALTHY DATA
# --------------------------------------------------

model = joblib.load("results/correction_model.pkl")

healthy = pd.read_csv(
    "data/processed/clean_with_ecm.csv"
)

healthy = healthy.sort_values(
    ["cycle", "time"]
).reset_index(drop=True)

# Same chronological split used during training
train = healthy[healthy["cycle"].between(1, 117)].copy()
validation = healthy[healthy["cycle"].between(118, 142)].copy()
test = healthy[healthy["cycle"].between(143, 168)].copy()

# --------------------------------------------------
# 3. HEALTHY MODEL PERFORMANCE
# --------------------------------------------------

performance_rows = []

for split_name, df in [
    ("Training", train),
    ("Validation", validation),
    ("Test", test)
]:

    actual = df["voltage"].to_numpy()
    ecm_pred = df["ecm_pred"].to_numpy()

    correction = model.predict(df[FEATURES])
    hybrid_pred = ecm_pred + correction

    for method, prediction in [
        ("ECM-only", ecm_pred),
        ("Hybrid", hybrid_pred)
    ]:

        performance_rows.append({
            "dataset": split_name,
            "method": method,
            "samples": len(df),
            "MAE": mean_absolute_error(actual, prediction),
            "RMSE": np.sqrt(mean_squared_error(actual, prediction))
        })

performance_df = pd.DataFrame(performance_rows)

performance_df.to_csv(
    "results/healthy_model_performance.csv",
    index=False
)

# --------------------------------------------------
# 4. THRESHOLD CALIBRATION
# --------------------------------------------------

ecm_val_error = np.abs(
    validation["voltage"].to_numpy()
    - validation["ecm_pred"].to_numpy()
)

hybrid_val_prediction = (
    validation["ecm_pred"].to_numpy()
    + model.predict(validation[FEATURES])
)

hybrid_val_error = np.abs(
    validation["voltage"].to_numpy()
    - hybrid_val_prediction
)

ecm_threshold = float(np.percentile(ecm_val_error, 99))
hybrid_threshold = float(np.percentile(hybrid_val_error, 99))

thresholds = {
    "ecm_only_validation_p99": ecm_threshold,
    "hybrid_validation_p99": hybrid_threshold,
    "percentile": 99
}

with open("results/threshold_comparison.json", "w") as f:
    json.dump(thresholds, f, indent=4)

# Preserve the existing hybrid threshold file
with open("results/thresholds.json", "w") as f:
    json.dump(
        {"healthy_validation_p99": hybrid_threshold},
        f,
        indent=4
    )

# --------------------------------------------------
# 5. HEALTHY TEST FALSE-ALARM VALIDATION
# --------------------------------------------------

test_correction = model.predict(test[FEATURES])
test_hybrid_prediction = (
    test["ecm_pred"].to_numpy() + test_correction
)

test_error = np.abs(
    test["voltage"].to_numpy() - test_hybrid_prediction
)

test_alarms = test_error > hybrid_threshold

healthy_test_result = {
    "threshold": hybrid_threshold,
    "total_samples": len(test),
    "false_alarms": int(test_alarms.sum()),
    "false_alarm_fraction": float(test_alarms.mean()),
    "false_alarm_percentage": float(test_alarms.mean() * 100)
}

with open("results/healthy_test_threshold_validation.json", "w") as f:
    json.dump(healthy_test_result, f, indent=4)

# Save healthy test predictions
healthy_test_predictions = test[
    ["battery_id", "cycle", "time", "voltage",
     "ecm_pred", "fault" if "fault" in test.columns else "cycle"]
].copy() if False else test[
    ["battery_id", "cycle", "time", "voltage", "ecm_pred"]
].copy()

healthy_test_predictions["hybrid_pred"] = test_hybrid_prediction
healthy_test_predictions["absolute_error"] = test_error
healthy_test_predictions["alarm"] = test_alarms.astype(int)

healthy_test_predictions.to_csv(
    "results/predictions/healthy_test_predictions.csv",
    index=False
)

# --------------------------------------------------
# 6. CYCLE-WISE HEALTHY ERROR ANALYSIS
# --------------------------------------------------

healthy_correction = model.predict(healthy[FEATURES])

healthy["hybrid_pred"] = (
    healthy["ecm_pred"].to_numpy() + healthy_correction
)

healthy["hybrid_error"] = np.abs(
    healthy["voltage"] - healthy["hybrid_pred"]
)

healthy["alarm"] = (
    healthy["hybrid_error"] > hybrid_threshold
).astype(int)

cycle_summary = healthy.groupby("cycle").agg(
    samples=("hybrid_error", "size"),
    mean_error=("hybrid_error", "mean"),
    max_error=("hybrid_error", "max"),
    alarm_count=("alarm", "sum"),
    alarm_percentage=("alarm", "mean")
).reset_index()

cycle_summary["alarm_percentage"] *= 100

cycle_summary.to_csv(
    "results/healthy_cycle_error_analysis.csv",
    index=False
)

# Plot cycle-wise mean error
plt.figure(figsize=(12, 5))
plt.plot(
    cycle_summary["cycle"],
    cycle_summary["mean_error"],
    marker="."
)
plt.axhline(
    hybrid_threshold,
    linestyle="--",
    label="Hybrid P99 threshold"
)
plt.xlabel("Cycle")
plt.ylabel("Mean absolute voltage error (V)")
plt.title("Healthy Battery: Hybrid Prediction Error by Cycle")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(
    "results/plots/healthy_cycle_error.png",
    dpi=300
)
plt.close()

# --------------------------------------------------
# 7. FAULT LABEL DISTRIBUTION
# --------------------------------------------------

label_rows = []

# --------------------------------------------------
# 8. FAULT DETECTION: ECM-ONLY VS HYBRID
# --------------------------------------------------

comparison_rows = []
false_alarm_rows = []
detailed_results = {}

for fault in FAULTS:

    path = f"data/processed/fault_{fault}_with_ecm.csv"
    df = pd.read_csv(path)

    labels = df["fault_label"].to_numpy().astype(int)

    label_rows.append({
        "fault": fault,
        "healthy_samples": int((labels == 0).sum()),
        "faulty_samples": int((labels == 1).sum()),
        "total_samples": len(df)
    })

    actual = df["voltage"].to_numpy()
    ecm_prediction = df["ecm_pred"].to_numpy()

    hybrid_prediction = (
        ecm_prediction + model.predict(df[FEATURES])
    )

    method_results = {}

    for method, prediction, threshold in [
        ("ECM-only", ecm_prediction, ecm_threshold),
        ("Hybrid", hybrid_prediction, hybrid_threshold)
    ]:

        errors = np.abs(actual - prediction)
        alarms = (errors > threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            labels, alarms, labels=[0, 1]
        ).ravel()

        precision = precision_score(
            labels, alarms, zero_division=0
        )

        recall = recall_score(
            labels, alarms, zero_division=0
        )

        f1 = f1_score(
            labels, alarms, zero_division=0
        )

        false_alarm_fraction = (
            fp / (tn + fp) if (tn + fp) else 0
        )

        # Find onset and first detected faulty sample
        faulty_indices = np.flatnonzero(labels == 1)

        detected_indices = np.flatnonzero(
            (labels == 1) & (alarms == 1)
        )

        delay_samples = None
        delay_seconds = None

        if len(faulty_indices) and len(detected_indices):

            onset = int(faulty_indices[0])
            detection = int(detected_indices[0])

            delay_samples = detection - onset

            # Approximate elapsed time across cycles.
            # Unknown gaps between cycles are excluded.
            elapsed = np.zeros(len(df))
            offset = 0.0

            for _, group in df.groupby("cycle", sort=False):
                indices = group.index.to_numpy()
                times = group["time"].to_numpy()

                elapsed[indices] = offset + times - times[0]
                offset += times[-1] - times[0]

            delay_seconds = float(
                elapsed[detection] - elapsed[onset]
            )

        result = {
            "threshold": float(threshold),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "false_alarm_fraction": float(false_alarm_fraction),
            "true_positive": int(tp),
            "false_positive": int(fp),
            "true_negative": int(tn),
            "false_negative": int(fn),
            "detection_delay_samples": delay_samples,
            "detection_delay_seconds": delay_seconds
        }

        method_results[method] = result

        comparison_rows.append({
            "fault": fault,
            "method": method,
            **result
        })

        # Save every sample's prediction and alarm
        prediction_output = df[
            [
                "battery_id", "cycle", "time", "voltage",
                "current", "temperature", "fault_label",
                "fault_type"
            ]
        ].copy()

        prediction_output["method"] = method
        prediction_output["predicted_voltage"] = prediction
        prediction_output["absolute_error"] = errors
        prediction_output["threshold"] = threshold
        prediction_output["alarm"] = alarms

        filename = (
            f"results/predictions/{fault}_{method.lower().replace('-', '_')}.csv"
        )

        prediction_output.to_csv(filename, index=False)

        # Save false alarms by cycle
        false_alarms = df[
            (df["fault_label"] == 0) & (alarms == 1)
        ]

        for cycle, count in false_alarms.groupby("cycle").size().items():

            false_alarm_rows.append({
                "fault": fault,
                "method": method,
                "cycle": int(cycle),
                "false_alarms": int(count)
            })

    detailed_results[fault] = method_results

# --------------------------------------------------
# 9. SAVE ALL SUMMARY TABLES
# --------------------------------------------------

comparison_df = pd.DataFrame(comparison_rows)

comparison_df.to_csv(
    "results/ecm_vs_hybrid_comparison.csv",
    index=False
)

hybrid_metrics = comparison_df[
    comparison_df["method"] == "Hybrid"
].copy()

hybrid_metrics.to_csv(
    "results/fault_detection_metrics.csv",
    index=False
)

pd.DataFrame(false_alarm_rows).to_csv(
    "results/false_alarm_by_cycle.csv",
    index=False
)

pd.DataFrame(label_rows).to_csv(
    "results/fault_label_distribution.csv",
    index=False
)

# --------------------------------------------------
# 10. SAVE COMPLETE JSON SUMMARY
# --------------------------------------------------

summary = {
    "thresholds": thresholds,
    "healthy_test_validation": healthy_test_result,
    "healthy_model_performance": performance_df.to_dict(
        orient="records"
    ),
    "fault_label_distribution": label_rows,
    "fault_detection_results": detailed_results
}

with open("results/evaluation_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

# --------------------------------------------------
# 11. SAVE HUMAN-READABLE REPORT
# --------------------------------------------------

with open("results/evaluation_report.txt", "w") as f:

    f.write("BATTERYGUARD-AI - ML AND ANALYTICS REPORT\n")
    f.write("=" * 65 + "\n\n")

    f.write("1. MODEL CONFIGURATION\n")
    f.write("Algorithm: Random Forest Regressor\n")
    f.write("Trees: 10\n")
    f.write("Maximum depth: 4\n")
    f.write("Features: " + ", ".join(FEATURES) + "\n")
    f.write("Target: ecm_residual\n\n")

    f.write("2. THRESHOLDS\n")
    f.write(json.dumps(thresholds, indent=4) + "\n\n")

    f.write("3. HEALTHY MODEL PERFORMANCE\n")
    f.write(performance_df.to_string(index=False) + "\n\n")

    f.write("4. HEALTHY TEST FALSE-ALARM VALIDATION\n")
    f.write(json.dumps(healthy_test_result, indent=4) + "\n\n")

    f.write("5. FAULT DETECTION COMPARISON\n")
    f.write(comparison_df.to_string(index=False) + "\n\n")

    f.write("6. FAULT LABEL DISTRIBUTION\n")
    f.write(pd.DataFrame(label_rows).to_string(index=False) + "\n")

print("\n" + "=" * 55)
print("ALL RESULTS SAVED SUCCESSFULLY")
print("=" * 55)

print("\nSummary files:")
print("results/healthy_model_performance.csv")
print("results/threshold_comparison.json")
print("results/healthy_test_threshold_validation.json")
print("results/healthy_cycle_error_analysis.csv")
print("results/fault_label_distribution.csv")
print("results/fault_detection_metrics.csv")
print("results/ecm_vs_hybrid_comparison.csv")
print("results/false_alarm_by_cycle.csv")
print("results/evaluation_summary.json")
print("results/evaluation_report.txt")

print("\nPrediction files:")
print("results/predictions/")

print("\nPlot files:")
print("results/plots/healthy_cycle_error.png")
