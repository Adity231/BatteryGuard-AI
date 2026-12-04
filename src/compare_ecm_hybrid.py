
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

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

# Load trained Random Forest model
model = joblib.load("results/correction_model.pkl")

# Load healthy dataset
healthy = pd.read_csv("data/processed/clean_with_ecm.csv")

# Use the same chronological validation split
validation = healthy[
    healthy["cycle"].between(118, 142)
].copy()

# Calibrate separate thresholds for each method
ecm_validation_error = np.abs(
    validation["voltage"].to_numpy()
    - validation["ecm_pred"].to_numpy()
)

hybrid_correction = model.predict(validation[FEATURES])

hybrid_validation_pred = (
    validation["ecm_pred"].to_numpy()
    + hybrid_correction
)

hybrid_validation_error = np.abs(
    validation["voltage"].to_numpy()
    - hybrid_validation_pred
)

ecm_threshold = np.percentile(ecm_validation_error, 99)
hybrid_threshold = np.percentile(hybrid_validation_error, 99)

print("CALIBRATED THRESHOLDS")
print("---------------------")
print(f"ECM-only threshold: {ecm_threshold:.6f} V")
print(f"Hybrid threshold:   {hybrid_threshold:.6f} V")


def evaluate_method(df, method):

    actual = df["voltage"].to_numpy()
    labels = df["fault_label"].to_numpy().astype(int)

    if method == "ECM-only":
        prediction = df["ecm_pred"].to_numpy()
        threshold = ecm_threshold

    else:
        correction = model.predict(df[FEATURES])
        prediction = df["ecm_pred"].to_numpy() + correction
        threshold = hybrid_threshold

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

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_alarm": false_alarm_fraction,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn
    }


for fault in FAULTS:

    df = pd.read_csv(
        f"data/processed/fault_{fault}_with_ecm.csv"
    )

    ecm = evaluate_method(df, "ECM-only")
    hybrid = evaluate_method(df, "Hybrid")

    print("\n" + "=" * 55)
    print(f"FAULT: {fault.upper()}")
    print("=" * 55)

    print(
        f"{'Metric':<22}"
        f"{'ECM-only':>15}"
        f"{'Hybrid':>15}"
    )

    metrics = [
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1-score", "f1"),
        ("False alarm fraction", "false_alarm")
    ]

    for label, key in metrics:
        print(
            f"{label:<22}"
            f"{ecm[key]:>15.4f}"
            f"{hybrid[key]:>15.4f}"
        )

    print("\nECM-only TP, FP, FN, TN:",
          ecm["tp"], ecm["fp"], ecm["fn"], ecm["tn"])

    print("Hybrid TP, FP, FN, TN:",
          hybrid["tp"], hybrid["fp"], hybrid["fn"], hybrid["tn"])
