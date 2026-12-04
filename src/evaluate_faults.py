
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

FEATURES = [
    "current",
    "temperature",
    "soc",
    "ecm_pred",
    "v_rc"
]

faults = [
    "isc",
    "self_discharge",
    "overvoltage",
    "sensor_glitch"
]

# Load trained model and calibrated healthy threshold
model = joblib.load("results/correction_model.pkl")

with open("results/thresholds.json") as f:
    threshold = json.load(f)["healthy_validation_p99"]

print("Hybrid ML Fault Detection Evaluation")
print("Threshold:", threshold)

for fault in faults:

    path = f"data/processed/fault_{fault}_with_ecm.csv"
    df = pd.read_csv(path)

    # Predict residual correction
    correction = model.predict(df[FEATURES])

    # Calculate hybrid voltage prediction
    hybrid_pred = df["ecm_pred"].to_numpy() + correction

    # Calculate prediction error and generate alarms
    actual = df["voltage"].to_numpy()
    error = np.abs(actual - hybrid_pred)
    alarms = (error > threshold).astype(int)

    # Actual fault labels
    labels = df["fault_label"].to_numpy().astype(int)

    # Classification metrics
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

    false_alarm_fraction = fp / (tn + fp) if (tn + fp) else 0

    # Detection delay: first alarm on a truly faulty sample
    faulty_indices = np.where(labels == 1)[0]
    detection_indices = np.where(
        (labels == 1) & (alarms == 1)
    )[0]

    delay_samples = None
    delay_seconds = None

    if len(faulty_indices) and len(detection_indices):

        onset_idx = faulty_indices[0]
        detection_idx = detection_indices[0]

        delay_samples = detection_idx - onset_idx

        # Build elapsed time across cycles.
        # This excludes unknown gaps between cycles.
        elapsed = np.zeros(len(df))
        offset = 0.0

        for _, group in df.groupby("cycle", sort=False):
            indices = group.index.to_numpy()
            times = group["time"].to_numpy()

            elapsed[indices] = offset + (times - times[0])

            offset += times[-1] - times[0]

        delay_seconds = elapsed[detection_idx] - elapsed[onset_idx]

    print("\n" + "=" * 45)
    print(f"FAULT: {fault.upper()}")
    print("=" * 45)

    print("Actual faulty samples:", labels.sum())
    print("Detected faulty samples:", tp)
    print("Missed faulty samples:", fn)
    print("False alarms:", fp)
    print("True negatives:", tn)

    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"False alarm fraction: {false_alarm_fraction:.4f}")
    print(f"False alarm percentage: {false_alarm_fraction * 100:.2f}%")

    if delay_samples is not None:
        print("Detection delay (samples):", delay_samples)
        print("Detection delay (seconds):", round(delay_seconds, 3))
    else:
        print("Detection delay: Not detected")
