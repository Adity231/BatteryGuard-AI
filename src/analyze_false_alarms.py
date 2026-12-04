
import json
import joblib
import pandas as pd
import numpy as np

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

model = joblib.load("results/correction_model.pkl")

with open("results/thresholds.json") as f:
    threshold = json.load(f)["healthy_validation_p99"]

for fault in faults:

    df = pd.read_csv(
        f"data/processed/fault_{fault}_with_ecm.csv"
    )

    correction = model.predict(df[FEATURES])

    hybrid_pred = df["ecm_pred"].to_numpy() + correction

    error = np.abs(
        df["voltage"].to_numpy() - hybrid_pred
    )

    df["alarm"] = (error > threshold).astype(int)

    false_alarms = df[
        (df["fault_label"] == 0) &
        (df["alarm"] == 1)
    ]

    print("\n" + "=" * 45)
    print(fault.upper())
    print("=" * 45)

    print("Total false alarms:", len(false_alarms))

    print("\nFalse alarms by cycle:")

    if len(false_alarms):
        print(
            false_alarms.groupby("cycle").size()
            .sort_values(ascending=False)
            .head(10)
        )
    else:
        print("No false alarms")

    print("\nFalse alarms by fault-free region:")
    print("Healthy samples:", (df["fault_label"] == 0).sum())
    print("False alarm fraction:",
          len(false_alarms) / max(1, (df["fault_label"] == 0).sum()))
