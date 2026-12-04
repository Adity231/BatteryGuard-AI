
import json
import joblib
import numpy as np
import pandas as pd

FEATURES = [
    "current",
    "temperature",
    "soc",
    "ecm_pred",
    "v_rc"
]

model = joblib.load("results/correction_model.pkl")

with open("results/thresholds.json") as f:
    threshold = json.load(f)["healthy_validation_p99"]

df = pd.read_csv("data/processed/clean_with_ecm.csv")

correction = model.predict(df[FEATURES])

df["hybrid_pred"] = df["ecm_pred"] + correction
df["hybrid_error"] = np.abs(
    df["voltage"] - df["hybrid_pred"]
)

df["alarm"] = (df["hybrid_error"] > threshold).astype(int)

print("Healthy dataset error analysis")
print("Threshold:", threshold)

print("\nSelected cycle statistics:")

for cycle in [35, 48, 62, 119, 140, 148, 165]:
    group = df[df["cycle"] == cycle]

    if len(group) == 0:
        continue

    print(f"\nCycle {cycle}")
    print("Samples:", len(group))
    print("Mean error:", group["hybrid_error"].mean())
    print("Maximum error:", group["hybrid_error"].max())
    print("Alarms:", group["alarm"].sum())
    print("Alarm percentage:", group["alarm"].mean() * 100)

print("\nOverall test cycles (143-168):")

test = df[df["cycle"].between(143, 168)]

print("Samples:", len(test))
print("MAE:", test["hybrid_error"].mean())
print("False alarms:", test["alarm"].sum())
print("False alarm percentage:", test["alarm"].mean() * 100)
