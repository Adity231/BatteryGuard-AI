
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

df = pd.read_csv("data/processed/clean_with_ecm.csv")

# Use only the held-out healthy test cycles
test_df = df[df["cycle"].between(143, 168)].copy()

model = joblib.load("results/correction_model.pkl")

with open("results/thresholds.json") as f:
    threshold = json.load(f)["healthy_validation_p99"]

# Hybrid voltage prediction
correction = model.predict(test_df[FEATURES])

hybrid_pred = test_df["ecm_pred"].to_numpy() + correction

# Absolute prediction error
actual = test_df["voltage"].to_numpy()
error = np.abs(actual - hybrid_pred)

# Fault alarms
alarms = error > threshold

print("Healthy test threshold validation")
print("----------------------------------")
print("Threshold:", threshold)
print("Total samples:", len(test_df))
print("False alarms:", alarms.sum())
print("False alarm fraction:", alarms.mean())
print("False alarm percentage:", alarms.mean() * 100)
