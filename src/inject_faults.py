import pandas as pd
import numpy as np
import json
import os

np.random.seed(42)  # reproducibility

# Load and restrict to one battery for now (add more batteries later)
df = pd.read_csv("data/processed/clean_baseline.csv")
clean = df[df["battery_id"] == "B0005"].sort_values(["cycle", "time"]).reset_index(drop=True)
print("Working with", len(clean), "rows from B0005")

def inject_self_discharge(df, cell_col="voltage", start_idx=None, rate=0.00002):
    df = df.copy()
    if start_idx is None:
        start_idx = np.random.randint(len(df) // 3, len(df) - 100)
    n = len(df) - start_idx
    decay = np.linspace(0, rate * n, n)
    df.loc[start_idx:, cell_col] = df.loc[start_idx:, cell_col].values - decay
    df["fault_label"] = 0
    df.loc[start_idx:, "fault_label"] = 1
    df["fault_type"] = "none"
    df.loc[start_idx:, "fault_type"] = "self_discharge"
    return df, start_idx

def inject_isc(df, cell_col="voltage", temp_col="temperature", start_idx=None,
                max_drop=1.8, max_temp_rise=15, k=0.0005):
    """Internal-short-circuit-like: voltage sags and temperature rises,
    both saturating toward a physically reasonable maximum (no runaway)."""
    df = df.copy()
    if start_idx is None:
        start_idx = np.random.randint(len(df) // 3, len(df) - 100)
    n = len(df) - start_idx
    t = np.arange(n)

    drop = max_drop * (1 - np.exp(-k * t))         # asymptotes to max_drop, never explodes
    temp_rise = max_temp_rise * (1 - np.exp(-k * t))

    df.loc[start_idx:, cell_col] = np.clip(
        df.loc[start_idx:, cell_col].values - drop, 0.1, None  # floor at 0.1V, never negative
    )
    df.loc[start_idx:, temp_col] = df.loc[start_idx:, temp_col].values + temp_rise

    df["fault_label"] = 0
    df.loc[start_idx:, "fault_label"] = 1
    df["fault_type"] = "none"
    df.loc[start_idx:, "fault_type"] = "isc"
    return df, start_idx

def inject_sensor_fault(df, cell_col="voltage", start_idx=None, duration=20):
    df = df.copy()
    if start_idx is None:
        start_idx = np.random.randint(len(df) // 3, len(df) - duration - 1)
    df.loc[start_idx:start_idx + duration, cell_col] = 0.0
    df["fault_label"] = 0
    df.loc[start_idx:start_idx + duration, "fault_label"] = 1
    df["fault_type"] = "none"
    df.loc[start_idx:start_idx + duration, "fault_type"] = "sensor_glitch"
    return df, start_idx

def inject_overvoltage(df, cell_col="voltage", start_idx=None, offset=0.3, duration=50):
    df = df.copy()
    if start_idx is None:
        start_idx = np.random.randint(len(df) // 3, len(df) - duration - 1)
    df.loc[start_idx:start_idx + duration, cell_col] += offset
    df["fault_label"] = 0
    df.loc[start_idx:start_idx + duration, "fault_label"] = 1
    df["fault_type"] = "none"
    df.loc[start_idx:start_idx + duration, "fault_type"] = "overvoltage"
    return df, start_idx

# Run all four injections
os.makedirs("data/processed", exist_ok=True)

clean_labeled = clean.assign(fault_label=0, fault_type="none")
clean_labeled.to_csv("data/processed/fault_clean.csv", index=False)

self_discharge_df, sd_idx = inject_self_discharge(clean)
self_discharge_df.to_csv("data/processed/fault_self_discharge.csv", index=False)

isc_df, isc_idx = inject_isc(clean)
isc_df.to_csv("data/processed/fault_isc.csv", index=False)

sensor_df, sg_idx = inject_sensor_fault(clean)
sensor_df.to_csv("data/processed/fault_sensor_glitch.csv", index=False)

overvoltage_df, ov_idx = inject_overvoltage(clean)
overvoltage_df.to_csv("data/processed/fault_overvoltage.csv", index=False)

true_onsets = {
    "self_discharge": int(sd_idx),
    "isc": int(isc_idx),
    "sensor_glitch": int(sg_idx),
    "overvoltage": int(ov_idx),
}
with open("data/processed/true_onsets.json", "w") as f:
    json.dump(true_onsets, f, indent=2)

print("True fault onset row indices:", true_onsets)
print("All fault-injected datasets saved to data/processed/")