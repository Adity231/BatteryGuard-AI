import pandas as pd
import matplotlib.pyplot as plt
import json

with open("data/processed/true_onsets.json") as f:
    true_onsets = json.load(f)

fault_files = {
    "self_discharge": "data/processed/fault_self_discharge.csv",
    "isc": "data/processed/fault_isc.csv",
    "sensor_glitch": "data/processed/fault_sensor_glitch.csv",
    "overvoltage": "data/processed/fault_overvoltage.csv",
}

fig, axes = plt.subplots(4, 1, figsize=(10, 12))

for ax, (name, path) in zip(axes, fault_files.items()):
    df = pd.read_csv(path)
    onset = true_onsets[name]
    window = 500  # rows before/after onset to zoom into
    lo, hi = max(0, onset - window), min(len(df), onset + window)
    segment = df.iloc[lo:hi]

    ax.plot(segment.index, segment["voltage"].values, linewidth=0.8)
    ax.axvline(onset, color="red", linestyle="--", label="true onset")
    ax.set_title(f"{name} (zoomed around onset)")
    ax.set_ylabel("Voltage (V)")
    ax.legend()

axes[-1].set_xlabel("Row index")
plt.tight_layout()
plt.savefig("results/fault_injection_zoomed.png")
print("Saved zoomed plot to results/fault_injection_zoomed.png")