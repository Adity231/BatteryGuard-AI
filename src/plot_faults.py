import pandas as pd
import matplotlib.pyplot as plt
import json

with open("data/processed/true_onsets.json") as f:
    true_onsets = json.load(f)

fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
fault_files = {
    "self_discharge": "data/processed/fault_self_discharge.csv",
    "isc": "data/processed/fault_isc.csv",
    "sensor_glitch": "data/processed/fault_sensor_glitch.csv",
    "overvoltage": "data/processed/fault_overvoltage.csv",
}

for ax, (name, path) in zip(axes, fault_files.items()):
    df = pd.read_csv(path)
    ax.plot(df["voltage"].values, linewidth=0.7)
    ax.axvline(true_onsets[name], color="red", linestyle="--", label="true onset")
    ax.set_title(name)
    ax.set_ylabel("Voltage (V)")
    ax.legend()

axes[-1].set_xlabel("Row index (concatenated discharge cycles)")
plt.tight_layout()
plt.savefig("results/fault_injection_check.png")
print("Saved plot to results/fault_injection_check.png")