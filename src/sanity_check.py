import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/processed/clean_baseline.csv")

# Plot the first discharge cycle
cycle1 = df[(df["battery_id"] == "B0005") & (df["cycle"] == 1)]

fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
axes[0].plot(cycle1["time"], cycle1["voltage"])
axes[0].set_ylabel("Voltage (V)")
axes[0].set_title("B0005 - Discharge Cycle 1")

axes[1].plot(cycle1["time"], cycle1["current"], color="orange")
axes[1].set_ylabel("Current (A)")

axes[2].plot(cycle1["time"], cycle1["temperature"], color="red")
axes[2].set_ylabel("Temperature (C)")
axes[2].set_xlabel("Time (s)")

plt.tight_layout()
plt.savefig("results/sanity_check_cycle1.png")
print("Saved plot to results/sanity_check_cycle1.png")

# Also print some basic stats
print("\nVoltage range:", cycle1["voltage"].min(), "to", cycle1["voltage"].max())
print("Current range:", cycle1["current"].min(), "to", cycle1["current"].max())
print("Cycle duration (s):", cycle1["time"].max())