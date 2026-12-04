import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Re-use the same functions from build_ecm.py
import sys
sys.path.append("src")
from build_ecm import simulate_ecm_one_cycle, build_ocv_curve

df = pd.read_csv("data/processed/clean_baseline.csv")
df = df[df["battery_id"] == "B0005"].reset_index(drop=True)

first_cycle = df[df["cycle"] == df["cycle"].min()]
ocv_curve = build_ocv_curve(first_cycle)

params = np.load("results/ecm_params.npy")
print("Using ECM params:", params)

# Compute ECM prediction + residual for EVERY cycle, not just cycle 50
all_results = []
for cycle_id, group in df.groupby("cycle"):
    group = group.sort_values("time").reset_index(drop=True)
    current_raw = group["current"].to_numpy().copy()
    dt = group["time"].diff().fillna(1.0).to_numpy().copy()
    capacity = group["capacity"].iloc[0]

    v_pred, soc, v_rc = simulate_ecm_one_cycle(params, current_raw, dt, capacity, ocv_curve)
    group["soc"]=soc
    group["v_rc"]=v_rc
    group["ecm_pred"] = v_pred
    group["ecm_residual"] = group["voltage"].values - v_pred
    all_results.append(group)

scored = pd.concat(all_results, ignore_index=True)
scored.to_csv("data/processed/clean_with_ecm.csv", index=False)

mae = mean_absolute_error(scored["voltage"], scored["ecm_pred"])
rmse = mean_squared_error(scored["voltage"], scored["ecm_pred"]) ** 0.5
print(f"\nOverall ECM fit across ALL cycles:")
print(f"MAE: {mae:.4f} V")
print(f"RMSE: {rmse:.4f} V")
print(f"Residual mean: {scored['ecm_residual'].mean():.4f}, std: {scored['ecm_residual'].std():.4f}")

# Plot residual over the whole timeline to check for drift/stationarity
plt.figure(figsize=(12, 4))
plt.plot(scored["ecm_residual"].values, linewidth=0.5)
plt.axhline(0, color="red", linestyle="--")
plt.xlabel("Row index (all cycles concatenated)")
plt.ylabel("ECM residual (V)")
plt.title("ECM residual across full fault-free dataset")
plt.savefig("results/ecm_residual_full.png")
print("Saved results/ecm_residual_full.png")