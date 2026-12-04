import pandas as pd
import numpy as np
import json
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

import sys
sys.path.append("src")
from build_ecm import simulate_ecm_one_cycle, build_ocv_curve
from train_correction_model import add_features

# --- Rebuild OCV curve + load fitted params/model ---
clean_full = pd.read_csv("data/processed/clean_baseline.csv")
clean_full = clean_full[clean_full["battery_id"] == "B0005"].reset_index(drop=True)
first_cycle = clean_full[clean_full["cycle"] == clean_full["cycle"].min()]
ocv_curve = build_ocv_curve(first_cycle)

ecm_params = np.load("results/ecm_params.npy")
correction_model = joblib.load("results/correction_model.pkl")

features = ["current", "temperature", "current_roll_mean", "temp_roll_mean", "cycle", "capacity"]


def score_dataset(df, ocv_curve, ecm_params, correction_model, features):
    """Run ECM + correction model on every cycle, return full scored dataframe."""
    results = []
    for cycle_id, group in df.groupby("cycle"):
        group = group.sort_values("time").reset_index(drop=True)
        current_raw = group["current"].to_numpy().copy()
        dt = group["time"].diff().fillna(1.0).to_numpy().copy()
        capacity = group["capacity"].iloc[0]

        v_pred, _ = simulate_ecm_one_cycle(ecm_params, current_raw, dt, capacity, ocv_curve)
        group["ecm_pred"] = v_pred
        results.append(group)

    scored = pd.concat(results, ignore_index=True)
    scored = add_features(scored)
    scored["correction"] = correction_model.predict(scored[features])
    scored["final_pred"] = scored["ecm_pred"] + scored["correction"]
    scored["residual"] = (scored["voltage"] - scored["final_pred"]).abs()
    return scored


def compute_static_threshold(clean_scored_df, k=4):
    """Threshold derived ONLY from fault-free data — never recalculated on the
    data being tested, so it can't 'chase' a real fault and go blind to it."""
    mu = clean_scored_df["residual"].mean()
    sigma = clean_scored_df["residual"].std()
    return mu + k * sigma


def smooth_residual(residual, window=15):
    """Rolling max so brief faults (sensor glitches) stay visible for a few
    samples instead of flickering in and out of detection."""
    return residual.rolling(window, min_periods=1).max()


def add_warmup_mask(df, warmup_rows=10, cooldown_rows=10):
    """Flags the first/last few rows of each discharge cycle as 'not eligible for
    alarms' — these are known ECM blind spots (RC branch settling at cycle start,
    deep-discharge knee at cycle end) unrelated to actual faults."""
    df = df.copy()
    df["eligible"] = True
    for cycle_id, group in df.groupby("cycle"):
        idx = group.index
        df.loc[idx[:warmup_rows], "eligible"] = False
        df.loc[idx[-cooldown_rows:], "eligible"] = False
    return df


def lead_time(df, alarm_col, true_onset_idx, sample_interval_sec=1):
    alarm_indices = df.index[df[alarm_col]].tolist()
    first_alarm = alarm_indices[0] if alarm_indices else None
    if first_alarm is None:
        return None
    return (true_onset_idx - first_alarm) * sample_interval_sec


# --- Load fault datasets + true onsets ---
with open("data/processed/true_onsets.json") as f:
    true_onsets = json.load(f)

fault_files = {
    "self_discharge": "data/processed/fault_self_discharge.csv",
    "isc": "data/processed/fault_isc.csv",
    "sensor_glitch": "data/processed/fault_sensor_glitch.csv",
    "overvoltage": "data/processed/fault_overvoltage.csv",
}

results_summary = []
fig, axes = plt.subplots(4, 1, figsize=(10, 14))

# Compute the static threshold ONCE from clean data
clean_scored_for_threshold = score_dataset(clean_full, ocv_curve, ecm_params, correction_model, features)
static_threshold = compute_static_threshold(clean_scored_for_threshold)
print(f"Static threshold (from clean data only): {static_threshold:.4f}")

# Diagnostic: confirm false alarms on clean data are now near-zero
clean_scored_for_threshold = add_warmup_mask(clean_scored_for_threshold)
clean_alarms = (clean_scored_for_threshold["residual"] > static_threshold) & clean_scored_for_threshold["eligible"]
print(f"False alarms on CLEAN data (should be near 0): {clean_alarms.sum()} / {len(clean_scored_for_threshold)} rows\n")

for ax, (fault_name, path) in zip(axes, fault_files.items()):
    df_fault = pd.read_csv(path)
    scored = score_dataset(df_fault, ocv_curve, ecm_params, correction_model, features)

    scored["residual_smooth"] = smooth_residual(scored["residual"])
    scored = add_warmup_mask(scored)
    scored["alarm"] = (scored["residual_smooth"] > static_threshold) & scored["eligible"]

    f1 = f1_score(scored["fault_label"], scored["alarm"].astype(int))
    lt = lead_time(scored, "alarm", true_onsets[fault_name])

    print(f"{fault_name}:")
    print(f"  F1 score: {f1:.3f}")
    print(f"  Lead time: {lt} sec" if lt is not None else "  MISSED detection")

    results_summary.append({"fault": fault_name, "f1": f1, "lead_time_sec": lt})

    ax.plot(scored["residual_smooth"].values, linewidth=0.5, label="residual (smoothed)")
    ax.axhline(static_threshold, color="orange", linewidth=1, label="static threshold")
    ax.axvline(true_onsets[fault_name], color="red", linestyle="--", label="true onset")
    ax.set_title(fault_name)
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig("results/physics_informed_detection.png")
print("\nSaved results/physics_informed_detection.png")

results_df = pd.DataFrame(results_summary)
results_df.to_csv("results/physics_informed_summary.csv", index=False)
print("\n", results_df)