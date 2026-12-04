import pandas as pd
import numpy as np
from scipy.optimize import least_squares
import matplotlib.pyplot as plt

# --- Function definitions (importable by other scripts) ---

def build_ocv_curve(cycle_df, voltage_col="voltage", current_col="current"):
    cycle_df = cycle_df.reset_index(drop=True)
    capacity = cycle_df["capacity"].iloc[0]
    dt = cycle_df["time"].diff().fillna(0).to_numpy().copy()
    discharged_ah = np.cumsum(np.abs(cycle_df[current_col].values) * dt / 3600)
    soc = 1 - discharged_ah / capacity
    soc = np.clip(soc, 0, 1)
    coeffs = np.polyfit(soc, cycle_df[voltage_col].values, deg=6)
    return np.poly1d(coeffs)


def simulate_ecm_one_cycle(params, current_raw, dt, capacity, ocv_curve, soc0=1.0, v0_rc=0.0):
    """current_raw: as logged in the dataset (negative during discharge).
    Internally I = -current_raw so I is POSITIVE during discharge (standard ECM convention)."""
    R0, R1, C1 = params
    I = -current_raw
    n = len(I)
    soc = np.zeros(n)
    v_rc = np.zeros(n)
    v_pred = np.zeros(n)
    soc[0] = soc0
    v_rc[0] = v0_rc
    tau = R1 * C1

    for k in range(1, n):
        soc[k] = soc[k-1] - I[k-1] * dt[k-1] / (3600 * capacity)
        v_rc[k] = v_rc[k-1] * np.exp(-dt[k-1] / tau) + I[k-1] * R1 * (1 - np.exp(-dt[k-1] / tau))

    for k in range(n):
        v_pred[k] = ocv_curve(np.clip(soc[k], 0, 1)) - I[k] * R0 - v_rc[k]

    return v_pred, soc, v_rc


def simulate_ecm_multi_cycle(params, df, ocv_curve):
    preds = []
    for cycle_id, group in df.groupby("cycle"):
        group = group.sort_values("time").reset_index(drop=True)
        current_raw = group["current"].to_numpy().copy()
        dt = group["time"].diff().fillna(0).to_numpy().copy()
        dt[0] = dt[1] if len(dt) > 1 else 1.0
        capacity = group["capacity"].iloc[0]
        v_pred, _, _ = simulate_ecm_one_cycle(params, current_raw, dt, capacity, ocv_curve)
        preds.append(v_pred)
    return np.concatenate(preds)


# --- Script execution (only runs when you call "python src/build_ecm.py" directly) ---

if __name__ == "__main__":
    df = pd.read_csv("data/processed/clean_baseline.csv")
    df = df[df["battery_id"] == "B0005"].reset_index(drop=True)

    first_cycle = df[df["cycle"] == df["cycle"].min()]
    ocv_curve = build_ocv_curve(first_cycle)
    print("OCV curve built from cycle", df["cycle"].min())

    fit_cycles = df[df["cycle"] <= 20].reset_index(drop=True)
    voltage_actual_fit = fit_cycles.sort_values(["cycle", "time"])["voltage"].values

    def residual_fn(params):
        v_pred = simulate_ecm_multi_cycle(params, fit_cycles, ocv_curve)
        return v_pred - voltage_actual_fit

    initial_guess = [0.1, 0.05, 500]
    result = least_squares(
        residual_fn, initial_guess,
        bounds=([0.001, 0.001, 10], [1.0, 1.0, 20000]),
        x_scale='jac'
    )
    R0_fit, R1_fit, C1_fit = result.x
    print("Optimizer success:", result.success)
    print("Optimizer message:", result.message)
    print("Cost:", result.cost)
    print("Optimality:", result.optimality)
    print("Fitted ECM params -> R0:", R0_fit, "R1:", R1_fit, "C1:", C1_fit)

    test_cycle = df[df["cycle"] == 50].sort_values("time").reset_index(drop=True)
    v_pred_test, _, _ = simulate_ecm_one_cycle(
        [R0_fit, R1_fit, C1_fit],
        test_cycle["current"].to_numpy().copy(),
        test_cycle["time"].diff().fillna(1.0).to_numpy().copy(),
        test_cycle["capacity"].iloc[0],
        ocv_curve
    )

    plt.figure(figsize=(8, 5))
    plt.plot(test_cycle["time"], test_cycle["voltage"], label="Actual")
    plt.plot(test_cycle["time"], v_pred_test, label="ECM prediction", linestyle="--")
    plt.xlabel("Time (s)"); plt.ylabel("Voltage (V)")
    plt.title("ECM fit check on cycle 50 (not used in fitting)")
    plt.legend()
    plt.savefig("results/ecm_fit_check.png")
    print("Saved results/ecm_fit_check.png")

    np.save("results/ecm_params.npy", result.x)