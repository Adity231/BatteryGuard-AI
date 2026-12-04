
import numpy as np
import pandas as pd

from build_ecm import build_ocv_curve, simulate_ecm_one_cycle


# Load healthy baseline data to build the reference OCV curve
baseline = pd.read_csv("data/processed/clean_baseline.csv")
baseline = baseline.sort_values(["cycle", "time"]).reset_index(drop=True)

first_cycle_id = baseline["cycle"].min()
first_cycle = baseline[baseline["cycle"] == first_cycle_id].copy()

ocv_curve = build_ocv_curve(first_cycle)

# Load the already-fitted ECM parameters
params = np.load("results/ecm_params.npy")

faults = [
    "isc",
    "self_discharge",
    "overvoltage",
    "sensor_glitch"
]

for fault in faults:

    input_path = f"data/processed/fault_{fault}.csv"
    output_path = f"data/processed/fault_{fault}_with_ecm.csv"

    df = pd.read_csv(input_path)

    # Preserve original row order
    df["_row_order"] = np.arange(len(df))

    # Create columns for ECM-derived features
    df["soc"] = np.nan
    df["v_rc"] = np.nan
    df["ecm_pred"] = np.nan
    df["ecm_residual"] = np.nan

    for cycle_id, group in df.groupby("cycle"):

        group = group.sort_values("time").copy()

        current_raw = group["current"].to_numpy()
        dt = group["time"].diff().fillna(0).to_numpy().copy()

        dt[0] = dt[1] if len(dt) > 1 else 1.0

        capacity = group["capacity"].iloc[0]

        v_pred, soc, v_rc = simulate_ecm_one_cycle(
            params,
            current_raw,
            dt,
            capacity,
            ocv_curve
        )

        df.loc[group.index, "soc"] = soc
        df.loc[group.index, "v_rc"] = v_rc
        df.loc[group.index, "ecm_pred"] = v_pred
        df.loc[group.index, "ecm_residual"] = (
            group["voltage"].to_numpy() - v_pred
        )

    # Restore original row order
    df = df.sort_values("_row_order").drop(columns=["_row_order"])

    df.to_csv(output_path, index=False)

    print(f"\n{fault.upper()} processed successfully")
    print("Rows:", len(df))
    print("Saved:", output_path)
    print("Missing derived values:",
          df[["soc", "v_rc", "ecm_pred", "ecm_residual"]].isna().sum().sum())

print("\nAll fault datasets prepared.")
