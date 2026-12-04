import scipy.io
import pandas as pd
import numpy as np
import glob
import os

def parse_battery_mat(filepath):
    mat = scipy.io.loadmat(filepath, simplify_cells=True)
    keys = [k for k in mat.keys() if not k.startswith("__")]
    battery_id = keys[0]
    cycles = mat[battery_id]["cycle"]

    rows = []
    discharge_cycle_num = 0

    for cycle in cycles:
        if cycle["type"] != "discharge":
            continue

        discharge_cycle_num += 1
        data = cycle["data"]

        voltage = np.atleast_1d(data["Voltage_measured"])
        current = np.atleast_1d(data["Current_measured"])
        temperature = np.atleast_1d(data["Temperature_measured"])
        time = np.atleast_1d(data["Time"])
        cap_raw = data.get("Capacity", np.nan)
        capacity = float(np.atleast_1d(cap_raw)[0]) if cap_raw is not None else np.nan

        n = min(len(voltage), len(current), len(temperature), len(time))

        for i in range(n):
            rows.append({
                "battery_id": battery_id,
                "cycle": discharge_cycle_num,
                "time": time[i],
                "voltage": voltage[i],
                "current": current[i],
                "temperature": temperature[i],
                "ambient_temperature": cycle.get("ambient_temperature", np.nan),
                "capacity": capacity,
            })

    return pd.DataFrame(rows)

def parse_all_batteries(raw_dir="data/raw", pattern="B*.mat"):
    filepaths = glob.glob(os.path.join(raw_dir, pattern))
    print(f"Found {len(filepaths)} .mat files: {[os.path.basename(f) for f in filepaths]}")

    all_dfs = []
    for fp in filepaths:
        print(f"Parsing {fp} ...")
        df = parse_battery_mat(fp)
        print(f"  -> {len(df)} rows, {df['cycle'].nunique()} discharge cycles")
        all_dfs.append(df)

    combined = pd.concat(all_dfs, ignore_index=True)
    return combined

if __name__ == "__main__":
    df = parse_all_batteries()
    df = df.sort_values(["battery_id", "cycle", "time"]).reset_index(drop=True)
    df = df.dropna(subset=["voltage", "current", "temperature", "capacity"])

    print("\nFinal shape:", df.shape)
    print(df.head())

    df.to_csv("data/processed/clean_baseline.csv", index=False)
    print("\nSaved to data/processed/clean_baseline.csv")