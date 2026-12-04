import pandas as pd

faults = [
    "isc",
    "self_discharge",
    "overvoltage",
    "sensor_glitch"
]

for fault in faults:
    path = f"data/processed/fault_{fault}.csv"
    df = pd.read_csv(path)

    print(f"\n{fault.upper()}")
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())