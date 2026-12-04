
import pandas as pd

faults = [
    "isc",
    "self_discharge",
    "overvoltage",
    "sensor_glitch"
]

for fault in faults:
    path = f"data/processed/fault_{fault}_with_ecm.csv"
    df = pd.read_csv(path)

    print(f"\n{'=' * 40}")
    print(fault.upper())
    print("Fault label values:")
    print(df["fault_label"].value_counts(dropna=False).to_string())

    print("\nFault types:")
    print(df["fault_type"].value_counts(dropna=False).to_string())

    print("\nFirst faulty row:")
    faulty = df[df["fault_label"] != 0]

    if len(faulty):
        print(faulty.index[0])
    else:
        print("No non-zero fault labels found")
