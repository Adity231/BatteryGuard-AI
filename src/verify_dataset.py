import pandas as pd

df = pd.read_csv("data/processed/clean_with_ecm.csv")

print("Dataset shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

print("\nBattery IDs:")
print(df["battery_id"].unique())

print("\nCycle range:")
print(df["cycle"].min(), df["cycle"].max())

print("\nResidual verification:")

calculated = df["voltage"] - df["ecm_pred"]

print(
    "Maximum residual difference:",
    (calculated - df["ecm_residual"]).abs().max()
)