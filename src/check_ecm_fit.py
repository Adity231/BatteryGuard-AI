import pandas as pd
import numpy as np

df = pd.read_csv("data/processed/clean_with_ecm.csv")

df["squared_error"] = (df["voltage"] - df["ecm_pred"]) ** 2

df["error_group"] = np.where(
    df["cycle"] <= 20,
    "Training cycles (1-20)",
    "Remaining cycles (21-168)"
)

print("\nECM performance comparison:")

for name, group in df.groupby("error_group"):
    rmse = np.sqrt(group["squared_error"].mean())
    mae = (group["voltage"] - group["ecm_pred"]).abs().mean()

    print(f"\n{name}")
    print("Samples:", len(group))
    print("RMSE:", round(rmse, 5))
    print("MAE:", round(mae, 5))

print("\nCycle-wise RMSE for first 25 cycles:")

cycle_rmse = df.groupby("cycle").apply(
    lambda x: np.sqrt(
        ((x["voltage"] - x["ecm_pred"]) ** 2).mean()
    )
)

print(cycle_rmse.head(25).to_string())