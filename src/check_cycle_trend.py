import pandas as pd
import numpy as np

df = pd.read_csv("data/processed/clean_with_ecm.csv")

cycle_stats = df.groupby("cycle").agg(
    residual_mean=("ecm_residual", "mean"),
    residual_std=("ecm_residual", "std"),
    residual_mae=("ecm_residual", lambda x: x.abs().mean()),
    residual_rmse=("ecm_residual", lambda x: np.sqrt((x**2).mean()))
)

print("\nFirst 20 cycles:")
print(cycle_stats.head(20).round(5))

print("\nLast 20 cycles:")
print(cycle_stats.tail(20).round(5))

print("\nWorst 10 cycles by RMSE:")
print(cycle_stats.nlargest(10, "residual_rmse").round(5))