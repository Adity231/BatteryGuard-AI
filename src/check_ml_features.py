import pandas as pd

df = pd.read_csv("data/processed/clean_with_ecm.csv")

features = [
    "current",
    "temperature",
    "soc",
    "ecm_pred",
    "v_rc",
    "ecm_residual"
]

print("\nFeature statistics:")
print(df[features].describe().T)

print("\nUnique values:")
for col in features:
    print(col, ":", df[col].nunique())

print("\nFirst 10 rows:")
print(df[features].head(10))

print("\nSOC outside 0-1:", 
      ((df["soc"] < 0) | (df["soc"] > 1)).sum())