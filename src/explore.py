import pandas as pd

# Update this filename to match what you actually downloaded
df = pd.read_csv("data/raw/battery_data.csv")

print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())
print("\nData types:")
print(df.dtypes)
print("\nMissing values per column:")
print(df.isna().sum())