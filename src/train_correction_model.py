import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import joblib

# --- Function definitions (importable by other scripts) ---

def add_features(df, window=5):
    df = df.copy()
    df["current_roll_mean"] = df.groupby("cycle")["current"].transform(lambda x: x.rolling(window, min_periods=1).mean())
    df["temp_roll_mean"] = df.groupby("cycle")["temperature"].transform(lambda x: x.rolling(window, min_periods=1).mean())
    df["voltage_roll_std"] = df.groupby("cycle")["voltage"].transform(lambda x: x.rolling(window, min_periods=1).std())
    df["voltage_roll_std"] = df["voltage_roll_std"].fillna(0)
    return df


# --- Script execution (only runs when you call "python src/train_correction_model.py" directly) ---

if __name__ == "__main__":
    scored = pd.read_csv("data/processed/clean_with_ecm.csv")
    scored = add_features(scored)

    features = ["current", "temperature", "current_roll_mean", "temp_roll_mean", "cycle", "capacity"]
    target = "ecm_residual"

    cycles_sorted = sorted(scored["cycle"].unique())
    split_point = int(len(cycles_sorted) * 0.8)
    train_cycles = cycles_sorted[:split_point]
    test_cycles = cycles_sorted[split_point:]

    train_df = scored[scored["cycle"].isin(train_cycles)]
    test_df = scored[scored["cycle"].isin(test_cycles)]

    print(f"Train cycles: {len(train_cycles)} (cycle {train_cycles[0]}-{train_cycles[-1]})")
    print(f"Test cycles: {len(test_cycles)} (cycle {test_cycles[0]}-{test_cycles[-1]})")

    X_train, y_train = train_df[features], train_df[target]
    X_test, y_test = test_df[features], test_df[target]

    correction_model = RandomForestRegressor(n_estimators=300, max_depth=10, random_state=42)
    correction_model.fit(X_train, y_train)

    corr_pred_test = correction_model.predict(X_test)

    ecm_only_mae = mean_absolute_error(test_df["voltage"], test_df["ecm_pred"])
    final_pred = test_df["ecm_pred"].values + corr_pred_test
    hybrid_mae = mean_absolute_error(test_df["voltage"], final_pred)

    print(f"\n--- On held-out (more aged) test cycles ---")
    print(f"ECM-only MAE:        {ecm_only_mae:.4f} V")
    print(f"ECM + correction MAE: {hybrid_mae:.4f} V")
    print(f"Improvement: {(1 - hybrid_mae/ecm_only_mae)*100:.1f}%")

    importances = pd.Series(correction_model.feature_importances_, index=features).sort_values(ascending=False)
    print("\nFeature importances:\n", importances)

    joblib.dump(correction_model, "results/correction_model.pkl")
    scored.to_csv("data/processed/clean_with_ecm_features.csv", index=False)

    sample_cycle = test_df[test_df["cycle"] == test_cycles[len(test_cycles)//2]].sort_values("time")
    sample_corr = correction_model.predict(sample_cycle[features])
    sample_final = sample_cycle["ecm_pred"].values + sample_corr

    plt.figure(figsize=(8, 5))
    plt.plot(sample_cycle["time"], sample_cycle["voltage"], label="Actual")
    plt.plot(sample_cycle["time"], sample_cycle["ecm_pred"], label="ECM only", linestyle="--")
    plt.plot(sample_cycle["time"], sample_final, label="ECM + correction", linestyle=":")
    plt.xlabel("Time (s)"); plt.ylabel("Voltage (V)")
    plt.title(f"Cycle {test_cycles[len(test_cycles)//2]}: ECM vs ECM+correction (held-out, aged)")
    plt.legend()
    plt.savefig("results/correction_improvement.png")
    print("\nSaved results/correction_improvement.png")