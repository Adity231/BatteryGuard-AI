
import os
import json
import argparse
import joblib
import numpy as np
import pandas as pd

from build_ecm import build_ocv_curve, simulate_ecm_one_cycle


FEATURES = [
    "current",
    "temperature",
    "soc",
    "ecm_pred",
    "v_rc"
]


def process_uploaded_csv(input_path):

    # Validate input file
    df = pd.read_csv(input_path)

    required_columns = [
        "cycle", "time", "voltage",
        "current", "temperature", "capacity"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df.empty:
        raise ValueError("Uploaded CSV is empty.")

    if df[required_columns].isna().any().any():
        raise ValueError(
            "Input contains missing required values."
        )

    # Load healthy baseline and build reference OCV curve
    baseline = pd.read_csv(
        "data/processed/clean_baseline.csv"
    )

    if "battery_id" in baseline.columns:
        baseline = baseline[
            baseline["battery_id"] == "B0005"
        ]

    baseline = baseline.sort_values(
        ["cycle", "time"]
    ).reset_index(drop=True)

    first_cycle = baseline[
        baseline["cycle"] == baseline["cycle"].min()
    ].copy()

    ocv_curve = build_ocv_curve(first_cycle)

    # Load existing ECM and ML models
    params = np.load("results/ecm_params.npy")

    model = joblib.load(
        "results/correction_model.pkl"
    )

    with open("results/thresholds.json") as f:
        threshold = json.load(f)[
            "healthy_validation_p99"
        ]

    # Preserve original row order
    df["_row_order"] = np.arange(len(df))

    df["soc"] = np.nan
    df["v_rc"] = np.nan
    df["ecm_pred"] = np.nan
    df["ecm_residual"] = np.nan

    # Generate ECM features cycle by cycle
    for cycle_id, group in df.groupby("cycle"):

        group = group.sort_values("time")

        current = group["current"].to_numpy()
        dt = group["time"].diff().fillna(0).to_numpy(copy=True)

        dt[0] = dt[1] if len(dt) > 1 else 1.0

        capacity = group["capacity"].iloc[0]

        v_pred, soc, v_rc = simulate_ecm_one_cycle(
            params,
            current,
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
    df = df.sort_values("_row_order")
    df = df.drop(columns=["_row_order"])

    if df[FEATURES].isna().any().any():
        raise ValueError(
            "ECM feature generation produced missing values."
        )

    # Random Forest residual correction
    residual_prediction = model.predict(df[FEATURES])

    df["predicted_residual"] = residual_prediction

    # Hybrid voltage prediction
    df["hybrid_voltage"] = (
        df["ecm_pred"] + df["predicted_residual"]
    )

    # Prediction error
    df["prediction_error"] = np.abs(
        df["voltage"] - df["hybrid_voltage"]
    )

    # Fault detection
    df["fault_detected"] = (
        df["prediction_error"] > threshold
    )

    df["status"] = np.where(
        df["fault_detected"],
        "Fault",
        "Healthy"
    )

    # Evaluate predictions when ground-truth labels are available
    evaluation = {}

    if "fault_label" in df.columns:

        actual = df["fault_label"].astype(int).to_numpy()
        predicted = df["fault_detected"].astype(int).to_numpy()

        tp = int(((actual == 1) & (predicted == 1)).sum())
        tn = int(((actual == 0) & (predicted == 0)).sum())
        fp = int(((actual == 0) & (predicted == 1)).sum())
        fn = int(((actual == 1) & (predicted == 0)).sum())

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )
        false_alarm_fraction = (
            fp / (fp + tn) if fp + tn else 0
        )

        evaluation = {
            "true_positives": tp,
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "false_alarm_fraction": false_alarm_fraction
        }

    # Save output
    os.makedirs("results/uploads", exist_ok=True)

    file_name = os.path.splitext(
        os.path.basename(input_path)
    )[0]

    output_path = os.path.join(
        "results/uploads",
        f"{file_name}_processed.csv"
    )

    df.to_csv(output_path, index=False)

    # Summary
    summary = {
        "total_samples": int(len(df)),
        "faulty_samples": int(df["fault_detected"].sum()),
        "healthy_samples": int(
            (~df["fault_detected"]).sum()
        ),
        "fault_percentage": float(
            df["fault_detected"].mean() * 100
        ),
        "threshold_voltage": float(threshold),
        "mean_prediction_error": float(
            df["prediction_error"].mean()
        ),
        "output_file": output_path,
        "evaluation": evaluation
    }

    summary_path = os.path.join(
        "results/uploads",
        f"{file_name}_summary.json"
    )

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=4)

    print("\nBattery Processing Completed")
    print("-----------------------------")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="BatteryGuard AI CSV Processor"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to uploaded raw battery CSV"
    )

    args = parser.parse_args()

    process_uploaded_csv(args.input)
