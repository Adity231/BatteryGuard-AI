from pathlib import Path
import zipfile
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ZIP_PATH = PROJECT_ROOT / "EV Lithium Ion Battery Fault Diagnosis Dataset.zip"
EXTRACT_DIR = PROJECT_ROOT / "data" / "external_mendeley"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_mendeley_datasets(zip_path: Path, extract_dir: Path):
  if zip_path.exists():
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
      zf.extractall(extract_dir)

  multi_files = list(extract_dir.rglob("*Multiple Classification*.xlsx"))
  simple_files = list(extract_dir.rglob("*Simple Classification*.xlsx"))

  if not multi_files:
    raise FileNotFoundError(
        f"Could not find 'Multiple Classification - EV Battery Faults"
        f" Dataset.xlsx' under {extract_dir}."
    )

  df_multi = pd.read_excel(multi_files[0])
  df_simple = pd.read_excel(simple_files[0]) if simple_files else None
  return df_multi, df_simple


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
  df = df.copy()
  col_map = {}
  for col in df.columns:
    c_low = str(col).strip().lower()
    if "soc" in c_low:
      col_map[col] = "soc"
    elif "temp" in c_low:
      col_map[col] = "temperature"
    elif "volt" in c_low:
      col_map[col] = "voltage"
    elif any(
        k in c_low for k in ["fault", "label", "class", "target", "status"]
    ):
      col_map[col] = "label"

  df = df.rename(columns=col_map)
  if "label" not in df.columns:
    df = df.rename(columns={df.columns[-1]: "label"})

  required = ["soc", "temperature", "voltage", "label"]
  df = df[required].dropna().drop_duplicates().reset_index(drop=True)
  df["label"] = df["label"].astype(int)
  return df


class StaticBatteryPhysicsTransformer(BaseEstimator, TransformerMixin):
  """
    Learns a bounded, non-extrapolating OCV(SOC) and T_healthy(SOC) baseline
    strictly from Healthy (class 0) training samples inside each CV fold.
    """

  def __init__(self, n_bins: int = 15):
    self.n_bins = n_bins
    self.soc_grid_ = None
    self.ocv_grid_ = None
    self.temp_grid_ = None
    self.healthy_v_std_ = 1.0
    self.healthy_t_std_ = 1.0

  def fit(self, X: pd.DataFrame, y: pd.Series):
    healthy_mask = np.asarray(y) == 0
    X_h = (
        X.loc[healthy_mask].copy()
        if hasattr(X, "loc")
        else X[healthy_mask].copy()
    )
    X_h = X_h.sort_values("soc")

    # Group healthy points into SOC quantile bins to build a smooth, monotonic-safe curve
    bins = min(self.n_bins, max(2, X_h["soc"].nunique()))
    X_h["soc_bin"] = pd.qcut(X_h["soc"], q=bins, duplicates="drop")
    grouped = (
        X_h.groupby("soc_bin", observed=True)[["soc", "voltage", "temperature"]]
        .median()
        .dropna()
        .sort_values("soc")
    )

    self.soc_grid_ = grouped["soc"].to_numpy(dtype=float)
    self.ocv_grid_ = grouped["voltage"].to_numpy(dtype=float)
    self.temp_grid_ = grouped["temperature"].to_numpy(dtype=float)

    v_res_h = X_h["voltage"].to_numpy(dtype=float) - np.interp(
        X_h["soc"].to_numpy(dtype=float), self.soc_grid_, self.ocv_grid_
    )
    t_res_h = X_h["temperature"].to_numpy(dtype=float) - np.interp(
        X_h["soc"].to_numpy(dtype=float), self.soc_grid_, self.temp_grid_
    )
    self.healthy_v_std_ = max(float(np.std(v_res_h)), 1e-4)
    self.healthy_t_std_ = max(float(np.std(t_res_h)), 1e-4)
    return self

  def transform(self, X: pd.DataFrame) -> pd.DataFrame:
    out = X[["soc", "temperature", "voltage"]].copy()
    soc = out["soc"].to_numpy(dtype=float)
    v = out["voltage"].to_numpy(dtype=float)
    t = out["temperature"].to_numpy(dtype=float)

    # np.interp clamps out-of-range SOC values cleanly to boundary healthy values
    v_ocv_expected = np.interp(soc, self.soc_grid_, self.ocv_grid_)
    t_expected = np.interp(soc, self.soc_grid_, self.temp_grid_)

    delta_v = v - v_ocv_expected
    delta_t = t - t_expected

    out["v_ocv_expected"] = v_ocv_expected
    out["delta_v_ocv"] = delta_v
    out["abs_delta_v_ocv"] = np.abs(delta_v)
    out["delta_t"] = delta_t
    out["z_delta_v"] = delta_v / self.healthy_v_std_
    out["z_delta_t"] = delta_t / self.healthy_t_std_
    out["electro_thermal_index"] = (-delta_v) * np.maximum(delta_t, 0.0)
    return out


def evaluate_dataset(
    df: pd.DataFrame, dataset_name: str, class_names: list[str]
):
  print(f"\n{'='*70}")
  print(f"DATASET: {dataset_name} | Unique Clean Samples: {len(df)}")
  print(
      "Class Distribution:\n"
      + df["label"].value_counts().sort_index().to_string()
  )
  print(f"{'='*70}")

  X = df[["soc", "temperature", "voltage"]]
  y = df["label"]
  cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

  experiments = {
      "Baseline Random Forest (Raw Features)": Pipeline([(
          "clf",
          RandomForestClassifier(
              n_estimators=200, class_weight="balanced", random_state=42
          ),
      )]),
      "Physics-Informed Model (OCV/Thermal Residuals + RF)": Pipeline([
          ("physics", StaticBatteryPhysicsTransformer(n_bins=15)),
          (
              "clf",
              RandomForestClassifier(
                  n_estimators=200, class_weight="balanced", random_state=42
              ),
          ),
      ]),
  }

  summary_rows = []
  pi_cm = None

  for exp_name, pipeline in experiments.items():
    y_pred = cross_val_predict(pipeline, X, y, cv=cv)

    acc = accuracy_score(y, y_pred)
    prec = precision_score(y, y_pred, average="macro", zero_division=0)
    rec = recall_score(y, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y, y_pred, average="macro", zero_division=0)

    cm = confusion_matrix(y, y_pred)
    healthy_total = cm[0].sum()
    far = (healthy_total - cm[0, 0]) / healthy_total if healthy_total > 0 else 0.0

    summary_rows.append({
        "Dataset": dataset_name,
        "Model": exp_name,
        "Accuracy": round(acc, 4),
        "Macro_Precision": round(prec, 4),
        "Macro_Recall": round(rec, 4),
        "Macro_F1": round(f1, 4),
        "False_Alarm_Rate": round(far, 4),
    })

    print(f"\n--- {exp_name} ---")
    print(
        classification_report(y, y_pred, target_names=class_names, digits=4)
    )

    if exp_name.startswith("Physics-Informed"):
      pi_cm = cm

  return pd.DataFrame(summary_rows), pi_cm


def main():
  df_multi_raw, df_simple_raw = load_mendeley_datasets(ZIP_PATH, EXTRACT_DIR)
  df_multi = standardize_columns(df_multi_raw)

  multi_summary, cm_multi = evaluate_dataset(
      df_multi,
      "Mendeley_Multiple_Classification",
      ["0: Healthy", "1: Over-discharge", "2: Short circuit"],
  )

  all_summaries = [multi_summary]

  if df_simple_raw is not None:
    df_simple = standardize_columns(df_simple_raw)
    simple_summary, _ = evaluate_dataset(
        df_simple,
        "Mendeley_Simple_Classification",
        ["0: Healthy", "1: Unhealthy"],
    )
    all_summaries.append(simple_summary)

  final_summary = pd.concat(all_summaries, ignore_index=True)
  out_csv = RESULTS_DIR / "mendeley_external_validation_summary.csv"
  final_summary.to_csv(out_csv, index=False)
  print(f"\nSaved summary table to: {out_csv}")
  print(final_summary.to_string(index=False))

  if cm_multi is not None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm_multi,
        display_labels=["Healthy", "Over-discharge", "Short circuit"],
    )
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(
        "Physics-Informed Battery Fault Detection\n(Mendeley External"
        " Validation - 5-Fold CV)"
    )
    plt.tight_layout()
    out_png = RESULTS_DIR / "mendeley_confusion_matrix.png"
    plt.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Saved confusion matrix plot to: {out_png}")


if __name__ == "__main__":
  main()