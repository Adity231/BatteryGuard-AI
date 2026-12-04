import json
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from validate_mendeley import (
    EXTRACT_DIR,
    RESULTS_DIR,
    ZIP_PATH,
    StaticBatteryPhysicsTransformer,
    load_mendeley_datasets,
    standardize_columns,
)


def run_holdout_and_cv_test(
    df: pd.DataFrame, dataset_name: str, class_names: list[str]
):
  print(f"\n{'='*72}")
  print(f"TESTING PHYSICS-INFORMED MODEL ON: {dataset_name} (n={len(df)} samples)")
  print(f"{'='*72}")

  X = df[["soc", "temperature", "voltage"]]
  y = df["label"]

  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.20, stratify=y, random_state=42
  )

  # 1. Fit Physics Baseline strictly on Healthy Training Samples
  physics = StaticBatteryPhysicsTransformer(poly_degree=3)
  X_train_phys = physics.fit_transform(X_train, y_train)
  X_test_phys = physics.transform(X_test)

  healthy_train_mask = y_train == 0
  ocv_r2 = r2_score(
      X_train.loc[healthy_train_mask, "voltage"],
      X_train_phys.loc[healthy_train_mask, "v_ocv_expected"],
  )
  print(f"[Physics Check] Healthy OCV(SOC) Fit R² (Train):      {ocv_r2:.4f}")
  print(
      f"[Physics Check] Healthy Voltage Residual Std (Train): "
      f"{physics.healthy_v_std_:.4f} V"
  )

  # 2. Train & Test Physics-Informed Random Forest Classifier
  model = RandomForestClassifier(
      n_estimators=200, class_weight="balanced", random_state=42
  )
  model.fit(X_train_phys, y_train)
  y_test_pred = model.predict(X_test_phys)

  cm = confusion_matrix(y_test, y_test_pred)
  healthy_total = cm[0].sum()
  far = (healthy_total - cm[0, 0]) / healthy_total if healthy_total > 0 else 0.0

  holdout_metrics = {
      "test_samples": int(len(y_test)),
      "ocv_healthy_train_r2": round(float(ocv_r2), 4),
      "accuracy": round(float(accuracy_score(y_test, y_test_pred)), 4),
      "macro_precision": round(
          float(
              precision_score(
                  y_test, y_test_pred, average="macro", zero_division=0
              )
          ),
          4,
      ),
      "macro_recall": round(
          float(
              recall_score(
                  y_test, y_test_pred, average="macro", zero_division=0
              )
          ),
          4,
      ),
      "macro_f1": round(
          float(f1_score(y_test, y_test_pred, average="macro", zero_division=0)),
          4,
      ),
      "false_alarm_rate": round(float(far), 4),
      "confusion_matrix": cm.tolist(),
  }

  print("\n--- Unseen 20% Hold-Out Test Classification Report ---")
  print(
      classification_report(
          y_test, y_test_pred, target_names=class_names, digits=4
      )
  )
  print("Hold-Out Confusion Matrix:\n", cm)

  # 3. 5-Fold Stratified Cross-Validation
  pipeline = Pipeline([
      ("physics", StaticBatteryPhysicsTransformer(poly_degree=3)),
      (
          "clf",
          RandomForestClassifier(
              n_estimators=200, class_weight="balanced", random_state=42
          ),
      ),
  ])
  cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
  cv_scores = cross_validate(
      pipeline,
      X,
      y,
      cv=cv,
      scoring=["accuracy", "precision_macro", "recall_macro", "f1_macro"],
  )

  cv_summary = {
      metric: (
          f"{cv_scores[f'test_{metric}'].mean():.4f} ±"
          f" {cv_scores[f'test_{metric}'].std():.4f}"
      )
      for metric in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
  }
  print("\n--- 5-Fold Stratified Cross-Validation (Mean ± Std) ---")
  for k, v in cv_summary.items():
    print(f"  {k:18s}: {v}")

  importances = pd.Series(
      model.feature_importances_, index=X_train_phys.columns
  ).sort_values(ascending=True)

  return holdout_metrics, cv_summary, importances, X_test_phys, y_test


def plot_diagnostics(
    importances: pd.Series,
    X_test_phys: pd.DataFrame,
    y_test: pd.Series,
    class_names: list[str],
):
  fig, ax = plt.subplots(figsize=(7.5, 4.5))
  colors = [
      "#1f77b4" if col in ["soc", "temperature", "voltage"] else "#d95f02"
      for col in importances.index
  ]
  importances.plot(kind="barh", ax=ax, color=colors)
  ax.set_title(
      "Physics-Informed Model Feature Importance:\nRaw Measurements (Blue) vs."
      " Physics Residuals (Orange)"
  )
  ax.set_xlabel("Gini Importance")
  plt.tight_layout()
  fi_path = RESULTS_DIR / "mendeley_feature_importance.png"
  plt.savefig(fi_path, dpi=300)
  plt.close(fig)

  fig, ax = plt.subplots(figsize=(7.0, 5.0))
  for cls_idx, cls_label in enumerate(class_names):
    mask = y_test == cls_idx
    ax.scatter(
        X_test_phys.loc[mask, "delta_v_ocv"],
        X_test_phys.loc[mask, "delta_t"],
        label=cls_label,
        alpha=0.75,
        edgecolors="k",
        linewidths=0.4,
    )
  ax.axvline(0.0, color="gray", linestyle="--", linewidth=0.9)
  ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.9)
  ax.set_xlabel(
      r"Static Voltage Residual $\Delta V_{OCV} = V - OCV_{healthy}(SOC)$ [V]"
  )
  ax.set_ylabel(r"Thermal Residual $\Delta T = T - T_{healthy}(SOC)$ [°C]")
  ax.set_title("Mendeley Unseen Test Set: Physics Residual Space Separation")
  ax.legend()
  plt.tight_layout()
  res_path = RESULTS_DIR / "mendeley_residual_distributions.png"
  plt.savefig(res_path, dpi=300)
  plt.close(fig)
  print(f"\nSaved diagnostic plots:\n  - {fi_path}\n  - {res_path}")


def main():
  df_multi_raw, df_simple_raw = load_mendeley_datasets(ZIP_PATH, EXTRACT_DIR)
  df_multi = standardize_columns(df_multi_raw)

  multi_holdout, multi_cv, importances, X_test_phys, y_test = (
      run_holdout_and_cv_test(
          df_multi,
          "Mendeley_Multiple_Classification",
          ["0: Healthy", "1: Over-discharge", "2: Short circuit"],
      )
  )
  plot_diagnostics(
      importances,
      X_test_phys,
      y_test,
      ["0: Healthy", "1: Over-discharge", "2: Short circuit"],
  )

  report = {
      "Multiple_Classification": {
          "holdout_20pct": multi_holdout,
          "cv_5fold": multi_cv,
      }
  }

  if df_simple_raw is not None:
    df_simple = standardize_columns(df_simple_raw)
    simple_holdout, simple_cv, _, _, _ = run_holdout_and_cv_test(
        df_simple,
        "Mendeley_Simple_Classification",
        ["0: Healthy", "1: Unhealthy"],
    )
    report["Simple_Classification"] = {
        "holdout_20pct": simple_holdout,
        "cv_5fold": simple_cv,
    }

  report_path = RESULTS_DIR / "mendeley_test_report.json"
  with open(report_path, "w") as f:
    json.dump(report, f, indent=2)
  print(f"Saved full test metrics to: {report_path}")


if __name__ == "__main__":
  main()