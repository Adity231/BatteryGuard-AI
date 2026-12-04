
import os
import json
import joblib
import numpy as np

# ---------------------------------------------
# Configuration
# ---------------------------------------------

MODEL_PATH = "results/correction_model.pkl"
THRESHOLD_PATH = "results/thresholds.json"
OUTPUT_DIR = "cpp/include"

FEATURES = [
    "current",
    "temperature",
    "soc",
    "ecm_pred",
    "v_rc"
]

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------
# Load trained Random Forest
# ---------------------------------------------

model = joblib.load(MODEL_PATH)

if len(model.estimators_) != 10:
    raise ValueError(
        f"Expected 10 trees, found {len(model.estimators_)}"
    )

if model.n_features_in_ != len(FEATURES):
    raise ValueError("Unexpected number of model features")

print("Model loaded successfully")
print("Number of trees:", len(model.estimators_))
print("Feature order:", FEATURES)

# ---------------------------------------------
# Helper: convert a NumPy array to C++ array
# ---------------------------------------------

def cpp_array(name, values, data_type, formatter):
    values = [formatter(v) for v in values]

    return (
        f"static const {data_type} {name}[] = {{\n    "
        + ", ".join(values)
        + "\n};\n"
    )

# ---------------------------------------------
# Generate ml_model.h
# ---------------------------------------------

header = """#ifndef BATTERYGUARD_ML_MODEL_H
#define BATTERYGUARD_ML_MODEL_H

// Auto-generated from the trained Python Random Forest.
// Feature order:
// 0: current
// 1: temperature
// 2: soc
// 3: ecm_pred
// 4: v_rc

namespace batteryguard {

"""

for tree_index, estimator in enumerate(model.estimators_):

    tree = estimator.tree_

    left = tree.children_left
    right = tree.children_right
    feature = tree.feature
    threshold = tree.threshold
    values = tree.value[:, 0, 0]

    prefix = f"tree_{tree_index}"

    header += cpp_array(
        f"{prefix}_left",
        left,
        "int",
        lambda x: str(int(x))
    )

    header += cpp_array(
        f"{prefix}_right",
        right,
        "int",
        lambda x: str(int(x))
    )

    header += cpp_array(
        f"{prefix}_feature",
        feature,
        "int",
        lambda x: str(int(x))
    )

    header += cpp_array(
        f"{prefix}_threshold",
        threshold,
        "double",
        lambda x: format(float(x), ".17g")
    )

    header += cpp_array(
        f"{prefix}_value",
        values,
        "double",
        lambda x: format(float(x), ".17g")
    )

    header += f"""
inline double predict_tree_{tree_index}(const float* x) {{
    int node = 0;

    while ({prefix}_left[node] != {prefix}_right[node]) {{
        int feature_index = {prefix}_feature[node];

        if (x[feature_index] <= {prefix}_threshold[node]) {{
            node = {prefix}_left[node];
        }} else {{
            node = {prefix}_right[node];
        }}
    }}

    return {prefix}_value[node];
}}

"""

header += """
// Average predictions from all Random Forest trees.
inline float predict_residual(const float* x) {
    double total = 0.0;

"""

for i in range(len(model.estimators_)):
    header += f"    total += predict_tree_{i}(x);\n"

header += f"""
    return static_cast<float>(
        total / {len(model.estimators_)}.0
    );
}}

}} // namespace batteryguard

#endif
"""

model_output = os.path.join(OUTPUT_DIR, "ml_model.h")

with open(model_output, "w") as f:
    f.write(header)

# ---------------------------------------------
# Generate thresholds.h
# ---------------------------------------------

with open(THRESHOLD_PATH) as f:
    threshold_data = json.load(f)

fault_threshold = float(
    threshold_data["healthy_validation_p99"]
)

threshold_header = f"""#ifndef BATTERYGUARD_THRESHOLDS_H
#define BATTERYGUARD_THRESHOLDS_H

namespace batteryguard {{

static const float FAULT_THRESHOLD =
    {format(fault_threshold, '.10g')}f;

}} // namespace batteryguard

#endif
"""

threshold_output = os.path.join(
    OUTPUT_DIR, "thresholds.h"
)

with open(threshold_output, "w") as f:
    f.write(threshold_header)

# ---------------------------------------------
# Export information
# ---------------------------------------------

print("\\nC++ export completed successfully!")

print("Model header:", model_output)
print("Threshold header:", threshold_output)
print("Trees exported:", len(model.estimators_))
print("Fault threshold:", fault_threshold)
print("Feature count:", model.n_features_in_)
