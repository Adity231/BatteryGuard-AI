
import os
import joblib
import numpy as np
import pandas as pd

FEATURES = [
    "current",
    "temperature",
    "soc",
    "ecm_pred",
    "v_rc"
]

os.makedirs("cpp/test", exist_ok=True)

model = joblib.load("results/correction_model.pkl")

df = pd.read_csv("data/processed/clean_with_ecm.csv")
test = df[df["cycle"].between(143, 168)].copy()

# Select 10 evenly distributed test samples
indices = np.linspace(
    0, len(test) - 1, 10, dtype=int
)

samples = test.iloc[indices].copy()

X = samples[FEATURES].to_numpy(dtype=np.float64)
predictions = model.predict(X)

# Generate C++ test header
with open("cpp/test/test_vectors.h", "w") as f:

    f.write("#ifndef BATTERYGUARD_TEST_VECTORS_H\n")
    f.write("#define BATTERYGUARD_TEST_VECTORS_H\n\n")

    f.write("namespace batteryguard_test {\n\n")

    f.write("static const float test_inputs[10][5] = {\n")

    for row in X:
        values = ", ".join(
            f"{float(value):.17g}" +
            ("" if "." in f"{float(value):.17g}" or
            "e" in f"{float(value):.17g}" else ".0")
            + "f"
            for value in row
        )
        f.write(f"    {{{values}}},\n")

    f.write("};\n\n")

    f.write("static const double expected[10] = {\n")

    for value in predictions:
        f.write(f"    {value:.17g},\n")

    f.write("};\n\n")

    f.write("}\n\n#endif\n")

print("Generated: cpp/test/test_vectors.h")
print("\nPython reference predictions:")

for i, value in enumerate(predictions):
    print(f"Sample {i}: {value:.10f}")
