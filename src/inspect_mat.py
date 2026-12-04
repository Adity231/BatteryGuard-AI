import scipy.io

mat = scipy.io.loadmat("data/raw/B0005.mat", simplify_cells=True)

keys = [k for k in mat.keys() if not k.startswith("__")]
print("Top-level keys:", keys)

battery_key = keys[0]
battery_struct = mat[battery_key]
print("Battery struct keys:", list(battery_struct.keys()))

cycles = battery_struct["cycle"]
print("Number of cycles:", len(cycles))
print("First cycle keys:", list(cycles[0].keys()))
print("First cycle type:", cycles[0]["type"])
print("First cycle data keys:", list(cycles[0]["data"].keys()))