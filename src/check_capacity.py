import scipy.io
import numpy as np

mat = scipy.io.loadmat("data/raw/B0005.mat", simplify_cells=True)
cycles = mat["B0005"]["cycle"]

discharge_cycles = [c for c in cycles if c["type"] == "discharge"]
print("Number of discharge cycles:", len(discharge_cycles))
print("Keys in a discharge cycle's data:", list(discharge_cycles[0]["data"].keys()))

# Check if Capacity exists and print the first few values
capacities = []
for c in discharge_cycles:
    cap = c["data"].get("Capacity", None)
    capacities.append(cap)

print("First 5 capacity values:", capacities[:5])
print("Last 5 capacity values:", capacities[-5:])
print("Min / Max capacity:", np.nanmin(capacities), "/", np.nanmax(capacities))