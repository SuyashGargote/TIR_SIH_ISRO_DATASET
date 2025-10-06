import rasterio
import glob
import numpy as np
import os

GT_DIR = r"D:/SIH/final model/split_dataset/train/GT_thermal"
all_files = glob.glob(os.path.join(GT_DIR, "*.tif"))

tmin, tmax = np.inf, -np.inf

for f in all_files:
    with rasterio.open(f) as src:
        data = src.read(1).astype(np.float32)
        tmin = min(tmin, np.min(data))
        tmax = max(tmax, np.max(data))

print(f"Estimated Tmin: {tmin:.2f} K, Tmax: {tmax:.2f} K")
