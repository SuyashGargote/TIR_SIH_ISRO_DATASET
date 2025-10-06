import rasterio
import numpy as np
import glob
import os

DATA_DIR = r"D:\SIH\isro_dataset\ssl4eo_l_oli_tirs_toa_benchmark"

# check one file
sample_file = glob.glob(os.path.join(DATA_DIR, "*", "*", "all_bands.tif"))[0]
print("Inspecting:", sample_file)

with rasterio.open(sample_file) as src:
    arr = src.read().astype(np.float32)
    print(f"Shape: {arr.shape} (bands, height, width)")
    for i in range(arr.shape[0]):
        band = arr[i]
        print(f"Band {i+1}: min={band.min():.3f}, max={band.max():.3f}, mean={band.mean():.3f}, unique={len(np.unique(band))}")
