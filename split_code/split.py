
import os
import glob
import cv2
import numpy as np
import rasterio
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader

# --------------------
# CONFIG
# --------------------
DATA_DIR = r"D:\SIH\isro_dataset\ssl4eo_l_oli_tirs_toa_benchmark"
OUTPUT_DIR = r"D:\SIH\processed_dataset_final"
SR_SCALE = 4  # Super-resolution scale (downsampling factor)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --------------------
# Utility Functions
# --------------------
def normalize_band(band):
    """Normalize band for visualization (0–255)."""
    band = band.astype(np.float32)
    band = (band - band.min()) / (band.max() - band.min() + 1e-6)
    return (band * 255).astype(np.uint8)

def ensure_dirs(split):
    """Ensure output directories exist for each split."""
    for sub in ["Optical_RGB", "GT_thermal", "LR_thermal"]:
        os.makedirs(os.path.join(OUTPUT_DIR, split, sub), exist_ok=True)

def process_file(filepath, split, idx, sr_scale=SR_SCALE):
    """Process one TIFF into RGB + GT thermal + LR thermal."""
    try:
        with rasterio.open(filepath) as src:
            all_bands = src.read().astype(np.float32)

            # ---- Optical RGB (Bands 2,3,4) ---- #
            blue = normalize_band(all_bands[1])
            green = normalize_band(all_bands[2])
            red = normalize_band(all_bands[3])
            rgb = np.stack([red, green, blue], axis=-1)
            rgb_path = os.path.join(OUTPUT_DIR, split, "Optical_RGB", f"{idx}_RGB.png")
            cv2.imwrite(rgb_path, rgb)

            # ---- Thermal GT & LR (Bands 10 & 11) ---- #
            for b, band in [(10, all_bands[9]), (11, all_bands[10])]:
                # Save GT thermal
                gt_path = os.path.join(OUTPUT_DIR, split, "GT_thermal", f"{idx}_B{b}.tif")
                with rasterio.open(
                    gt_path, "w",
                    driver="GTiff",
                    height=band.shape[0],
                    width=band.shape[1],
                    count=1,
                    dtype="float32"
                ) as dst:
                    dst.write(band, 1)

                # Create LR thermal (downsampled)
                h, w = band.shape
                lr_img = cv2.resize(band, (w // sr_scale, h // sr_scale), interpolation=cv2.INTER_CUBIC)
                lr_path = os.path.join(OUTPUT_DIR, split, "LR_thermal", f"{idx}_B{b}.tif")
                with rasterio.open(
                    lr_path, "w",
                    driver="GTiff",
                    height=lr_img.shape[0],
                    width=lr_img.shape[1],
                    count=1,
                    dtype="float32"
                ) as dst:
                    dst.write(lr_img, 1)

            print(f"✅ Processed {filepath}")

    except Exception as e:
        print(f"⚠️ Error processing {filepath}: {e}")

# --------------------
# Dataset Split
# --------------------
# Accept .tif/.tiff (case-insensitive)
all_files = []
for ext in ["tif", "TIF", "tiff", "TIFF"]:
    all_files += glob.glob(os.path.join(DATA_DIR, "*", "*", f"all_bands.{ext}"))

print(f"Total .tif/.tiff files found: {len(all_files)}")
print("Sample files:", all_files[:3])

if len(all_files) == 0:
    raise RuntimeError("❌ No all_bands.tif/.tiff files found! Check DATA_DIR or filenames.")

# Train (70%), Test (20%), Eval (10%)
train_files, temp_files = train_test_split(all_files, test_size=0.3, random_state=42)
test_files, eval_files = train_test_split(temp_files, test_size=0.33, random_state=42)

splits = {
    "train": train_files,
    "test": test_files,
    "eval": eval_files
}

# Process each split
for split, files in splits.items():
    print(f"\nProcessing {split} set with {len(files)} files...")
    ensure_dirs(split)
    for idx, file in enumerate(files):
        process_file(file, split, idx)

print("\n🎉 Dataset split completed!")

# --------------------
# PyTorch Dataset Class
# --------------------
class ThermalSRDataset(Dataset):
    def __init__(self, root_dir, split="train", transform=None):
        self.rgb_dir = os.path.join(root_dir, split, "Optical_RGB")
        self.gt_dir = os.path.join(root_dir, split, "GT_thermal")
        self.lr_dir = os.path.join(root_dir, split, "LR_thermal")

        self.rgb_files = sorted(glob.glob(os.path.join(self.rgb_dir, "*.png")))
        self.gt_files = sorted(glob.glob(os.path.join(self.gt_dir, "*.tif")))
        self.lr_files = sorted(glob.glob(os.path.join(self.lr_dir, "*.tif")))

        self.transform = transform

    def __len__(self):
        return len(self.rgb_files)

    def __getitem__(self, idx):
        # Load RGB
        rgb = cv2.imread(self.rgb_files[idx], cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # Load GT and LR thermal
        with rasterio.open(self.gt_files[idx]) as src:
            gt = src.read(1).astype(np.float32)
        with rasterio.open(self.lr_files[idx]) as src:
            lr = src.read(1).astype(np.float32)

        # Normalize thermal values to 0–1
        gt_norm = (gt - gt.min()) / (gt.max() - gt.min() + 1e-6)
        lr_norm = (lr - lr.min()) / (lr.max() - lr.min() + 1e-6)

        # Convert to tensors
        rgb = torch.from_numpy(rgb.transpose(2, 0, 1))  # [C,H,W]
        gt = torch.from_numpy(gt_norm).unsqueeze(0)     # [1,H,W]
        lr = torch.from_numpy(lr_norm).unsqueeze(0)     # [1,H,W]

        return rgb, lr, gt

# --------------------
# Example Loader
# --------------------
if __name__ == "__main__":
    dataset = ThermalSRDataset(OUTPUT_DIR, split="train")
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

    for rgb, lr, gt in dataloader:
        print("Batch shapes -> RGB:", rgb.shape, "LR:", lr.shape, "GT:", gt.shape)
        break

