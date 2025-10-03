import torch
import matplotlib.pyplot as plt
import rasterio
import cv2
import numpy as np
from model1 import FusionSRNet  # make sure model1.py has your FusionSRNet definition

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "fusion_srnet.pth"

# ---- Load model ---- #
model = FusionSRNet().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))

model.eval()

def normalize_band(band):
    band = band.astype(np.float32)
    band = (band - band.min()) / (band.max() - band.min() + 1e-6)
    return band

def predict(rgb_path, lr_path, gt_path=None):
    # Load RGB
    rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb_tensor = torch.from_numpy(rgb.transpose(2,0,1)).unsqueeze(0).to(DEVICE)

    # Load LR thermal
    with rasterio.open(lr_path) as src:
        lr = src.read(1).astype(np.float32)
    lr = normalize_band(lr)
    lr_tensor = torch.from_numpy(lr).unsqueeze(0).unsqueeze(0).to(DEVICE)

    # Predict
    with torch.no_grad():
        pred = model(rgb_tensor, lr_tensor).cpu().squeeze().numpy()

    # Normalize prediction
    pred = normalize_band(pred)

    # Visualization
    plt.figure(figsize=(12,4))
    plt.subplot(1,3,1); plt.imshow(rgb); plt.title("RGB"); plt.axis("off")
    plt.subplot(1,3,2); plt.imshow(lr, cmap="inferno"); plt.title("LR Thermal"); plt.axis("off")
    plt.subplot(1,3,3); plt.imshow(pred, cmap="inferno"); plt.title("Predicted Thermal"); plt.axis("off")

    if gt_path:
        with rasterio.open(gt_path) as src:
            gt = src.read(1).astype(np.float32)
        gt = normalize_band(gt)
        plt.figure(figsize=(6,6))
        plt.subplot(1,2,1); plt.imshow(gt, cmap="inferno"); plt.title("GT Thermal"); plt.axis("off")
        plt.subplot(1,2,2); plt.imshow(pred, cmap="inferno"); plt.title("Predicted Thermal"); plt.axis("off")

    plt.show()

# Example usage:
predict("D:/SIH/final model/split_dataset/train/Optical_RGB/0_RGB.png",
         "D:/SIH/final model/split_dataset/train/LR_thermal/0_B10.tif",
         "D:/SIH/final model/split_dataset/train/GT_thermal/0_B10.tif")
