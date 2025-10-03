import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import rasterio
import numpy as np

# ---------------- Device ---------------- #
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- Residual Block ---------------- #
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1)
        )
    def forward(self, x):
        return x + self.conv(x)

# ---------------- Fusion SRNet ---------------- #
class FusionSRNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb_enc = nn.Sequential(
            nn.Conv2d(3,64,3,padding=1), nn.ReLU(inplace=True),
            ResidualBlock(64), ResidualBlock(64)
        )
        self.thermal_enc = nn.Sequential(
            nn.Conv2d(2,64,3,padding=1), nn.ReLU(inplace=True),
            ResidualBlock(64)
        )
        self.attention = nn.Sequential(
            nn.Conv2d(128,128,1), nn.Sigmoid()
        )
        self.fusion = nn.Sequential(
            ResidualBlock(128),
            nn.Conv2d(128,64,3,padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64,2,3,padding=1)  # output 2 bands
        )
    def forward(self, rgb, thermal):
        thermal_up = F.interpolate(thermal, size=rgb.shape[2:], mode="bilinear", align_corners=False)
        r = self.rgb_enc(rgb)
        t = self.thermal_enc(thermal_up)
        x = torch.cat([r,t], dim=1)
        x = x * self.attention(x)
        return self.fusion(x)

# ---------------- Helper Functions ---------------- #
def load_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)/255.0
    return torch.from_numpy(img.transpose(2,0,1)).unsqueeze(0)

def load_thermal(b10_path, b11_path):
    bands = []
    for path in [b10_path, b11_path]:
        with rasterio.open(path) as src:
            arr = src.read(1).astype(np.float32)
            arr = (arr - arr.mean())/(arr.std()+1e-6)
            bands.append(arr)
    arr = np.stack(bands, axis=0)  # [2,H,W]
    return torch.from_numpy(arr).unsqueeze(0)

def save_output(pred, save_dir, base_name):
    os.makedirs(save_dir, exist_ok=True)
    pred = pred.detach().cpu().numpy()[0]  # [2,H,W]
    for i, band in enumerate(["B10_SR","B11_SR"]):
        out = (pred[i] - pred[i].min())/(pred[i].max()-pred[i].min()+1e-6)
        out_path = os.path.join(save_dir, f"{base_name}_{band}.png")
        cv2.imwrite(out_path, (out*255).astype(np.uint8))
        print(f"Saved {out_path}")

# ---------------- Inference ---------------- #
def run_inference(model_path, rgb_path, b10_path, b11_path, save_dir="outputs"):
    # Load model
    model = FusionSRNet().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    # Load inputs
    rgb = load_rgb(rgb_path).to(DEVICE)     # [1,3,H,W]
    thermal = load_thermal(b10_path, b11_path).to(DEVICE)  # [1,2,H,W]

    # Inference
    with torch.no_grad():
        pred = model(rgb, thermal)

    # Save outputs
    base = os.path.basename(rgb_path).split("_RGB")[0]
    save_output(pred, save_dir, base)

if __name__ == "__main__":
    # 🔹 Change these paths to your test image files
    MODEL_PATH = r"D:\SIH\final model\models\model3\fusion_srnet_B10B11_bs16.pth"
    RGB_PATH   = r"D:\SIH\final model\split_dataset\test\Optical_RGB\1_RGB.png"
    B10_PATH   = r"D:\SIH\final model\split_dataset\test\LR_thermal\1_B10.tif"
    B11_PATH   = r"D:\SIH\final model\split_dataset\test\LR_thermal\1_B11.tif"

    run_inference(MODEL_PATH, RGB_PATH, B10_PATH, B11_PATH, save_dir="SR_outputs")
