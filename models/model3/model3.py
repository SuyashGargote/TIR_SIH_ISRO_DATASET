import os
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import rasterio
import numpy as np
import cv2
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric

# ---------------- Device ---------------- #
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- Dataset ---------------- #
class ThermalPatchDataset(Dataset):
    """
    Handles one RGB image paired with two thermal images (B10 & B11).
    Returns: rgb [3,H,W], lr_thermal [2,H,W], gt_thermal [2,H,W]
    """
    def __init__(self, root_dir, split="train", patch_size=256):
        self.rgb_dir = os.path.join(root_dir, split, "Optical_RGB")
        self.lr_dir  = os.path.join(root_dir, split, "LR_thermal")
        self.gt_dir  = os.path.join(root_dir, split, "GT_thermal")
        self.patch_size = patch_size

        # Get RGB base names
        rgb_files = [f.split('_RGB')[0] for f in os.listdir(self.rgb_dir) if f.endswith(".png")]

        # Keep only files that have both thermal bands
        self.files = []
        for f in rgb_files:
            b10 = f"{f}_B10.tif"
            b11 = f"{f}_B11.tif"
            if os.path.exists(os.path.join(self.lr_dir, b10)) and os.path.exists(os.path.join(self.lr_dir, b11)) \
               and os.path.exists(os.path.join(self.gt_dir, b10)) and os.path.exists(os.path.join(self.gt_dir, b11)):
                self.files.append(f)
        print(f"[DEBUG] Found {len(self.files)} RGB files with both thermal bands in {split} split")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        base = self.files[idx]

        # Load RGB
        rgb_path = os.path.join(self.rgb_dir, f"{base}_RGB.png")
        rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # Load LR thermal bands
        lr = []
        for band in ["B10","B11"]:
            with rasterio.open(os.path.join(self.lr_dir, f"{base}_{band}.tif")) as src:
                temp = src.read(1).astype(np.float32)
                lr.append((temp - temp.mean())/(temp.std()+1e-6))
        lr = np.stack(lr, axis=0)  # [2,H,W]

        # Load GT thermal bands
        gt = []
        for band in ["B10","B11"]:
            with rasterio.open(os.path.join(self.gt_dir, f"{base}_{band}.tif")) as src:
                temp = src.read(1).astype(np.float32)
                gt.append((temp - temp.mean())/(temp.std()+1e-6))
        gt = np.stack(gt, axis=0)

        # Random patch crop
        H, W = lr.shape[1:]
        ps = self.patch_size
        if H > ps and W > ps:
            top = random.randint(0, H-ps)
            left = random.randint(0, W-ps)
            rgb = rgb[top:top+ps, left:left+ps, :]
            lr  = lr[:, top:top+ps, left:left+ps]
            gt  = gt[:, top:top+ps, left:left+ps]

        # To tensor
        rgb = torch.from_numpy(rgb.transpose(2,0,1))  # [3,H,W]
        lr  = torch.from_numpy(lr)
        gt  = torch.from_numpy(gt)

        return rgb, lr, gt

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
    """
    Input: RGB [3,H,W], LR thermal [2,H,W]
    Output: HR thermal [2,H,W] (same size as input patch)
    """
    def __init__(self):
        super().__init__()

        # RGB encoder
        self.rgb_enc = nn.Sequential(
            nn.Conv2d(3,64,3,padding=1), nn.ReLU(inplace=True),
            ResidualBlock(64), ResidualBlock(64)
        )
        # Thermal encoder
        self.thermal_enc = nn.Sequential(
            nn.Conv2d(2,64,3,padding=1), nn.ReLU(inplace=True),
            ResidualBlock(64)
        )
        # Attention fusion
        self.attention = nn.Sequential(
            nn.Conv2d(128, 128, 1), nn.Sigmoid()
        )
        # Fusion
        self.fusion = nn.Sequential(
            ResidualBlock(128),
            nn.Conv2d(128,64,3,padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64,2,3,padding=1)  # 2 thermal bands
        )

    def forward(self, rgb, thermal):
        thermal_up = F.interpolate(thermal, size=rgb.shape[2:], mode='bilinear', align_corners=False)
        r = self.rgb_enc(rgb)
        t = self.thermal_enc(thermal_up)
        x = torch.cat([r,t], dim=1)
        x = x * self.attention(x)
        out = self.fusion(x)
        return out

# ---------------- Loss ---------------- #
def edge_loss(pred, gt):
    dx = torch.abs(pred[:,:,1:,:] - pred[:,:,:-1,:])
    dy = torch.abs(pred[:,:,:,1:] - pred[:,:,:,:-1])
    dx_gt = torch.abs(gt[:,:,1:,:] - gt[:,:,:-1,:])
    dy_gt = torch.abs(gt[:,:,:,1:] - gt[:,:,:,:-1])
    return ((dx-dx_gt)**2).mean() + ((dy-dy_gt)**2).mean()

def compute_metrics(pred, gt):
    pred_np = pred.detach().cpu().numpy()
    gt_np   = gt.detach().cpu().numpy()
    psnr_list, ssim_list, rmse_list = [], [], []
    for c in range(pred_np.shape[1]):
        psnr_list.append(psnr_metric(gt_np[0,c], pred_np[0,c], data_range=1.0))
        ssim_list.append(ssim_metric(gt_np[0,c], pred_np[0,c], data_range=1.0))
        rmse_list.append(np.sqrt(((gt_np[0,c]-pred_np[0,c])**2).mean()))
    return np.mean(psnr_list), np.mean(ssim_list), np.mean(rmse_list)

# ---------------- Training ---------------- #
def train_and_evaluate(DATA_DIR):
    train_dataset = ThermalPatchDataset(DATA_DIR, split="train", patch_size=256)
    val_dataset   = ThermalPatchDataset(DATA_DIR, split="val", patch_size=256)

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=2)

    model = FusionSRNet().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.MSELoss()
    scaler = torch.cuda.amp.GradScaler()  # fixed for your PyTorch

    EPOCHS = 15
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for rgb, lr, gt in loop:
            rgb, lr, gt = rgb.to(DEVICE), lr.to(DEVICE), gt.to(DEVICE)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast():  # fixed AMP
                pred = model(rgb, lr)
                loss = criterion(pred, gt) + 0.1*edge_loss(pred, gt)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item()
            loop.set_postfix(loss=loss.item())
        print(f"Epoch {epoch+1}: Train Loss={running_loss/len(train_loader):.4f}")

        # Validation
        model.eval()
        psnr_list, ssim_list, rmse_list = [], [], []
        with torch.no_grad():
            for rgb, lr, gt in val_loader:
                rgb, lr, gt = rgb.to(DEVICE), lr.to(DEVICE), gt.to(DEVICE)
                pred = model(rgb, lr)
                p,s,r = compute_metrics(pred, gt)
                psnr_list.append(p); ssim_list.append(s); rmse_list.append(r)
        print(f"Validation: PSNR={np.mean(psnr_list):.2f}, SSIM={np.mean(ssim_list):.4f}, RMSE={np.mean(rmse_list):.4f}")

    # Save model
    torch.save(model.state_dict(), "fusion_srnet_B10B11_bs16.pth")
    print("✅ Model training completed and saved!")

if __name__ == "__main__":
    DATA_DIR = r"D:\SIH\final model\split_dataset"
    train_and_evaluate(DATA_DIR)
