import os
import glob
import cv2
import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim

# ---------------- CONFIG ---------------- #
DATA_DIR = r"D:\SIH\final model\split_dataset"  # Your processed dataset
BATCH_SIZE = 16
EPOCHS = 15
LR = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- Dataset ---------------- #
class ThermalSRDataset(Dataset):
    def __init__(self, root_dir, split="train"):
        self.rgb_dir = os.path.join(root_dir, split, "Optical_RGB")
        self.lr_dir = os.path.join(root_dir, split, "LR_thermal")
        self.gt_dir = os.path.join(root_dir, split, "GT_thermal")

        self.rgb_files = sorted(glob.glob(os.path.join(self.rgb_dir, "*.png")))
        self.lr_files = sorted(glob.glob(os.path.join(self.lr_dir, "*.tif")))
        self.gt_files = sorted(glob.glob(os.path.join(self.gt_dir, "*.tif")))

    def __len__(self):
        return len(self.rgb_files)

    def __getitem__(self, idx):
        # Load RGB
        rgb = cv2.imread(self.rgb_files[idx], cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        rgb = torch.from_numpy(rgb.transpose(2,0,1))  # [C,H,W]

        # Load LR & GT thermal
        with rasterio.open(self.lr_files[idx]) as src:
            lr = src.read(1).astype(np.float32)
        with rasterio.open(self.gt_files[idx]) as src:
            gt = src.read(1).astype(np.float32)

        # Normalize thermal to 0-1
        lr = (lr - lr.min()) / (lr.max() - lr.min() + 1e-6)
        gt = (gt - gt.min()) / (gt.max() - gt.min() + 1e-6)

        lr = torch.from_numpy(lr).unsqueeze(0)
        gt = torch.from_numpy(gt).unsqueeze(0)

        return rgb, lr, gt

# ---------------- Model ---------------- #
class FusionSRNet(nn.Module):
    def __init__(self):
        super().__init__()
        # RGB branch
        self.rgb_conv = nn.Sequential(
            nn.Conv2d(3,64,3,padding=1), nn.ReLU(),
            nn.Conv2d(64,64,3,padding=1), nn.ReLU()
        )
        # Thermal branch
        self.thermal_conv = nn.Sequential(
            nn.Conv2d(1,64,3,padding=1), nn.ReLU(),
            nn.Conv2d(64,64,3,padding=1), nn.ReLU()
        )
        # Fusion
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(128,64,3,padding=1), nn.ReLU(),
            nn.Conv2d(64,1,3,padding=1)
        )

    def forward(self, rgb, lr_thermal):
        # Upsample LR thermal to match RGB size
        lr_upsampled = F.interpolate(lr_thermal, size=(rgb.size(2), rgb.size(3)), mode='bilinear', align_corners=False)
        r = self.rgb_conv(rgb)
        t = self.thermal_conv(lr_upsampled)
        x = torch.cat([r,t], dim=1)
        out = self.fusion_conv(x)
        return out

# ---------------- Metrics ---------------- #
def compute_metrics(pred, gt):
    pred_np = pred.detach().cpu().numpy().squeeze()
    gt_np = gt.detach().cpu().numpy().squeeze()
    psnr = compare_psnr(gt_np, pred_np, data_range=1.0)
    ssim = compare_ssim(gt_np, pred_np, data_range=1.0)
    rmse = np.sqrt(np.mean((gt_np - pred_np)**2))
    return psnr, ssim, rmse

# ---------------- Train & Evaluate ---------------- #
def train_and_evaluate():
    # Data
    train_dataset = ThermalSRDataset(DATA_DIR, split="train")
    test_dataset  = ThermalSRDataset(DATA_DIR, split="test")
    eval_dataset  = ThermalSRDataset(DATA_DIR, split="eval")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader  = DataLoader(test_dataset, batch_size=1, shuffle=False)
    eval_loader  = DataLoader(eval_dataset, batch_size=1, shuffle=False)

    # Model, loss, optimizer
    model = FusionSRNet().to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # Logging
    train_losses = []
    psnr_list, ssim_list, rmse_list = [], [], []

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0
        for rgb, lr, gt in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            rgb, lr, gt = rgb.to(DEVICE), lr.to(DEVICE), gt.to(DEVICE)
            optimizer.zero_grad()
            pred = model(rgb, lr)
            loss = criterion(pred, gt)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        avg_loss = running_loss/len(train_loader)
        train_losses.append(avg_loss)
        print(f"Epoch {epoch+1}, Loss: {avg_loss:.6f}")

        # Evaluate on eval set
        model.eval()
        psnr_tmp, ssim_tmp, rmse_tmp = [], [], []
        with torch.no_grad():
            for rgb, lr, gt in eval_loader:
                rgb, lr, gt = rgb.to(DEVICE), lr.to(DEVICE), gt.to(DEVICE)
                pred = model(rgb, lr)
                psnr, ssim, rmse = compute_metrics(pred, gt)
                psnr_tmp.append(psnr)
                ssim_tmp.append(ssim)
                rmse_tmp.append(rmse)
        psnr_avg = np.mean(psnr_tmp)
        ssim_avg = np.mean(ssim_tmp)
        rmse_avg = np.mean(rmse_tmp)
        psnr_list.append(psnr_avg)
        ssim_list.append(ssim_avg)
        rmse_list.append(rmse_avg)
        print(f"Eval PSNR: {psnr_avg:.2f}, SSIM: {ssim_avg:.4f}, RMSE: {rmse_avg:.4f}")

    # Plot loss & metrics
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.plot(train_losses, label="Train Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Training Loss"); plt.legend()
    plt.subplot(1,2,2)
    plt.plot(psnr_list,label="PSNR"); plt.plot(ssim_list,label="SSIM"); plt.plot(rmse_list,label="RMSE")
    plt.xlabel("Epoch"); plt.ylabel("Metric"); plt.title("Eval Metrics"); plt.legend()
    plt.show()

    # Save model
    torch.save(model.state_dict(), "fusion_srnet.pth")
    print("✅ Training completed and model saved!")

# ---------------- Run ---------------- #
if __name__ == "__main__":
    train_and_evaluate()
