import os
import glob
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from skimage.metrics import structural_similarity as ssim
from math import sqrt

# -----------------------------
# Utilities: PSNR, SSIM, RMSE
# -----------------------------
def psnr(pred, target):
    mse = F.mse_loss(pred, target)
    if mse == 0:
        return 100
    return 20 * torch.log10(1.0 / torch.sqrt(mse))

def compute_ssim(pred, target):
    pred = pred.squeeze().cpu().numpy().transpose(1,2,0)
    target = target.squeeze().cpu().numpy().transpose(1,2,0)
    return ssim(pred, target, channel_axis=2, data_range=target.max()-target.min())

def rmse(pred, target):
    return torch.sqrt(F.mse_loss(pred, target)).item()

# -----------------------------
# Dataset
# -----------------------------
class ThermalFusionDataset(Dataset):
    def __init__(self, root_dir, split="train", target_size=(128,128)):
        self.rgb_dir = os.path.join(root_dir, split, "Optical_RGB")
        self.gt_dir = os.path.join(root_dir, split, "GT_thermal")
        self.lr_dir = os.path.join(root_dir, split, "LR_thermal")
        self.target_size = target_size

        self.samples = []
        rgb_files = sorted(glob.glob(os.path.join(self.rgb_dir, "*.png")))
        print(f"🔍 Scanning {len(rgb_files)} RGB files for matching thermal bands...")
        for idx, rgb_path in enumerate(tqdm(rgb_files)):
            gt_files = sorted([f for f in glob.glob(os.path.join(self.gt_dir, f"{idx}_B*.tif"))])
            lr_files = sorted([f for f in glob.glob(os.path.join(self.lr_dir, f"{idx}_B*.tif"))])
            if len(gt_files) == 2 and len(lr_files) == 2:
                self.samples.append((rgb_path, gt_files, lr_files))
        print(f"✅ Found {len(self.samples)} valid samples.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rgb_path, gt_paths, lr_paths = self.samples[idx]
        rgb = Image.open(rgb_path).convert("RGB").resize(self.target_size)
        rgb = np.array(rgb).astype(np.float32)/255.0
        rgb = torch.from_numpy(rgb.transpose(2,0,1)).float()

        gt_list = []
        lr_list = []
        for g,l in zip(gt_paths, lr_paths):
            gt_img = np.array(Image.open(g).resize(self.target_size)).astype(np.float32)/255.0
            lr_img = np.array(Image.open(l).resize(self.target_size)).astype(np.float32)/255.0
            gt_list.append(torch.from_numpy(gt_img).unsqueeze(0))
            lr_list.append(torch.from_numpy(lr_img).unsqueeze(0))

        gt = torch.cat(gt_list, dim=0)  # [2,H,W]
        lr = torch.cat(lr_list, dim=0)  # [2,H,W]
        return rgb, lr, gt

# -----------------------------
# Model Components
# -----------------------------
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x):
        return x + self.conv2(self.relu(self.conv1(x)))

class FusionAttention(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv2d(channels*2, channels, 1),
            nn.ReLU(),
            nn.Conv2d(channels, 1, 1),
            nn.Sigmoid()
        )
    def forward(self, rgb_feat, th_feat):
        fusion = torch.cat([rgb_feat, th_feat], dim=1)
        mask = self.attn(fusion)
        return mask * rgb_feat + (1 - mask) * th_feat

class FusionEDSRRefine(nn.Module):
    def __init__(self, scale=4, num_res_blocks=8, num_feats=64):
        super().__init__()
        self.rgb_head = nn.Conv2d(3, num_feats, 3, padding=1)
        self.th_head = nn.Conv2d(2, num_feats, 3, padding=1)
        self.attn = FusionAttention(num_feats)
        self.res_blocks = nn.Sequential(*[ResidualBlock(num_feats) for _ in range(num_res_blocks)])
        self.upsample = nn.Sequential(
            nn.Conv2d(num_feats, num_feats*scale*scale, 3, padding=1),
            nn.PixelShuffle(scale),
            nn.Conv2d(num_feats, 2, 3, padding=1)
        )
    def forward(self, rgb, th):
        rgb_feat = self.rgb_head(rgb)
        th_feat = self.th_head(th)
        fused = self.attn(rgb_feat, th_feat)
        out = self.res_blocks(fused)
        return self.upsample(out)

# -----------------------------
# Physics-aware Loss
# -----------------------------
def physics_conservation_loss(pred, lr_up):
    return torch.abs(pred.mean() - lr_up.mean())

# -----------------------------
# Training Loop
# -----------------------------
def train_model(model, dataloader, epochs=10, lr=1e-4, device="cuda"):
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()
    l1 = nn.L1Loss()

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        pbar = tqdm(dataloader, desc=f"Epoch [{epoch+1}/{epochs}]")
        for rgb, lr_th, gt_th in pbar:
            rgb, lr_th, gt_th = rgb.to(device), lr_th.to(device), gt_th.to(device)
            # Bicubic upsample LR thermal to GT size
            lr_up = F.interpolate(lr_th, size=gt_th.shape[2:], mode="bicubic", align_corners=False)
            pred = model(rgb, lr_th)

            mse_loss = mse(pred, gt_th)
            l1_loss = l1(pred, gt_th)
            phys_loss = physics_conservation_loss(pred, lr_up)
            loss = 0.4*mse_loss + 0.4*l1_loss + 0.2*phys_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        print(f"Epoch [{epoch+1}/{epochs}] - Avg Loss: {epoch_loss/len(dataloader):.6f}")

# -----------------------------
# Evaluation
# -----------------------------
def evaluate_model(model, dataloader, device="cuda"):
    model.eval()
    psnr_total, ssim_total, rmse_total = 0, 0, 0
    with torch.no_grad():
        for rgb, lr_th, gt_th in tqdm(dataloader, desc="Evaluating"):
            rgb, lr_th, gt_th = rgb.to(device), lr_th.to(device), gt_th.to(device)
            lr_up = F.interpolate(lr_th, size=gt_th.shape[2:], mode="bicubic", align_corners=False)
            pred = model(rgb, lr_th)
            psnr_total += psnr(pred, gt_th).item()
            ssim_total += compute_ssim(pred, gt_th)
            rmse_total += rmse(pred, gt_th)
    n = len(dataloader)
    print(f"PSNR: {psnr_total/n:.2f}, SSIM: {ssim_total/n:.4f}, RMSE: {rmse_total/n:.4f}")

# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    DATA_DIR = "D:/SIH/final model/split_dataset"
    BATCH_SIZE = 16
    EPOCHS = 10
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = ThermalFusionDataset(DATA_DIR, split="train", target_size=(128,128))
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

    val_dataset = ThermalFusionDataset(DATA_DIR, split="eval", target_size=(128,128))
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    model = FusionEDSRRefine(scale=4, num_res_blocks=8)
    train_model(model, dataloader, epochs=EPOCHS, lr=1e-4, device=DEVICE)

    evaluate_model(model, val_loader, device=DEVICE)
