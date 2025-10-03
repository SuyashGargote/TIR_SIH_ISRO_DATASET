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
from torchvision import models
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric

# ---------------- Device ---------------- #
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# ---------------- Dataset ---------------- #
class ThermalPatchDataset(Dataset):
    """Handles one RGB image paired with two thermal images (B10 & B11)."""
    def __init__(self, root_dir, split="train", patch_size=256):
        self.rgb_dir = os.path.join(root_dir, split, "Optical_RGB")
        self.lr_dir  = os.path.join(root_dir, split, "LR_thermal")
        self.gt_dir  = os.path.join(root_dir, split, "GT_thermal")
        self.patch_size = patch_size

        rgb_files = [f.split('_RGB')[0] for f in os.listdir(self.rgb_dir) if f.endswith(".png")]
        self.files = []
        for f in rgb_files:
            b10 = f"{f}_B10.tif"
            b11 = f"{f}_B11.tif"
            if os.path.exists(os.path.join(self.lr_dir, b10)) and os.path.exists(os.path.join(self.lr_dir, b11)) \
               and os.path.exists(os.path.join(self.gt_dir, b10)) and os.path.exists(os.path.join(self.gt_dir, b11)):
                self.files.append(f)
        print(f"[Dataset {split}] Found {len(self.files)} samples with both B10/B11")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        base = self.files[idx]

        # RGB
        rgb_path = os.path.join(self.rgb_dir, f"{base}_RGB.png")
        rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # LR thermal
        lr = []
        for band in ["B10","B11"]:
            with rasterio.open(os.path.join(self.lr_dir, f"{base}_{band}.tif")) as src:
                temp = src.read(1).astype(np.float32)
                lr.append((temp - temp.mean())/(temp.std()+1e-6))
        lr = np.stack(lr, axis=0)

        # GT thermal
        gt = []
        for band in ["B10","B11"]:
            with rasterio.open(os.path.join(self.gt_dir, f"{base}_{band}.tif")) as src:
                temp = src.read(1).astype(np.float32)
                gt.append((temp - temp.mean())/(temp.std()+1e-6))
        gt = np.stack(gt, axis=0)

        # Random crop
        H, W = lr.shape[1:]
        ps = self.patch_size
        if H > ps and W > ps:
            top = random.randint(0, H-ps)
            left = random.randint(0, W-ps)
            rgb = rgb[top:top+ps, left:left+ps, :]
            lr  = lr[:, top:top+ps, left:left+ps]
            gt  = gt[:, top:top+ps, left:left+ps]

        rgb = torch.from_numpy(rgb.transpose(2,0,1))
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
    """Input: RGB [3,H,W], LR thermal [2,H,W] -> Output: HR thermal [2,H,W]"""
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
            nn.Conv2d(128,64,3,padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(64,2,3,padding=1)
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

class PerceptualLoss(nn.Module):
    """VGG-based perceptual loss"""
    def __init__(self):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features[:36]
        for param in vgg.parameters():
            param.requires_grad = False
        self.vgg = vgg.to(DEVICE)
        self.mean = torch.tensor([0.485,0.456,0.406], device=DEVICE).view(1,3,1,1)
        self.std  = torch.tensor([0.229,0.224,0.225], device=DEVICE).view(1,3,1,1)

    def forward(self, x, y):
        # x,y: [B,2,H,W] -> convert to 3 channels
        x_rgb = x.repeat(1,3//x.shape[1]+1,1,1)[:,:3,:,:]
        y_rgb = y.repeat(1,3//y.shape[1]+1,1,1)[:,:3,:,:]
        # Normalize
        x_norm = (x_rgb - self.mean)/self.std
        y_norm = (y_rgb - self.mean)/self.std
        # VGG feature
        with torch.amp.autocast(enabled=False):  # force float32
            fx = self.vgg(x_norm)
            fy = self.vgg(y_norm)
            loss = F.mse_loss(fx, fy)
        return loss

# ---------------- Metrics ---------------- #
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
def train_and_evaluate(DATA_DIR, EPOCHS=15, batch_size=16):
    train_dataset = ThermalPatchDataset(DATA_DIR, split="train")
    val_dataset   = ThermalPatchDataset(DATA_DIR, split="val")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=2)

    model = FusionSRNet().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.MSELoss()
    perceptual = PerceptualLoss()
    scaler = torch.cuda.amp.GradScaler()  # AMP

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0
        loop = tqdm(train_loader, desc=f"Train E{epoch+1}")
        for rgb, lr, gt in loop:
            rgb, lr, gt = rgb.to(DEVICE), lr.to(DEVICE), gt.to(DEVICE)
            optimizer.zero_grad()
            with torch.amp.autocast():  # main model AMP
                pred = model(rgb, lr)
                loss = criterion(pred, gt) + 0.1*edge_loss(pred, gt) + 0.01*perceptual(pred, gt)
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
    torch.save(model.state_dict(), "fusion_srnet_B10B11_best.pth")
    print("✅ Model training completed and saved!")

if __name__ == "__main__":
    DATA_DIR = r"D:\SIH\final model\split_dataset"
    train_and_evaluate(DATA_DIR, EPOCHS=15, batch_size=16)
