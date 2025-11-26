import os
import glob
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from skimage.metrics import structural_similarity as ssim

# ---------- Metrics ----------
def psnr(pred, target):
    mse = F.mse_loss(pred, target)
    if mse == 0: return 100
    return 20 * torch.log10(1.0 / torch.sqrt(mse))

def compute_ssim(pred, target):
    pred = pred.squeeze().cpu().numpy().transpose(1,2,0)
    target = target.squeeze().cpu().numpy().transpose(1,2,0)
    return ssim(pred, target, channel_axis=2, data_range=target.max()-target.min())

def rmse(pred, target):
    return torch.sqrt(F.mse_loss(pred, target)).item()

# ---------- Dataset ----------
class ThermalFusionDataset(Dataset):
    def __init__(self, root_dir, split="train", target_size=(64,64)):
        self.rgb_dir = os.path.join(root_dir, split, "Optical_RGB")
        self.gt_dir = os.path.join(root_dir, split, "GT_thermal")
        self.lr_dir = os.path.join(root_dir, split, "LR_thermal")
        self.target_size = target_size

        self.samples = []
        rgb_files = sorted(glob.glob(os.path.join(self.rgb_dir, "*.png")))
        print(f"🔍 Scanning {len(rgb_files)} RGB files for matching thermal bands...")
        for idx, rgb_path in enumerate(tqdm(rgb_files, desc=f"Scanning {split} dataset")):
            gt_files = sorted([f for f in glob.glob(os.path.join(self.gt_dir, f"{idx}_B*.tif"))])
            lr_files = sorted([f for f in glob.glob(os.path.join(self.lr_dir, f"{idx}_B*.tif"))])
            if len(gt_files) == 2 and len(lr_files) == 2:
                self.samples.append((rgb_path, gt_files, lr_files))
        print(f"✅ Found {len(self.samples)} valid samples in {split} split.")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        rgb_path, gt_paths, lr_paths = self.samples[idx]
        rgb = Image.open(rgb_path).convert("RGB").resize(self.target_size)
        rgb = torch.from_numpy(np.array(rgb).astype(np.float32).transpose(2,0,1) / 255.0)

        gt_list, lr_list = [], []
        for g, l in zip(gt_paths, lr_paths):
            gt_img = torch.from_numpy(np.array(Image.open(g).resize(self.target_size)).astype(np.float32) / 255.0).unsqueeze(0)
            lr_img = torch.from_numpy(np.array(Image.open(l).resize(self.target_size)).astype(np.float32) / 255.0).unsqueeze(0)
            gt_list.append(gt_img)
            lr_list.append(lr_img)
        return rgb, torch.cat(lr_list, dim=0), torch.cat(gt_list, dim=0)

# ---------- Model ----------
class ResidualBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x): return x + self.conv2(self.relu(self.conv1(x)))

class FusionAttention(nn.Module):
    def __init__(self, ch=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch*2, ch, 1),
            nn.ReLU(),
            nn.Conv2d(ch, 1, 1),
            nn.Sigmoid()
        )
    def forward(self, rgb_feat, th_feat):
        mask = self.net(torch.cat([rgb_feat, th_feat], dim=1))
        return mask * rgb_feat + (1 - mask) * th_feat

class FusionEDSR(nn.Module):
    def __init__(self, scale=2, num_res=4, nf=64):
        super().__init__()
        self.rgb_head = nn.Conv2d(3, nf, 3, padding=1)
        self.th_head = nn.Conv2d(2, nf, 3, padding=1)
        self.attn = FusionAttention(nf)
        self.res = nn.Sequential(*[ResidualBlock(nf) for _ in range(num_res)])
        self.up = nn.Sequential(
            nn.Conv2d(nf, nf*scale*scale, 3, padding=1),
            nn.PixelShuffle(scale),
            nn.Conv2d(nf, 2, 3, padding=1)
        )
    def forward(self, rgb, th):
        rgb_feat, th_feat = self.rgb_head(rgb), self.th_head(th)
        out = self.attn(rgb_feat, th_feat)
        out = self.res(out)
        return self.up(out)

# ---------- Train ----------
def train_model(model, dataloader, epochs=2, lr=1e-4, device="cuda"):
    model.to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.L1Loss()
    for e in range(epochs):
        model.train()
        pbar = tqdm(dataloader, desc=f"Epoch [{e+1}/{epochs}]")
        for rgb, lr_th, gt_th in pbar:
            rgb, lr_th, gt_th = rgb.to(device), lr_th.to(device), gt_th.to(device)
            pred = model(rgb, lr_th)
            loss = loss_fn(pred, gt_th)
            opt.zero_grad(); loss.backward(); opt.step()
            pbar.set_postfix(loss=loss.item())

# ---------- Main ----------
if __name__ == "__main__":
    DATA = "D:/SIH/final model/split_dataset"
    dataset = ThermalFusionDataset(DATA, "train", (64,64))
    small_subset = Subset(dataset, range(0, 5000))
    loader = DataLoader(small_subset, batch_size=8, shuffle=True, num_workers=2)
    model = FusionEDSR(scale=2, num_res=4)
    train_model(model, loader, epochs=2)
