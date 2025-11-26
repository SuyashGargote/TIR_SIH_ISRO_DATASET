# model_final_fixed.py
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

# -----------------------------
# Config — adjust these if needed
# -----------------------------
DATA_DIR = r"D:/SIH/final model/split_dataset"   # your dataset root
LR_SIZE = (128, 128)      # Low-res thermal patch size (width,height)
SCALE = 4                 # Super-resolution factor
SR_SIZE = (LR_SIZE[0]*SCALE, LR_SIZE[1]*SCALE)  # High-res (GT & RGB) size
BATCH_SIZE = 8           # lower if GPU OOM
EPOCHS = 1
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# Utilities: PSNR, SSIM, RMSE
# -----------------------------
def psnr_tensor(pred, target, eps=1e-8):
    mse = torch.mean((pred - target) ** 2)
    if mse < eps:
        return 100.0
    return 20.0 * torch.log10(1.0 / torch.sqrt(mse))

def compute_ssim_batch(pred, target):
    # pred,target: [B,C,H,W], returns average SSIM across batch & channels
    B, C, H, W = pred.shape
    total = 0.0
    count = 0
    for b in range(B):
        for c in range(C):
            p = pred[b, c].detach().cpu().numpy()
            t = target[b, c].detach().cpu().numpy()
            if t.max() - t.min() < 1e-6:
                s = 1.0
            else:
                s = ssim(p, t, data_range=t.max() - t.min())
            total += s
            count += 1
    return total / max(count, 1)

def rmse_tensor(pred, target):
    return torch.sqrt(torch.mean((pred - target) ** 2)).item()

# -----------------------------
# Dataset: LR and SR sizes, robust scanning
# -----------------------------
class ThermalFusionDataset(Dataset):
    """
    Expects directory structure:
    {root}/{split}/Optical_RGB/*.png   (RGB at original HR)
    {root}/{split}/LR_thermal/*_B10.tif, *_B11.tif   (low-res thermal)
    {root}/{split}/GT_thermal/*_B10.tif, *_B11.tif   (high-res thermal)
    We match samples by index prefixes like "0_B10.tif" if that pattern exists.
    """
    def __init__(self, root_dir, split="train", lr_size=(128,128), sr_size=(512,512), verbose=True):
        self.rgb_dir = os.path.join(root_dir, split, "Optical_RGB")
        self.lr_dir = os.path.join(root_dir, split, "LR_thermal")
        self.gt_dir = os.path.join(root_dir, split, "GT_thermal")
        self.lr_size = lr_size
        self.sr_size = sr_size
        self.samples = []

        rgb_list = sorted(glob.glob(os.path.join(self.rgb_dir, "*.png")))
        if verbose:
            print(f"\n🔍 Scanning {len(rgb_list)} RGB files for samples in split='{split}'...")

        # Detect mapping robustly: attempt to extract base index from RGB filename
        for rgb_path in tqdm(rgb_list, desc=f"Scanning {split}"):
            base = os.path.splitext(os.path.basename(rgb_path))[0]
            # possible base variants: "0_RGB", "0", "LC08_..._RGB"
            # try several candidate prefixes
            candidates = [base, base.replace("_RGB",""), base.replace("-RGB",""), base.split("_RGB")[0]]
            found = False
            for cand in candidates:
                lr_b10 = os.path.join(self.lr_dir, f"{cand}_B10.tif")
                lr_b11 = os.path.join(self.lr_dir, f"{cand}_B11.tif")
                gt_b10 = os.path.join(self.gt_dir, f"{cand}_B10.tif")
                gt_b11 = os.path.join(self.gt_dir, f"{cand}_B11.tif")
                if os.path.exists(lr_b10) and os.path.exists(lr_b11) and os.path.exists(gt_b10) and os.path.exists(gt_b11):
                    self.samples.append({
                        "rgb": rgb_path,
                        "lr": [lr_b10, lr_b11],
                        "gt": [gt_b10, gt_b11]
                    })
                    found = True
                    break
            # if not found, skip sample silently (to avoid huge interruptions)
        if verbose:
            print(f"✅ Found {len(self.samples)} valid samples in '{split}'\n")

    def __len__(self):
        return len(self.samples)

    def _read_rgb(self, path):
        img = Image.open(path).convert("RGB")
        img = img.resize(self.sr_size, Image.BICUBIC)
        arr = np.array(img).astype(np.float32) / 255.0
        return torch.from_numpy(arr.transpose(2,0,1)).float()  # [3,H,W]

    def _read_band(self, path, out_size):
        img = Image.open(path)
        img = img.resize(out_size, Image.BICUBIC)
        arr = np.array(img).astype(np.float32)
        # If values appear in 0-255, scale to 0-1 for network numeric stability
        if arr.max() > 1.0:
            arr = arr / 255.0
        return torch.from_numpy(arr).unsqueeze(0).float()  # [1,H,W]

    def __getitem__(self, idx):
        s = self.samples[idx]
        rgb = self._read_rgb(s["rgb"])                    # SR-sized RGB [3,HS,WS]
        # LR thermal read at lr_size
        lr_bands = [self._read_band(p, self.lr_size) for p in s["lr"]]   # [1,HL,WL] each
        lr = torch.cat(lr_bands, dim=0)                    # [2,HL,WL]
        # GT thermal read at sr_size
        gt_bands = [self._read_band(p, self.sr_size) for p in s["gt"]]
        gt = torch.cat(gt_bands, dim=0)                    # [2,HS,WS]
        return rgb, lr, gt

# -----------------------------
# Model: fuse RGB(SR) + LR(upsampled) -> SR output
# -----------------------------
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
    def forward(self,x):
        return x + self.conv2(self.relu(self.conv1(x)))

class FusionAttention(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.att = nn.Sequential(
            nn.Conv2d(ch*2, ch, 1),
            nn.ReLU(),
            nn.Conv2d(ch, 1, 1),
            nn.Sigmoid()
        )
    def forward(self, r, t):
        f = torch.cat([r,t], dim=1)
        mask = self.att(f)
        return mask * r + (1-mask) * t

class FusionNet(nn.Module):
    def __init__(self, in_rgb=3, in_th=2, feats=64, n_res=8):
        super().__init__()
        self.rgb_head = nn.Conv2d(in_rgb, feats, 3, padding=1)
        self.th_head = nn.Conv2d(in_th, feats, 3, padding=1)
        self.attn = FusionAttention(feats)
        self.res = nn.Sequential(*[ResidualBlock(feats) for _ in range(n_res)])
        self.out_conv = nn.Conv2d(feats, in_th, 3, padding=1)  # output 2 channels SR
    def forward(self, rgb_sr, lr_th):
        # rgb_sr: [B,3,HS,WS], lr_th: [B,2,HL,WL]
        # Upsample lr_th to SR size first
        lr_up = F.interpolate(lr_th, size=rgb_sr.shape[2:], mode="bicubic", align_corners=False)
        r_feat = self.rgb_head(rgb_sr)
        t_feat = self.th_head(lr_up)
        fused = self.attn(r_feat, t_feat)
        out = self.res(fused)
        sr_pred = self.out_conv(out)  # [B,2,HS,WS]
        return sr_pred, lr_up

# -----------------------------
# Physics-aware loss
# -----------------------------
def patch_energy_loss(pred, lr_up, patch=32):
    B, C, H, W = pred.shape
    loss = 0.0
    cnt = 0
    for i in range(0, H, patch):
        for j in range(0, W, patch):
            p = pred[:, :, i:i+patch, j:j+patch]
            l = lr_up[:, :, i:i+patch, j:j+patch]
            loss += torch.mean(torch.abs(p.mean(dim=(2,3)) - l.mean(dim=(2,3))))
            cnt += 1
    return loss / max(cnt, 1)

# -----------------------------
# Training & validation
# -----------------------------
def train_epoch(model, loader, opt, device, loss_weights):
    model.train()
    total_loss = 0.0
    pbar = tqdm(loader, desc="Train", ncols=120)
    for rgb_sr, lr_th, gt_th in pbar:
        rgb_sr = rgb_sr.to(device)          # [B,3,HS,WS]
        lr_th = lr_th.to(device)            # [B,2,HL,WL]
        gt_th = gt_th.to(device)            # [B,2,HS,WS]

        pred_sr, lr_up = model(rgb_sr, lr_th)   # lr_up is LR->SR interpolated
        # pixel losses
        mse = F.mse_loss(pred_sr, gt_th)
        l1 = F.l1_loss(pred_sr, gt_th)
        # physics losses
        patch = patch_energy_loss(pred_sr, lr_up)
        # radiance constraint could be added if emissivity known; we keep energy/pixel constraints
        loss = loss_weights["mse"]*mse + loss_weights["l1"]*l1 + loss_weights["patch"]*patch

        opt.zero_grad()
        loss.backward()
        opt.step()

        total_loss += loss.item()
        pbar.set_postfix(loss=total_loss/ (pbar.n if pbar.n>0 else 1))
    return total_loss / len(loader)

def validate(model, loader, device):
    model.eval()
    psnr_acc = 0.0
    ssim_acc = 0.0
    rmse_acc = 0.0
    n = 0
    if len(loader) == 0:
        print("No validation samples; skipping validation.")
        return None
    with torch.no_grad():
        pbar = tqdm(loader, desc="Val", ncols=120)
        for rgb_sr, lr_th, gt_th in pbar:
            rgb_sr = rgb_sr.to(device)
            lr_th = lr_th.to(device)
            gt_th = gt_th.to(device)
            pred_sr, lr_up = model(rgb_sr, lr_th)
            psnr_acc += psnr_tensor(pred_sr, gt_th)
            ssim_acc += compute_ssim_batch(pred_sr, gt_th)
            rmse_acc += rmse_tensor(pred_sr, gt_th)
            n += 1
    return {"psnr": psnr_acc / n, "ssim": ssim_acc / n, "rmse": rmse_acc / n}

# -----------------------------
# Main
# -----------------------------
def main():
    print("Device:", DEVICE)
    # Build datasets (SR size for RGB & GT, LR size for LR thermal)
    train_ds = ThermalFusionDataset(DATA_DIR, split="train", lr_size=LR_SIZE, sr_size=SR_SIZE, verbose=True)
    val_ds = ThermalFusionDataset(DATA_DIR, split="eval", lr_size=LR_SIZE, sr_size=SR_SIZE, verbose=True)

    if len(train_ds) == 0:
        raise RuntimeError("No training samples found. Check dataset paths and naming.")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True) if len(val_ds)>0 else []

    model = FusionNet(in_rgb=3, in_th=2, feats=64, n_res=8).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    loss_weights = {"mse": 0.5, "l1": 0.3, "patch": 0.2}

    best_rmse = 1e9
    for epoch in range(1, EPOCHS+1):
        print(f"\n=== Epoch {epoch}/{EPOCHS} ===")
        train_loss = train_epoch(model, train_loader, optimizer, DEVICE, loss_weights)
        print(f"Train loss: {train_loss:.6f}")
        val_res = validate(model, val_loader, DEVICE)
        if val_res is not None:
            print(f"Val PSNR: {val_res['psnr']:.3f}, SSIM: {val_res['ssim']:.4f}, RMSE: {val_res['rmse']:.3f}")
            # checkpoint best
            if val_res['rmse'] < best_rmse:
                best_rmse = val_res['rmse']
                torch.save(model.state_dict(), "best_model.pth")
                print("Saved best_model.pth")

    print("Training complete.")

if __name__ == "__main__":
    main()
