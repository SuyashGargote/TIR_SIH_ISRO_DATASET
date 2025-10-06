"""
Final physics-aware fusion SR pipeline (copy-paste ready).
Set DATA_ROOT to your processed_dataset_final folder.
TMIN and TMAX chosen from your data: 182.0, 255.0
"""

import os, glob, time, math, logging
from functools import partial

import cv2
import rasterio
import numpy as np
from skimage.metrics import structural_similarity as sk_ssim

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim

# -----------------------------
# Config (change DATA_ROOT if needed)
# -----------------------------
DATA_ROOT = r"D:/SIH/final model/split_dataset"
TRAIN_SPLIT = "train"
VAL_SPLIT = "eval"
TARGET_SIZE = (128, 128)     # final SR output size (H,W)
BATCH_SIZE = 4
EPOCHS = 5
LR = 1e-4
SR_SCALE = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Physical temperature normalization determined from your dataset
TMIN = 182.0
TMAX = 255.0

SIGMA = 5.670374419e-8

# Loss weights (tuned heuristically)
W_PIXEL = 0.45
W_SSIM = 0.10
W_GRAD = 0.05
W_RADIANCE = 0.25
W_PATCH = 0.15

# Output dirs
CHECKPOINT_DIR = "checkpoints"
SAMPLE_DIR = "val_samples"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(SAMPLE_DIR, exist_ok=True)

# -----------------------------
# Logging
# -----------------------------
logging.basicConfig(format="%(asctime)s | %(levelname)s | %(message)s",
                    level=logging.INFO)
log = logging.getLogger()

# -----------------------------
# Utilities: metrics & IO
# -----------------------------
def psnr_tensor(pred, target, eps=1e-8):
    mse = torch.mean((pred - target) ** 2)
    if mse < eps:
        return 100.0
    return 20.0 * torch.log10(1.0 / torch.sqrt(mse))

def ssim_channels(pred, target):
    # pred,target: [B,C,H,W], return average SSIM across channels & batch
    B, C, H, W = pred.shape
    s = 0.0
    count = 0
    for b in range(B):
        for c in range(C):
            p = pred[b,c].detach().cpu().numpy()
            g = target[b,c].detach().cpu().numpy()
            if g.max() - g.min() < 1e-6:
                s += 1.0
            else:
                s += sk_ssim(p, g, data_range=g.max()-g.min())
            count += 1
    return s / max(count, 1)

def rmse_kelvin(pred, target, Tmin=TMIN, Tmax=TMAX):
    pred_k = pred * (Tmax - Tmin) + Tmin
    target_k = target * (Tmax - Tmin) + Tmin
    return torch.sqrt(torch.mean((pred_k - target_k) ** 2)).item()

def save_sample(pred, gt, out_dir, prefix, Tmin=TMIN, Tmax=TMAX):
    # pred,gt: Tensor [C,H,W] (normalized 0-1)
    os.makedirs(out_dir, exist_ok=True)
    pred_np = pred.detach().cpu().numpy().transpose(1,2,0)  # HWC
    gt_np = gt.detach().cpu().numpy().transpose(1,2,0)
    pred_k = np.clip(pred_np * (Tmax - Tmin) + Tmin, Tmin, Tmax)
    gt_k = np.clip(gt_np * (Tmax - Tmin) + Tmin, Tmin, Tmax)
    for i in range(pred_k.shape[2]):
        p = pred_k[:,:,i].astype(np.float32)
        g = gt_k[:,:,i].astype(np.float32)
        ppath = os.path.join(out_dir, f"{prefix}_pred_B{10+i}.tif")
        gpath = os.path.join(out_dir, f"{prefix}_gt_B{10+i}.tif")
        with rasterio.open(ppath, 'w', driver='GTiff', height=p.shape[0], width=p.shape[1],
                           count=1, dtype='float32') as dst:
            dst.write(p, 1)
        with rasterio.open(gpath, 'w', driver='GTiff', height=g.shape[0], width=g.shape[1],
                           count=1, dtype='float32') as dst:
            dst.write(g, 1)

# -----------------------------
# Dataset: robust for B10 & B11 per RGB
# -----------------------------
class ThermalFusionDataset(Dataset):
    def __init__(self, root_dir, split="train", target_size=(128,128), verbose=True):
        self.rgb_dir = os.path.join(root_dir, split, "Optical_RGB")
        self.lr_dir = os.path.join(root_dir, split, "LR_thermal")
        self.gt_dir = os.path.join(root_dir, split, "GT_thermal")
        self.target_size = target_size

        rgbs = sorted(glob.glob(os.path.join(self.rgb_dir, "*.png")))
        if verbose:
            log.info(f"[Dataset] {split}: found {len(rgbs)} RGB files in {self.rgb_dir}")

        lr_all = sorted(glob.glob(os.path.join(self.lr_dir, "*.tif")))
        gt_all = sorted(glob.glob(os.path.join(self.gt_dir, "*.tif")))

        self.samples = []
        for rgb_path in rgbs:
            base = os.path.splitext(os.path.basename(rgb_path))[0]
            prefix = base
            for suf in ["_RGB","-RGB","_rgb","-rgb"]:
                if base.endswith(suf):
                    prefix = base[:-len(suf)]
                    break
            def find_band(files, pref, band):
                for f in files:
                    nm = os.path.basename(f)
                    if pref in nm and f"B{band}" in nm:
                        return f
                return None
            lr10 = find_band(lr_all, prefix, 10)
            lr11 = find_band(lr_all, prefix, 11)
            gt10 = find_band(gt_all, prefix, 10)
            gt11 = find_band(gt_all, prefix, 11)
            if lr10 and lr11 and gt10 and gt11:
                self.samples.append({"rgb": rgb_path, "lr":[lr10,lr11], "gt":[gt10,gt11]})
            else:
                if verbose:
                    log.warning(f"[Dataset] skip {prefix} (missing thermal pair)")

        log.info(f"[Dataset] {split}: final samples = {len(self.samples)}")
        if len(self.samples) == 0:
            raise RuntimeError(f"No samples found in split {split}.")

    def __len__(self):
        return len(self.samples)

    def _read_rgb(self, p):
        im = cv2.imread(p, cv2.IMREAD_COLOR)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, self.target_size, interpolation=cv2.INTER_LINEAR).astype(np.float32)/255.0
        return im

    def _read_band(self, p):
        with rasterio.open(p) as ds:
            band = ds.read(1).astype(np.float32)
        band = cv2.resize(band, self.target_size, interpolation=cv2.INTER_CUBIC)
        return band

    def __getitem__(self, idx):
        s = self.samples[idx]
        rgb = self._read_rgb(s["rgb"])                # HWC [0,1]
        lr_b = [self._read_band(p) for p in s["lr"]]
        gt_b = [self._read_band(p) for p in s["gt"]]

        lr = np.stack(lr_b, axis=0).astype(np.float32)  # [2,H,W]
        gt = np.stack(gt_b, axis=0).astype(np.float32)

        # Clip to TMIN/TMAX (your dataset scale) and normalize
        lr = np.clip(lr, TMIN, TMAX)
        gt = np.clip(gt, TMIN, TMAX)
        lr_norm = (lr - TMIN) / (TMAX - TMIN + 1e-9)
        gt_norm = (gt - TMIN) / (TMAX - TMIN + 1e-9)

        rgb_t = torch.from_numpy(rgb.transpose(2,0,1)).float()
        lr_t = torch.from_numpy(lr_norm).float()
        gt_t = torch.from_numpy(gt_norm).float()
        return rgb_t, lr_t, gt_t

# -----------------------------
# Model: STN + Encoder-Fusion + SR + Emissivity
# -----------------------------
class LocalizationNet(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch,32,3,padding=1), nn.ReLU(),
            nn.Conv2d(32,32,3,padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(32,32), nn.ReLU(),
            nn.Linear(32,6)
        )
        nn.init.zeros_(self.net[-1].weight)
        self.net[-1].bias.data.copy_(torch.tensor([1,0,0,0,1,0],dtype=torch.float))

    def forward(self,x):
        return self.net(x).view(-1,2,3)

class EmissivityNet(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch,32,3,padding=1), nn.ReLU(),
            nn.Conv2d(32,32,3,padding=1), nn.ReLU(),
            nn.Conv2d(32,1,1)
        )
    def forward(self,x):
        out = torch.sigmoid(self.net(x))
        return 0.8 + 0.19*out  # [0.8,0.99]

class ResBlock(nn.Module):
    def __init__(self,ch):
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(ch,ch,3,padding=1), nn.ReLU(),
                                   nn.Conv2d(ch,ch,3,padding=1))
    def forward(self,x): return x + self.block(x)

class FusionEDSRRefine(nn.Module):
    def __init__(self, in_rgb=3, in_th=2, feats=64, n_res=8, scale=SR_SCALE):
        super().__init__()
        self.loc = LocalizationNet(in_rgb+in_th)
        self.rgb_enc = nn.Sequential(nn.Conv2d(in_rgb,feats,3,padding=1), nn.ReLU(),
                                     nn.Conv2d(feats,feats,3,padding=1), nn.ReLU())
        self.th_enc = nn.Sequential(nn.Conv2d(in_th,feats,3,padding=1), nn.ReLU(),
                                    nn.Conv2d(feats,feats,3,padding=1), nn.ReLU())
        self.fuse = nn.Conv2d(feats*2,feats,1)
        self.res = nn.Sequential(*[ResBlock(feats) for _ in range(n_res)])

        up_layers = []
        n_up = int(math.log2(scale))
        for _ in range(n_up):
            up_layers += [nn.Conv2d(feats, feats*4, 3, padding=1), nn.PixelShuffle(2), nn.ReLU()]
        self.up = nn.Sequential(*up_layers)
        self.final = nn.Conv2d(feats, in_th, 3, padding=1)

        self.emiss = EmissivityNet(in_rgb+in_th)

    def forward(self, rgb, lr_th):
        x = torch.cat([rgb, lr_th], dim=1)
        theta = self.loc(x)
        grid = F.affine_grid(theta, rgb.size(), align_corners=False)
        rgb_w = F.grid_sample(rgb, grid, align_corners=False, padding_mode='border')

        r = self.rgb_enc(rgb_w)
        t = self.th_enc(lr_th)
        f = torch.cat([r,t], dim=1)
        f = self.fuse(f)
        f = self.res(f)
        up = self.up(f)
        sr = self.final(up)  # [B,2,H,W] normalized 0-1
        emiss_map = self.emiss(x)  # [B,1,H,W]
        return sr, emiss_map, theta

# -----------------------------
# Losses
# -----------------------------
def gradient_loss(pred, target):
    kx = torch.tensor([[[[-1,0,1],[-2,0,2],[-1,0,1]]]], device=pred.device, dtype=pred.dtype)
    ky = torch.tensor([[[[-1,-2,-1],[0,0,0],[1,2,1]]]], device=pred.device, dtype=pred.dtype)
    gx_p = F.conv2d(pred, kx, padding=1)
    gy_p = F.conv2d(pred, ky, padding=1)
    gx_t = F.conv2d(target, kx, padding=1)
    gy_t = F.conv2d(target, ky, padding=1)
    gp = torch.sqrt(gx_p**2 + gy_p**2 + 1e-6)
    gt = torch.sqrt(gx_t**2 + gy_t**2 + 1e-6)
    return F.l1_loss(gp, gt)

def patch_energy_loss(pred, lr_up, patch_size=16):
    B,C,H,W = pred.shape
    loss = 0.0
    count = 0
    for i in range(0,H,patch_size):
        for j in range(0,W,patch_size):
            p = pred[:,:,i:i+patch_size,j:j+patch_size]
            l = lr_up[:,:,i:i+patch_size,j:j+patch_size]
            loss += torch.mean(torch.abs(p.mean(dim=(2,3)) - l.mean(dim=(2,3))))
            count += 1
    return loss / max(count,1)

def radiance_consistency_loss(pred, emiss, lr_up, Tmin=TMIN, Tmax=TMAX):
    pred_k = pred * (Tmax - Tmin) + Tmin
    lr_k = lr_up * (Tmax - Tmin) + Tmin
    Lpred = emiss.unsqueeze(1) * SIGMA * (pred_k ** 4)
    Llr = emiss.unsqueeze(1) * SIGMA * (lr_k ** 4)
    return F.l1_loss(Lpred, Llr)

# -----------------------------
# Train & Validate
# -----------------------------
def train_epoch(model, loader, optimizer, scaler):
    model.train()
    running = 0.0
    for rgb, lr_th, gt_th in loader:
        rgb = rgb.to(DEVICE); lr_th = lr_th.to(DEVICE); gt_th = gt_th.to(DEVICE)
        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=(DEVICE=="cuda")):
            sr, emiss, _ = model(rgb, lr_th)
            mse_l = F.mse_loss(sr, gt_th)
            ssim_l = 1.0 - ssim_channels(sr, gt_th)
            grad_l = gradient_loss(sr, gt_th)
            patch_l = patch_energy_loss(sr, lr_th)
            rad_l = radiance_consistency_loss(sr, emiss, lr_th)
            loss = W_PIXEL*mse_l + W_SSIM*ssim_l + W_GRAD*grad_l + W_RADIANCE*rad_l + W_PATCH*patch_l
        if DEVICE=="cuda":
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward(); optimizer.step()
        running += loss.item()
    return running / len(loader)

def validate(model, loader, epoch, save_samples=False):
    model.eval()
    psnr_v = 0.0; ssim_v = 0.0; rmse_v = 0.0; n=0
    with torch.no_grad():
        for idx, (rgb, lr_th, gt_th) in enumerate(loader):
            rgb = rgb.to(DEVICE); lr_th = lr_th.to(DEVICE); gt_th = gt_th.to(DEVICE)
            sr, emiss, theta = model(rgb, lr_th)
            psnr_v += psnr_tensor(sr, gt_th)
            ssim_v += ssim_channels(sr, gt_th)
            rmse_v += rmse_kelvin(sr, gt_th)
            n += 1
            if save_samples and idx < 4:
                for b in range(min(2, sr.shape[0])):
                    save_sample(sr[b].cpu(), gt_th[b].cpu(), SAMPLE_DIR, f"ep{epoch}_idx{idx}_b{b}")
    if n==0: return 0,0,0
    return psnr_v/n, ssim_v/n, rmse_v/n

# -----------------------------
# Main
# -----------------------------
def main():
    log.info("Starting training. Device: %s", DEVICE)
    train_ds = ThermalFusionDataset(DATA_ROOT, TRAIN_SPLIT, TARGET_SIZE)
    val_ds = ThermalFusionDataset(DATA_ROOT, VAL_SPLIT, TARGET_SIZE)
    if len(train_ds)==0:
        raise RuntimeError("No training samples found; check dataset.")
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    model = FusionEDSRRefine().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE=="cuda"))
    best_rmse = 1e9

    for epoch in range(1, EPOCHS+1):
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, scaler)
        psnr_v, ssim_v, rmse_v = validate(model, val_loader, epoch, save_samples=(epoch%5==0))
        t1 = time.time()
        log.info(f"Epoch {epoch}/{EPOCHS} TrainLoss: {train_loss:.6f} ValPSNR: {psnr_v:.3f} ValSSIM: {ssim_v:.4f} ValRMSE(K): {rmse_v:.3f} Time: {t1-t0:.1f}s")
        # checkpoint
        if rmse_v < best_rmse:
            best_rmse = rmse_v
            ckpt = {"epoch":epoch, "model_state":model.state_dict(), "optim_state":optimizer.state_dict(), "rmse":best_rmse}
            torch.save(ckpt, os.path.join(CHECKPOINT_DIR, f"best_epoch{epoch}_rmse{best_rmse:.3f}.pth"))
            log.info("Saved best checkpoint.")
    log.info("Training finished.")

if __name__ == "__main__":
    main()
