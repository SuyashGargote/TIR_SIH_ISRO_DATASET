"""
fusion_edsr_band10_11.py

- Handles LR & GT thermal bands (B10, B11).
- Matches RGB -> thermal by base filename.
- Upsamples LR to HR via bicubic before model.
- Fusion-EDSR style model (residual blocks) to refine thermal.
- Combined loss (MSE + L1 + SSIM-term), mixed precision, best-model saving.
"""

import os
import re
import csv
import time
import math
from glob import glob
from PIL import Image
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as sk_psnr
from skimage.metrics import structural_similarity as sk_ssim

# -----------------------------
# USER CONFIG (change if needed)
# -----------------------------
DATASET_ROOT = r"D:\SIH\final model\split_dataset"  # update if different
TRAIN_DIR = os.path.join(DATASET_ROOT, "train")
VAL_DIR   = os.path.join(DATASET_ROOT, "val")
TEST_DIR  = os.path.join(DATASET_ROOT, "test")

OUTPUT_DIR = "outputs_band10_11"
os.makedirs(OUTPUT_DIR, exist_ok=True)
SAMPLES_DIR = os.path.join(OUTPUT_DIR, "samples"); os.makedirs(SAMPLES_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 4
BATCH_SIZE = 16              # set lower if OOM
IMAGE_SIZE = (256, 256)     # target HR (RGB & GT will be resized to this)
EPOCHS = 1
LR = 1e-4
UPSCALE = 1                 # we upsample LR -> HR in dataset; model outputs HR same size
BEST_MODEL = os.path.join(OUTPUT_DIR, "best_model.pth")
LAST_MODEL = os.path.join(OUTPUT_DIR, "last_model.pth")
LOG_CSV = os.path.join(OUTPUT_DIR, "train_log.csv")

# Loss weights
MSE_W = 1.0
L1_W = 0.5
SSIM_W = 0.5

# -----------------------------
# Helpers: filename matching + image utilities
# -----------------------------
BAND_PATTERNS = [r"_B10", r"_B11", r"_b10", r"_b11", r"-B10", r"-B11", r"B10", r"B11", r"_10", r"_11"]

def strip_band_and_ext(filename: str):
    """Return base id (without extension and band tokens)."""
    name = os.path.splitext(filename)[0]
    # remove known band markers at end or anywhere
    for p in BAND_PATTERNS:
        name = re.sub(p + r'$','', name)   # if appears at end
        name = re.sub(p, '', name)         # anywhere
    # also remove common suffixes like '_RGB', '_ix4', '_v', etc.
    name = re.sub(r'(_RGB|_rgb|_v|_i|_ix4|_ix2|_x4|_HR|_LR)$', '', name)
    return name

def find_rgb_for_base(rgb_dir, base):
    """Find an RGB filename in rgb_dir that contains base as substring (best-effort)."""
    for ext in ('.png', '.jpg', '.jpeg', '.tif', '.tiff'):
        candidate = base + ext
        p = os.path.join(rgb_dir, candidate)
        if os.path.isfile(p):
            return candidate
    # fallback: search any file that startswith or contains base
    for fname in os.listdir(rgb_dir):
        if base in fname:
            return fname
    return None

def ensure_image_open(path):
    """Open image robustly with PIL, convert to appropriate mode."""
    im = Image.open(path)
    return im

# -----------------------------
# Dataset: handles B10/B11 files and finds matching RGB
# -----------------------------
class ThermalBandDataset(Dataset):
    def __init__(self, root_dir, image_size=IMAGE_SIZE):
        """
        root_dir contains Optical_RGB/, LR_thermal/, GT_thermal/
        LR_thermal and GT_thermal are expected to contain files with band markers (B10/B11).
        We create samples per thermal file: (RGB, LR_band, GT_band)
        """
        self.rgb_dir = os.path.join(root_dir, "Optical_RGB")
        self.lr_dir  = os.path.join(root_dir, "LR_thermal")
        self.gt_dir  = os.path.join(root_dir, "GT_thermal")

        if not (os.path.isdir(self.rgb_dir) and os.path.isdir(self.lr_dir) and os.path.isdir(self.gt_dir)):
            raise RuntimeError(f"Missing one of required dirs in {root_dir}")

        # list thermal files (GT) and use them as anchors (ensure LR has same band file)
        gt_list = sorted(os.listdir(self.gt_dir))
        lr_list = set(os.listdir(self.lr_dir))

        samples = []
        for gt_fname in gt_list:
            # Only consider gt files that indicate band 10 or 11
            if not re.search(r'B10|B11|b10|b11|_10|_11', gt_fname):
                # skip files that are not thermal band files
                continue
            gt_base = strip_band_and_ext(gt_fname)
            # expected corresponding LR file - match by base + band token presence
            # find matching LR file by exact name or similar
            # consider both with same name or just base with band marker
            possible_lr = None
            if gt_fname in lr_list:
                possible_lr = gt_fname
            else:
                # search LR folder for files that contain base and band number
                for candidate in os.listdir(self.lr_dir):
                    if strip_band_and_ext(candidate) == gt_base:
                        # also ensure both refer to same band (B10/B11)
                        # We'll accept candidate if it contains same band substring as gt_fname
                        if any(b in candidate for b in ['B10','b10','_10']) and any(b in gt_fname for b in ['B10','b10','_10']):
                            possible_lr = candidate
                            break
                        if any(b in candidate for b in ['B11','b11','_11']) and any(b in gt_fname for b in ['B11','b11','_11']):
                            possible_lr = candidate
                            break
                # fallback: look for any LR that contains base
                if possible_lr is None:
                    for candidate in os.listdir(self.lr_dir):
                        if gt_base in candidate:
                            possible_lr = candidate
                            break

            if possible_lr is None:
                # no lr counterpart — skip
                continue

            # find RGB file matching base
            rgb_fname = find_rgb_for_base(self.rgb_dir, gt_base)
            if rgb_fname is None:
                # skip if no RGB
                continue

            samples.append((rgb_fname, possible_lr, gt_fname))

        if len(samples) == 0:
            raise RuntimeError(f"No matching samples found in {root_dir} (RGB:{len(os.listdir(self.rgb_dir))}, LR:{len(os.listdir(self.lr_dir))}, GT:{len(os.listdir(self.gt_dir))})")

        self.samples = samples
        self.image_size = image_size

        # transforms
        self.rgb_transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),  # 0..1
        ])
        # For thermal we will load as L and convert to tensor; LR will be upsampled to HR via PIL bicubic
        self.th_transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),  # single-channel 0..1
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rgb_fname, lr_fname, gt_fname = self.samples[idx]
        rgb_path = os.path.join(self.rgb_dir, rgb_fname)
        lr_path  = os.path.join(self.lr_dir, lr_fname)
        gt_path  = os.path.join(self.gt_dir, gt_fname)

        # open images
        rgb_im = ensure_image_open(rgb_path).convert("RGB")
        lr_im_raw = ensure_image_open(lr_path).convert("L")
        gt_im = ensure_image_open(gt_path).convert("L")

        # Resize RGB and GT to HR target
        rgb_hr = self.rgb_transform(rgb_im)     # [3,H,W]
        gt_hr = self.th_transform(gt_im)        # [1,H,W]

        # Upsample LR to HR using bicubic (so model refines)
        lr_up = lr_im_raw.resize(self.image_size, resample=Image.BICUBIC)
        lr_hr = transforms.ToTensor()(lr_up)    # [1,H,W]

        # Normalize thermal images per-image to [0,1]
        # Note: If GT/LR are absolute (Kelvin) and you want RMSE in Kelvin, DON'T normalize here.
        lr_min, lr_max = float(lr_hr.min()), float(lr_hr.max())
        gt_min, gt_max = float(gt_hr.min()), float(gt_hr.max())
        if lr_max - lr_min > 1e-8:
            lr_hr = (lr_hr - lr_min) / (lr_max - lr_min)
        if gt_max - gt_min > 1e-8:
            gt_hr = (gt_hr - gt_min) / (gt_max - gt_min)

        return rgb_hr, lr_hr, gt_hr, (rgb_fname, lr_fname, gt_fname)

# -----------------------------
# Model: Fusion-EDSR without upsample stage (we upsample LR outside)
# -----------------------------
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
    def forward(self, x):
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        return x + 0.1 * out

class FusionEDSRRefine(nn.Module):
    def __init__(self, n_feats=64, n_blocks=16):
        super().__init__()
        self.rgb_head = nn.Conv2d(3, n_feats, 3, padding=1)
        self.th_head = nn.Conv2d(1, n_feats, 3, padding=1)
        self.fuse = nn.Conv2d(n_feats*2, n_feats, 1)
        blocks = [ResidualBlock(n_feats) for _ in range(n_blocks)]
        self.body = nn.Sequential(*blocks)
        self.recon = nn.Conv2d(n_feats, 1, 3, padding=1)
    def forward(self, rgb, lr_up):
        r = self.rgb_head(rgb)
        t = self.th_head(lr_up)
        x = torch.cat([r, t], dim=1)
        x = self.fuse(x)
        x = self.body(x)
        x = self.recon(x)
        return torch.sigmoid(x)   # output in [0,1]

# -----------------------------
# Metrics & SSIM helper
# -----------------------------
def compute_ssim(a_np, b_np):
    # a_np, b_np are 2D arrays in [0,1]
    # pick adaptive win_size
    min_side = min(a_np.shape)
    win_size = 7
    if min_side < 7:
        ws = min_side if min_side % 2 == 1 else (min_side - 1)
        if ws < 3: ws = 3
        win_size = ws
    try:
        return sk_ssim(a_np, b_np, data_range=1.0, win_size=win_size)
    except Exception:
        return sk_ssim(a_np, b_np, data_range=1.0, win_size=3)

def psnr_np(a_np, b_np):
    return sk_psnr(a_np, b_np, data_range=1.0)

def rmse_np(a_np, b_np):
    return math.sqrt(((a_np - b_np) ** 2).mean())

# -----------------------------
# Loss combining MSE + L1 + SSIM-term
# -----------------------------
def ssim_loss_torch(pred, gt):
    # pred, gt: torch tensors [B,1,H,W], CPU or CUDA
    pred_np = pred.detach().cpu().numpy()
    gt_np = gt.detach().cpu().numpy()
    b = pred_np.shape[0]
    ssum = 0.0
    for i in range(b):
        p = pred_np[i,0]; g = gt_np[i,0]
        s = compute_ssim(p, g)
        ssum += (1.0 - s)
    return ssum / max(1, b)

# -----------------------------
# Training / Validation loops
# -----------------------------
def train_one_epoch(model, loader, optimizer, scaler, device):
    model.train()
    running_loss = 0.0
    n = 0
    pbar = tqdm(loader, desc="Train", leave=False)
    for rgb, lr_up, gt, _ in pbar:
        rgb = rgb.to(device)
        lr_up = lr_up.to(device)
        gt = gt.to(device)

        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=(device.type=="cuda")):
            pred = model(rgb, lr_up)  # [B,1,H,W]
            # compute gt to same shape (already same)
            mse = F.mse_loss(pred, gt)
            l1 = F.l1_loss(pred, gt)
            ssim_l = ssim_loss_torch(pred, gt)
            loss = MSE_W * mse + L1_W * l1 + SSIM_W * ssim_l

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        n += 1
        pbar.set_postfix(loss=f"{running_loss / n:.5f}")
    return running_loss / max(1, n)

def validate(model, loader, device):
    model.eval()
    losses = []
    psnrs = []; ssims = []; rmses = []
    with torch.no_grad():
        for rgb, lr_up, gt, _ in tqdm(loader, desc="Val", leave=False):
            rgb = rgb.to(device); lr_up = lr_up.to(device); gt = gt.to(device)
            pred = model(rgb, lr_up)
            mse = F.mse_loss(pred, gt).item()
            l1 = F.l1_loss(pred, gt).item()
            ssim_l = ssim_loss_torch(pred, gt)
            losses.append(mse + l1 + float(ssim_l))

            pred_np = pred.squeeze(1).cpu().numpy()
            gt_np = gt.squeeze(1).cpu().numpy()
            for i in range(pred_np.shape[0]):
                p = np.clip(pred_np[i], 0.0, 1.0)
                g = np.clip(gt_np[i], 0.0, 1.0)
                psnrs.append(psnr_np(p, g))
                ssims.append(compute_ssim(p, g))
                rmses.append(rmse_np(p, g))
    avg_loss = float(np.mean(losses)) if len(losses) else 0.0
    return avg_loss, (np.mean(psnrs) if psnrs else 0.0), (np.mean(ssims) if ssims else 0.0), (np.mean(rmses) if rmses else 0.0)

# -----------------------------
# Save sample visuals
# -----------------------------
def save_samples(model, loader, device, out_dir=SAMPLES_DIR, n=6):
    model.eval(); os.makedirs(out_dir, exist_ok=True)
    saved = 0
    with torch.no_grad():
        for rgb, lr_up, gt, fnames in loader:
            rgb = rgb.to(device); lr_up = lr_up.to(device); gt = gt.to(device)
            pred = model(rgb, lr_up)
            B = pred.shape[0]
            for i in range(B):
                if saved >= n: return
                rgb_img = (rgb[i].cpu().numpy().transpose(1,2,0)*255).astype(np.uint8)
                lr_img = (np.clip(lr_up[i,0].cpu().numpy(),0,1)*255).astype(np.uint8)
                gt_img = (np.clip(gt[i,0].cpu().numpy(),0,1)*255).astype(np.uint8)
                pred_img = (np.clip(pred[i,0].cpu().numpy(),0,1)*255).astype(np.uint8)

                base = f"sample_{saved:03d}"
                Image.fromarray(rgb_img).save(os.path.join(out_dir, base + "_rgb.png"))
                Image.fromarray(lr_img).convert("L").save(os.path.join(out_dir, base + "_lr.png"))
                Image.fromarray(gt_img).convert("L").save(os.path.join(out_dir, base + "_gt.png"))
                Image.fromarray(pred_img).convert("L").save(os.path.join(out_dir, base + "_pred.png"))
                saved += 1

# -----------------------------
# Main training driver
# -----------------------------
def main():
    print("Device:", DEVICE)
    print("Train/Val/Test:", TRAIN_DIR, VAL_DIR, TEST_DIR)
    # create datasets
    train_ds = ThermalBandDataset(TRAIN_DIR, image_size=IMAGE_SIZE)
    val_ds = ThermalBandDataset(VAL_DIR, image_size=IMAGE_SIZE)
    test_ds = ThermalBandDataset(TEST_DIR, image_size=IMAGE_SIZE)
    print("Samples -> train:", len(train_ds), "val:", len(val_ds), "test:", len(test_ds))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=max(1, BATCH_SIZE//2), shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    model = FusionEDSRRefine(n_feats=64, n_blocks=12).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, betas=(0.9, 0.999))
    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.type=="cuda"))

    # CSV log
    with open(LOG_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch","train_loss","val_loss","val_psnr","val_ssim","val_rmse"])

    best_val = float("inf")
    history = {"train_loss": [], "val_loss": [], "val_psnr": [], "val_ssim": [], "val_rmse": []}

    for epoch in range(1, EPOCHS+1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, DEVICE)
        val_loss, val_psnr, val_ssim, val_rmse = validate(model, val_loader, DEVICE)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_psnr"].append(val_psnr)
        history["val_ssim"].append(val_ssim)
        history["val_rmse"].append(val_rmse)

        with open(LOG_CSV, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, train_loss, val_loss, val_psnr, val_ssim, val_rmse])

        # save best
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), BEST_MODEL)
            print(f"Epoch {epoch}: saved BEST model (val_loss={val_loss:.5f})")

        # save last always
        torch.save(model.state_dict(), LAST_MODEL)

        t1 = time.time()
        print(f"Epoch {epoch}/{EPOCHS} | train_loss={train_loss:.5f} | val_loss={val_loss:.5f} | val_psnr={val_psnr:.3f} | val_ssim={val_ssim:.4f} | val_rmse={val_rmse:.4f} | time={(t1-t0):.1f}s")

        if epoch % 5 == 0 or epoch == 1:
            save_samples(model, val_loader, DEVICE, out_dir=SAMPLES_DIR, n=8)

    # final evaluate on test
    print("Loading BEST model for final test:", BEST_MODEL)
    model.load_state_dict(torch.load(BEST_MODEL, map_location=DEVICE))
    test_val_loss, test_psnr, test_ssim, test_rmse = validate(model, test_loader, DEVICE)
    print(f"FINAL TEST -> PSNR: {test_psnr:.4f} | SSIM: {test_ssim:.4f} | RMSE: {test_rmse:.4f}")
    save_samples(model, test_loader, DEVICE, out_dir=SAMPLES_DIR, n=20)

    # plot training curves
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(history["train_loss"], label="train_loss")
    plt.plot(history["val_loss"], label="val_loss")
    plt.legend(); plt.title("Loss Curve")
    plt.subplot(1,2,2)
    plt.plot(history["val_psnr"], label="val_psnr")
    plt.plot(history["val_ssim"], label="val_ssim")
    plt.legend(); plt.title("Val metrics")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "training_plots.png"))
    print("Done. Outputs in:", OUTPUT_DIR)

if __name__ == "__main__":
    main()
