"""
model_with_plots.py

Dual-branch physics-aware thermal super-resolution with full plotting & visualizations.

Requirements:
- Python 3.8+
- PyTorch
- torchvision (optional, used only if saving tensors)
- numpy, pillow, tqdm, matplotlib, scikit-image
Install with:
pip install torch torchvision numpy pillow tqdm matplotlib scikit-image
"""

import os
import glob
import math
import random
import time
from typing import Tuple, List

import numpy as np
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from skimage.metrics import structural_similarity as ssim

# -----------------------------
# CONFIG
# -----------------------------
DATA_DIR = r"D:/SIH/final model/split_dataset"   # <-- update this
TRAIN_SPLIT = "train"
VAL_SPLIT = "eval"
LR_SIZE = (128, 128)           # (W,H) for LR thermal
SCALE = 4
SR_SIZE = (LR_SIZE[0]*SCALE, LR_SIZE[1]*SCALE)
BATCH_SIZE = 4
EPOCHS = 10
LEARNING_RATE = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_WORKERS = 4
PIN_MEMORY = True
SAVE_DIR = "./training_outputs"
os.makedirs(SAVE_DIR, exist_ok=True)
SAMPLE_SAVE_DIR = os.path.join(SAVE_DIR, "samples")
os.makedirs(SAMPLE_SAVE_DIR, exist_ok=True)
CKPT_DIR = os.path.join(SAVE_DIR, "checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# -----------------------------
# UTILITIES & METRICS
# -----------------------------
def psnr_tensor(pred: torch.Tensor, target: torch.Tensor, eps=1e-8) -> float:
    """Compute PSNR for a batch, returns scalar average over batch"""
    mse = F.mse_loss(pred, target)
    if mse.item() <= eps:
        return 100.0
    return 20.0 * math.log10(1.0 / math.sqrt(mse.item()))

def compute_ssim_batch(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute average SSIM over batch and channels. Inputs in [0,1]."""
    B, C, H, W = pred.shape
    total = 0.0
    count = 0
    pred_np = pred.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()
    for b in range(B):
        for c in range(C):
            p = pred_np[b, c]
            t = target_np[b, c]
            if t.max() - t.min() < 1e-6:
                s = 1.0
            else:
                try:
                    s = ssim(p, t, data_range=t.max() - t.min())
                except Exception:
                    s = 0.0
            total += s
            count += 1
    return total / max(count, 1)

def rmse_tensor(pred: torch.Tensor, target: torch.Tensor) -> float:
    return float(torch.sqrt(F.mse_loss(pred, target)).item())

def clamp01(t: torch.Tensor) -> torch.Tensor:
    return torch.clamp(t, 0.0, 1.0)

# -----------------------------
# DATASET (robust)
# -----------------------------
class ThermalOpticalDataset(Dataset):
    """
    Expects:
    {root}/{split}/Optical_RGB/*.png
    {root}/{split}/LR_thermal/*_B10.tif/_B11.tif
    {root}/{split}/GT_thermal/*_B10.tif/_B11.tif

    Matches by basename variants (robust).
    """
    def __init__(self, root_dir: str, split: str="train", lr_size: Tuple[int,int]=LR_SIZE, sr_size: Tuple[int,int]=SR_SIZE, verbose: bool=True):
        self.rgb_dir = os.path.join(root_dir, split, "Optical_RGB")
        self.lr_dir = os.path.join(root_dir, split, "LR_thermal")
        self.gt_dir = os.path.join(root_dir, split, "GT_thermal")
        self.lr_size = lr_size
        self.sr_size = sr_size

        rgb_files = sorted(glob.glob(os.path.join(self.rgb_dir, "*.png")))
        if verbose:
            print(f"\nScanning split='{split}' RGB files: {len(rgb_files)}")
        self.samples = []
        for rgb_path in tqdm(rgb_files, desc=f"Scan {split}", disable=not verbose):
            base = os.path.splitext(os.path.basename(rgb_path))[0]
            candidates = [base, base.replace("_RGB",""), base.split("_RGB")[0]]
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
            # skip if not found
        if verbose:
            print(f"Found {len(self.samples)} valid samples in '{split}'\n")

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _read_image(path: str, size: Tuple[int,int], mode: str='RGB') -> torch.Tensor:
        img = Image.open(path)
        if mode == 'RGB':
            img = img.convert('RGB')
        else:
            img = img.convert('L')
        img = img.resize(size, Image.BICUBIC)
        arr = np.array(img).astype(np.float32)
        if mode == 'RGB':
            arr = arr / 255.0
            return torch.from_numpy(arr.transpose(2,0,1)).float()
        else:
            # thermal TIFFs might have larger range; normalize heuristically if >2
            if arr.max() > 2.0:
                arr = arr / 255.0
            return torch.from_numpy(arr).unsqueeze(0).float()

    def __getitem__(self, idx):
        s = self.samples[idx]
        rgb = self._read_image(s["rgb"], self.sr_size, mode='RGB')      # [3,HS,WS]
        lr_band_tensors = [self._read_image(p, self.lr_size, mode='L') for p in s["lr"]]
        gt_band_tensors = [self._read_image(p, self.sr_size, mode='L') for p in s["gt"]]
        lr = torch.cat(lr_band_tensors, dim=0)   # [2, HL, WL]
        gt = torch.cat(gt_band_tensors, dim=0)   # [2, HS, WS]
        return rgb, lr, gt

# -----------------------------
# MODEL (dual branch with attention fusion)
# -----------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, act=nn.ReLU(True)):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.act = act
    def forward(self, x):
        return self.act(self.conv(x))

class ResidualBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(ch, ch, 3, padding=1)
        )
    def forward(self, x):
        return x + self.net(x)

class ThermalEncoder(nn.Module):
    def __init__(self, in_ch=2, base=64, n_res=4):
        super().__init__()
        layers = [ConvBlock(in_ch, base), ConvBlock(base, base)]
        for _ in range(n_res):
            layers.append(ResidualBlock(base))
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)

class OpticalEncoder(nn.Module):
    def __init__(self, in_ch=3, base=64, n_res=4):
        super().__init__()
        layers = [ConvBlock(in_ch, base), ConvBlock(base, base)]
        for _ in range(n_res):
            layers.append(ResidualBlock(base))
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)

class AttentionFusion(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.att = nn.Sequential(
            nn.Conv2d(channels*2, channels, 1),
            nn.ReLU(True),
            nn.Conv2d(channels, 1, 1),
            nn.Sigmoid()
        )
    def forward(self, tt, ot):
        cat = torch.cat([tt, ot], dim=1)
        mask = self.att(cat)  # [B,1,H,W]
        fused = mask * ot + (1.0 - mask) * tt
        return fused, mask

class DecoderSR(nn.Module):
    def __init__(self, base=64, out_ch=2, n_res=4):
        super().__init__()
        layers = []
        for _ in range(n_res):
            layers.append(ResidualBlock(base))
        layers += [nn.Conv2d(base, base, 3, padding=1), nn.ReLU(True), nn.Conv2d(base, out_ch, 3, padding=1)]
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)

class FusionSRNet(nn.Module):
    def __init__(self, base=64, n_res=4):
        super().__init__()
        self.thermal_enc = ThermalEncoder(in_ch=2, base=base, n_res=n_res)
        self.optical_enc = OpticalEncoder(in_ch=3, base=base, n_res=n_res)
        self.fusion = AttentionFusion(channels=base)
        self.decoder = DecoderSR(base=base, out_ch=2, n_res=n_res)
    def forward(self, rgb_hr, lr_th):
        # lr_th: [B,2,HL,WL], rgb_hr: [B,3,HS,WS]
        lr_up = F.interpolate(lr_th, size=rgb_hr.shape[2:], mode='bicubic', align_corners=False)  # [B,2,HS,WS]
        t_feat = self.thermal_enc(lr_up)
        o_feat = self.optical_enc(rgb_hr)
        fused, att_mask = self.fusion(t_feat, o_feat)
        residual = self.decoder(fused)
        sr = lr_up + residual
        return sr, lr_up, att_mask

# -----------------------------
# LOSS COMPONENTS
# -----------------------------
def energy_conservation_loss(sr: torch.Tensor, lr_up: torch.Tensor) -> torch.Tensor:
    mean_sr = sr.mean(dim=(2,3))
    mean_lr = lr_up.mean(dim=(2,3))
    return F.l1_loss(mean_sr, mean_lr)

def gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    def grad(x):
        dx = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])
        dy = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])
        return dx, dy
    px, py = grad(pred)
    tx, ty = grad(target)
    return F.l1_loss(px, tx) + F.l1_loss(py, ty)

# -----------------------------
# TRAIN / VALIDATE with PLOTTING
# -----------------------------
def train_one_epoch(model, loader, optimizer, scaler, device, epoch, loss_weights):
    model.train()
    pbar = tqdm(loader, desc=f"Train E{epoch}", ncols=120)
    running_loss = 0.0
    for batch in pbar:
        rgb, lr_th, gt_th = batch
        rgb = rgb.to(device); lr_th = lr_th.to(device); gt_th = gt_th.to(device)

        optimizer.zero_grad()
        with autocast():
            sr_pred, lr_up, att_mask = model(rgb, lr_th)
            sr_pred = clamp01(sr_pred)
            mse_loss = F.mse_loss(sr_pred, gt_th)
            l1_loss = F.l1_loss(sr_pred, gt_th)
            energy_loss = energy_conservation_loss(sr_pred, lr_up)
            grad_loss = gradient_loss(sr_pred, gt_th)
            loss = (loss_weights["mse"]*mse_loss + loss_weights["l1"]*l1_loss +
                    loss_weights["energy"]*energy_loss + loss_weights["grad"]*grad_loss)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        pbar.set_postfix({"loss": f"{running_loss/(pbar.n if pbar.n else 1):.6f}"})
    return running_loss / len(loader)

def validate(model, loader, device, max_batches=None, save_examples=True, epoch=0):
    model.eval()
    psnr_acc = 0.0; ssim_acc = 0.0; rmse_acc = 0.0; count = 0
    examples_saved = 0
    with torch.no_grad():
        pbar = tqdm(loader, desc="Val", ncols=120)
        for i, batch in enumerate(pbar):
            rgb, lr_th, gt_th = batch
            rgb = rgb.to(device); lr_th = lr_th.to(device); gt_th = gt_th.to(device)
            sr_pred, lr_up, att_mask = model(rgb, lr_th)
            sr_pred = clamp01(sr_pred)

            psnr_acc += psnr_tensor(sr_pred, gt_th)
            ssim_acc += compute_ssim_batch(sr_pred, gt_th)
            rmse_acc += rmse_tensor(sr_pred, gt_th)
            count += 1

            if save_examples and examples_saved < 4:  # save up to 4 examples (per epoch)
                # Save side-by-side image grid: LR_up (band1 as gray), SR_pred (band1), GT (band1), attention mask
                save_visual_comparison(sr_pred.cpu(), lr_up.cpu(), gt_th.cpu(), att_mask.cpu(), epoch, examples_saved)
                examples_saved += 1

            if max_batches is not None and count >= max_batches:
                break

    if count == 0:
        return {"psnr": None, "ssim": None, "rmse": None}
    return {"psnr": psnr_acc / count, "ssim": ssim_acc / count, "rmse": rmse_acc / count}

# -----------------------------
# SAVE VISUAL EXAMPLES
# -----------------------------
def tensor_to_image_uint8(x: np.ndarray) -> np.ndarray:
    # x in [0,1], CHW or HW -> uint8 HWC
    x = np.clip(x * 255.0, 0, 255).astype(np.uint8)
    if x.ndim == 3:
        # CHW -> HWC
        return x.transpose(1,2,0)
    else:
        return x

def save_visual_comparison(sr_pred_batch, lr_up_batch, gt_batch, att_mask_batch, epoch, idx):
    """
    Save images for the first band (band0) as grayscale comparisons and the attention mask.
    sr_pred_batch: [B,2,HS,WS]; lr_up_batch: [B,2,HS,WS]; gt_batch: [B,2,HS,WS]; att_mask_batch: [B,1,HS,WS]
    """
    try:
        B = sr_pred_batch.shape[0]
        # pick first item
        sr = sr_pred_batch[0].numpy()      # [2,HS,WS]
        lr = lr_up_batch[0].numpy()
        gt = gt_batch[0].numpy()
        att = att_mask_batch[0].squeeze(0).numpy()  # [HS,WS]

        # choose band 0 for visualization (B10)
        sr_b0 = tensor_to_image_uint8(sr[0])
        lr_b0 = tensor_to_image_uint8(lr[0])
        gt_b0 = tensor_to_image_uint8(gt[0])
        att_img = (np.clip(att, 0, 1) * 255.0).astype(np.uint8)

        # build a horizontal montage
        h, w = sr_b0.shape
        # ensure 3 channels for each for easier saving
        def to3(ch):
            if ch.ndim == 2:
                return np.stack([ch]*3, axis=-1)
            return ch
        sr3 = to3(sr_b0); lr3 = to3(lr_b0); gt3 = to3(gt_b0); att3 = to3(att_img)

        montage = np.concatenate([lr3, sr3, gt3, att3], axis=1)  # H x (4W) x 3
        out = Image.fromarray(montage)
        out.save(os.path.join(SAMPLE_SAVE_DIR, f"epoch{epoch}_ex{idx}.png"))
    except Exception as e:
        print("Warning: failed to save visual example:", e)

# -----------------------------
# PLOTTING UTILITIES
# -----------------------------
def plot_metrics(history: dict, save_path: str):
    """
    history: dict with keys 'train_loss', 'val_psnr', 'val_ssim', 'val_rmse'
    Each is a list with length epochs (val maybe contains None)
    """
    epochs = list(range(1, len(history["train_loss"])+1))
    plt.figure(figsize=(12,9))

    # Loss
    plt.subplot(2,2,1)
    plt.plot(epochs, history["train_loss"], '-o')
    plt.title("Train Loss")
    plt.xlabel("Epoch"); plt.grid(True)

    # PSNR
    plt.subplot(2,2,2)
    psnr_vals = [v if v is not None else 0 for v in history["val_psnr"]]
    plt.plot(epochs, psnr_vals, '-o')
    plt.title("Val PSNR")
    plt.xlabel("Epoch"); plt.grid(True)

    # SSIM
    plt.subplot(2,2,3)
    ssim_vals = [v if v is not None else 0 for v in history["val_ssim"]]
    plt.plot(epochs, ssim_vals, '-o')
    plt.title("Val SSIM")
    plt.xlabel("Epoch"); plt.grid(True)

    # RMSE
    plt.subplot(2,2,4)
    rmse_vals = [v if v is not None else 0 for v in history["val_rmse"]]
    plt.plot(epochs, rmse_vals, '-o')
    plt.title("Val RMSE")
    plt.xlabel("Epoch"); plt.grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# -----------------------------
# MAIN
# -----------------------------
def main():
    print("Device:", DEVICE)
    # datasets
    train_ds = ThermalOpticalDataset(DATA_DIR, split=TRAIN_SPLIT, lr_size=LR_SIZE, sr_size=SR_SIZE, verbose=True)
    val_ds = ThermalOpticalDataset(DATA_DIR, split=VAL_SPLIT, lr_size=LR_SIZE, sr_size=SR_SIZE, verbose=True)

    if len(train_ds) == 0:
        raise RuntimeError("No training samples found. Check DATA_DIR and naming.")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=max(1, NUM_WORKERS//2), pin_memory=PIN_MEMORY) if len(val_ds)>0 else None

    model = FusionSRNet(base=64, n_res=4).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scaler = GradScaler()

    loss_weights = {"mse":0.5, "l1":0.2, "energy":0.2, "grad":0.1}

    history = {"train_loss": [], "val_psnr": [], "val_ssim": [], "val_rmse": []}
    best_rmse = float("inf")

    try:
        for epoch in range(1, EPOCHS+1):
            t0 = time.time()
            train_loss = train_one_epoch(model, train_loader, optimizer, scaler, DEVICE, epoch, loss_weights)
            history["train_loss"].append(train_loss)
            elapsed = time.time() - t0
            print(f"\nEpoch {epoch} train_loss={train_loss:.6f} time={(elapsed/60):.2f} min")

            if val_loader is not None:
                metrics = validate(model, val_loader, DEVICE, max_batches=300, save_examples=True, epoch=epoch)
                psnr_v = metrics["psnr"]; ssim_v = metrics["ssim"]; rmse_v = metrics["rmse"]
                print(f"Val metrics: PSNR={psnr_v:.3f}, SSIM={ssim_v:.4f}, RMSE={rmse_v:.4f}")
                history["val_psnr"].append(psnr_v)
                history["val_ssim"].append(ssim_v)
                history["val_rmse"].append(rmse_v)
                # checkpoint best by rmse
                if rmse_v is not None and rmse_v < best_rmse:
                    best_rmse = rmse_v
                    ckpt_path = os.path.join(CKPT_DIR, f"best_epoch{epoch}_rmse{best_rmse:.4f}.pth")
                    torch.save(model.state_dict(), ckpt_path)
                    print("Saved best checkpoint:", ckpt_path)
            else:
                history["val_psnr"].append(None)
                history["val_ssim"].append(None)
                history["val_rmse"].append(None)
                ckpt_path = os.path.join(CKPT_DIR, f"epoch{epoch}.pth")
                torch.save(model.state_dict(), ckpt_path)
                print("Saved checkpoint:", ckpt_path)

            # plot metrics at each epoch
            plot_path = os.path.join(SAVE_DIR, f"metrics_epoch{epoch}.png")
            plot_metrics(history, plot_path)
            print("Saved metrics plot to", plot_path)

    except KeyboardInterrupt:
        print("Training interrupted by user; saving latest model...")
        torch.save(model.state_dict(), os.path.join(CKPT_DIR, "interrupted.pth"))
    except Exception as e:
        print("Training failed with exception:", e)
        torch.save(model.state_dict(), os.path.join(CKPT_DIR, "error_dump.pth"))
        raise e

    print("Done. Outputs saved to:", SAVE_DIR)

if __name__ == "__main__":
    main()
