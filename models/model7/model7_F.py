import os, glob, torch, torch.nn as nn, torch.nn.functional as F
import torch.optim as optim
import numpy as np
from PIL import Image
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from skimage.metrics import structural_similarity as ssim
from torch.cuda.amp import autocast, GradScaler

# ---------- Dataset ----------
class ThermalFusionDataset(Dataset):
    def __init__(self, root, split="train", size=(128,128)):
        self.rgb_dir = os.path.join(root, split, "Optical_RGB")
        self.gt_dir = os.path.join(root, split, "GT_thermal")
        self.lr_dir = os.path.join(root, split, "LR_thermal")
        self.size = size
        self.samples = []
        rgb_files = sorted(glob.glob(os.path.join(self.rgb_dir, "*.png")))
        print(f"🔍 Scanning {len(rgb_files)} RGB files for matching thermal bands...")
        for i, rgb in enumerate(tqdm(rgb_files, desc=f"Scanning {split} dataset")):
            gt = sorted(glob.glob(os.path.join(self.gt_dir, f"{i}_B*.tif")))
            lr = sorted(glob.glob(os.path.join(self.lr_dir, f"{i}_B*.tif")))
            if len(gt)==2 and len(lr)==2: self.samples.append((rgb, gt, lr))
        print(f"✅ Found {len(self.samples)} valid samples in {split} split.")

    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        rgb_path, gt_paths, lr_paths = self.samples[idx]
        rgb = torch.from_numpy(np.array(Image.open(rgb_path).convert("RGB").resize(self.size)).astype(np.float32).transpose(2,0,1)/255.0)
        gt, lr = [], []
        for g,l in zip(gt_paths, lr_paths):
            gt.append(torch.from_numpy(np.array(Image.open(g).resize(self.size)).astype(np.float32)/255.0).unsqueeze(0))
            lr.append(torch.from_numpy(np.array(Image.open(l).resize(self.size)).astype(np.float32)/255.0).unsqueeze(0))
        return rgb, torch.cat(lr), torch.cat(gt)

# ---------- Model ----------
class ResidualBlock(nn.Module):
    def __init__(self, c): super().__init__(); self.c1=nn.Conv2d(c,c,3,padding=1); self.c2=nn.Conv2d(c,c,3,padding=1); self.r=nn.ReLU(True)
    def forward(self,x): return x+self.c2(self.r(self.c1(x)))

class FusionAttention(nn.Module):
    def __init__(self,c=64): super().__init__(); self.a=nn.Sequential(nn.Conv2d(c*2,c,1),nn.ReLU(),nn.Conv2d(c,1,1),nn.Sigmoid())
    def forward(self,r,t): m=self.a(torch.cat([r,t],1)); return m*r+(1-m)*t

class FusionEDSRRefine(nn.Module):
    def __init__(self,s=4,n=8,f=64):
        super().__init__()
        self.rh, self.th = nn.Conv2d(3,f,3,1,1), nn.Conv2d(2,f,3,1,1)
        self.a, self.res = FusionAttention(f), nn.Sequential(*[ResidualBlock(f) for _ in range(n)])
        self.up = nn.Sequential(nn.Conv2d(f,f*s*s,3,1,1), nn.PixelShuffle(s), nn.Conv2d(f,2,3,1,1))
    def forward(self,r,t): return self.up(self.res(self.a(self.rh(r), self.th(t))))

# ---------- Loss ----------
def physics_loss(pred, lr_up): return torch.abs(pred.mean()-lr_up.mean())

# ---------- Training ----------
def train_model(model, loader, epochs=5, lr=1e-4, device="cuda"):
    model.to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    mse, l1 = nn.MSELoss(), nn.L1Loss()
    scaler = GradScaler()
    for e in range(epochs):
        model.train(); total=0
        pbar = tqdm(loader, desc=f"Epoch [{e+1}/{epochs}]")
        for rgb, lr_th, gt_th in pbar:
            rgb, lr_th, gt_th = rgb.to(device), lr_th.to(device), gt_th.to(device)
            lr_up = F.interpolate(lr_th, size=(gt_th.shape[2]*4, gt_th.shape[3]*4), mode="bicubic", align_corners=False)
            with autocast():
                pred = model(rgb, lr_th)
                gt_up = F.interpolate(gt_th, size=pred.shape[2:], mode="bicubic", align_corners=False)
                loss = 0.4*mse(pred, gt_up)+0.4*l1(pred, gt_up)+0.2*physics_loss(pred, lr_up)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item()
            pbar.set_postfix(loss=loss.item())
        print(f"Epoch {e+1} Avg Loss: {total/len(loader):.6f}")

# ---------- Main ----------
if __name__ == "__main__":
    DATA="D:/SIH/final model/split_dataset"
    BATCH, EPOCHS = 16, 5
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    trainset = ThermalFusionDataset(DATA, "train", (128,128))
    loader = DataLoader(trainset, batch_size=BATCH, shuffle=True, num_workers=4)
    model = FusionEDSRRefine(s=4,n=8)
    train_model(model, loader, EPOCHS, 1e-4, DEVICE)
