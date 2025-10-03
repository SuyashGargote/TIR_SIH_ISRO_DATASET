# model4.py
# Fusion Super-Resolution: Thermal (B10/B11) + RGB guidance
# Handles variable image sizes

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

# ------------------------------- CONFIG ------------------------------- #
DATA_DIR = r"D:\SIH\final model\split_dataset"
PATCH_SIZE = 32
BATCH_SIZE = 1
NUM_WORKERS = 0
EPOCHS = 2
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SCALE = 4
MODEL_SAVE = "best_model.pth"

# ------------------------------- UTIL ------------------------------- #
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
set_seed()

# ------------------------------- DATASET ------------------------------- #
class ThermalFusionDataset(Dataset):
    def __init__(self, root_dir, split="train", patch_size=64, scale=4):
        self.rgb_dir = os.path.join(root_dir, split, "Optical_RGB")
        self.lr_dir  = os.path.join(root_dir, split, "LR_thermal")
        self.gt_dir  = os.path.join(root_dir, split, "GT_thermal")
        self.patch_size = patch_size
        self.scale = scale

        rgb_files = [f for f in os.listdir(self.rgb_dir) if f.lower().endswith(".png")]
        self.bases = [os.path.splitext(f)[0].replace("_RGB","") for f in rgb_files]

        # Keep only bases with both B10 and B11
        valid = []
        for b in self.bases:
            lr10 = os.path.join(self.lr_dir, f"{b}_B10.tif")
            lr11 = os.path.join(self.lr_dir, f"{b}_B11.tif")
            gt10 = os.path.join(self.gt_dir, f"{b}_B10.tif")
            gt11 = os.path.join(self.gt_dir, f"{b}_B11.tif")
            if os.path.exists(lr10) and os.path.exists(lr11) and os.path.exists(gt10) and os.path.exists(gt11):
                valid.append(b)
        self.bases = sorted(valid)
        print(f"[Dataset {split}] Found {len(self.bases)} samples")

    def __len__(self):
        return len(self.bases)

    def __getitem__(self, idx):
        base = self.bases[idx]
        # RGB
        rgb_path = os.path.join(self.rgb_dir, f"{base}_RGB.png")
        rgb = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).astype(np.float32)/255.0

        # LR thermal
        lr = []
        for band in ["B10","B11"]:
            with rasterio.open(os.path.join(self.lr_dir,f"{base}_{band}.tif")) as src:
                arr = src.read(1).astype(np.float32)
                lr.append(arr)
        lr = np.stack(lr, axis=0)

        # GT thermal
        gt = []
        for band in ["B10","B11"]:
            with rasterio.open(os.path.join(self.gt_dir,f"{base}_{band}.tif")) as src:
                arr = src.read(1).astype(np.float32)
                gt.append(arr)
        gt = np.stack(gt, axis=0)

        # Normalize per band
        lr = self._normalize(lr)
        gt = self._normalize(gt)

        # Crop patch
        H_lr, W_lr = lr.shape[1], lr.shape[2]
        ps = self.patch_size
        if H_lr > ps and W_lr > ps:
            top = random.randint(0,H_lr-ps)
            left = random.randint(0,W_lr-ps)
            lr_patch = lr[:, top:top+ps, left:left+ps]
            gt_patch = gt[:, top*self.scale:(top+self.scale*ps), left*self.scale:(left+self.scale*ps)]
            rgb_patch = rgb[top*self.scale:(top+self.scale*ps), left*self.scale:(left+self.scale*ps), :]
        else:
            lr_patch = lr
            gt_patch = gt
            rgb_patch = cv2.resize(rgb, (gt.shape[2], gt.shape[1]))

        # Resize GT and RGB to match exactly (avoid stacking errors)
        rgb_patch = cv2.resize(rgb_patch, (lr_patch.shape[2]*self.scale, lr_patch.shape[1]*self.scale))
        gt_patch = cv2.resize(gt_patch.transpose(1,2,0), (lr_patch.shape[2]*self.scale, lr_patch.shape[1]*self.scale))
        gt_patch = gt_patch.transpose(2,0,1)

        # To tensors
        rgb_t = torch.from_numpy(rgb_patch.transpose(2,0,1)).float()
        lr_t  = torch.from_numpy(lr_patch).float()
        gt_t  = torch.from_numpy(gt_patch).float()
        return rgb_t, lr_t, gt_t

    @staticmethod
    def _normalize(arr):
        out = np.zeros_like(arr, dtype=np.float32)
        for i in range(arr.shape[0]):
            a = arr[i]
            mean,std = a.mean(), a.std()
            if std<1e-6: std=1.0
            out[i] = (a-mean)/std
        return out

# ------------------------------- MODEL BLOCKS ------------------------------- #
class CALayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channel, channel//reduction,1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel//reduction, channel,1),
            nn.Sigmoid()
        )
    def forward(self,x):
        y = self.avg_pool(x)
        y = self.fc(y)
        return x*y

class ResidualChannelAttentionBlock(nn.Module):
    def __init__(self,n_feat=64):
        super().__init__()
        self.conv1 = nn.Conv2d(n_feat,n_feat,3,padding=1)
        self.conv2 = nn.Conv2d(n_feat,n_feat,3,padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.ca = CALayer(n_feat)
    def forward(self,x):
        res = self.conv1(x)
        res = self.relu(res)
        res = self.conv2(res)
        res = self.ca(res)
        return res+x

class ResidualGroup(nn.Module):
    def __init__(self,n_feat=64,n_resblocks=4):
        super().__init__()
        modules = [ResidualChannelAttentionBlock(n_feat) for _ in range(n_resblocks)]
        modules.append(nn.Conv2d(n_feat,n_feat,3,padding=1))
        self.body = nn.Sequential(*modules)
    def forward(self,x):
        res = self.body(x)
        return res+x

class CrossAttentionFusion(nn.Module):
    def __init__(self,feat_dim=64):
        super().__init__()
        self.query_conv = nn.Conv2d(feat_dim, feat_dim,1)
        self.key_conv   = nn.Conv2d(feat_dim, feat_dim,1)
        self.value_conv = nn.Conv2d(feat_dim, feat_dim,1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)
    def forward(self,thermal,rgb):
        B,C,H,W = thermal.shape
        q = self.query_conv(rgb).view(B,C,-1)
        k = self.key_conv(thermal).view(B,C,-1)
        energy = torch.bmm(q.permute(0,2,1), k)
        attn = self.softmax(energy/(C**0.5))
        v = self.value_conv(thermal).view(B,C,-1)
        out = torch.bmm(v, attn.permute(0,2,1)).view(B,C,H,W)
        out = self.gamma*out + thermal
        return out

class RCAN_Fusion(nn.Module):
    def __init__(self,n_feats=64,n_groups=3,n_resblocks=4,scale=4,in_thermal_ch=2,in_rgb_ch=3):
        super().__init__()
        self.scale = scale
        self.n_feats = n_feats
        self.conv_input_rgb = nn.Conv2d(in_rgb_ch,n_feats,3,padding=1)
        self.conv_input_th  = nn.Conv2d(in_thermal_ch,n_feats,3,padding=1)
        self.groups = nn.ModuleList([ResidualGroup(n_feats,n_resblocks) for _ in range(n_groups)])
        self.conv_body = nn.Conv2d(n_feats,n_feats,3,padding=1)
        self.cross_att = CrossAttentionFusion(n_feats)
        self.post_fusion = nn.Sequential(
            ResidualGroup(n_feats,n_resblocks//2),
            nn.Conv2d(n_feats,n_feats,3,padding=1)
        )
        self.upsample = nn.Sequential(
            nn.Conv2d(n_feats,n_feats*(scale**2),3,padding=1),
            nn.PixelShuffle(scale),
            nn.ReLU(inplace=True),
            nn.Conv2d(n_feats,in_thermal_ch,3,padding=1)
        )
    def forward(self,rgb,lr_thermal):
        lr_up = F.interpolate(lr_thermal, size=(rgb.size(2),rgb.size(3)), mode='bilinear', align_corners=False)
        f_rgb = self.conv_input_rgb(rgb)
        f_th  = self.conv_input_th(lr_up)
        x = f_th
        for g in self.groups: x = g(x)
        x = self.conv_body(x)+f_th
        f_rgb_deep = f_rgb
        for _ in range(2):
            f_rgb_deep = ResidualChannelAttentionBlock(self.n_feats).to(f_rgb_deep.device)(f_rgb_deep)
        x = self.cross_att(x,f_rgb_deep)
        x = self.post_fusion[0](x)+x
        x = self.post_fusion[1](x)
        out = self.upsample(x)
        return out

# ------------------------------- TRAIN ------------------------------- #
def train_one_epoch(model,loader,optimizer,scaler,device):
    model.train()
    total_loss = 0.0
    for rgb, lr, gt in tqdm(loader, desc="Train"):
        rgb, lr, gt = rgb.to(device), lr.to(device), gt.to(device)
        optimizer.zero_grad()
        with torch.amp.autocast(enabled=True, device_type='cuda' if device=='cuda' else 'cpu'):
            pred = model(rgb, lr)
            if pred.shape != gt.shape:
                pred = F.interpolate(pred, size=gt.shape[2:], mode='bilinear', align_corners=False)
            loss = F.l1_loss(pred, gt)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
    return total_loss/len(loader)

# ------------------------------- MAIN ------------------------------- #
def main():
    train_ds = ThermalFusionDataset(DATA_DIR,"train",PATCH_SIZE,SCALE)
    val_ds   = ThermalFusionDataset(DATA_DIR,"val",PATCH_SIZE,SCALE)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    model = RCAN_Fusion().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scaler = torch.amp.GradScaler(enabled=True)

    best_loss = float("inf")
    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, DEVICE)
        print(f"Train L1 loss: {train_loss:.6f}")

        # validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for rgb, lr, gt in val_loader:
                rgb, lr, gt = rgb.to(DEVICE), lr.to(DEVICE), gt.to(DEVICE)
                pred = model(rgb, lr)
                if pred.shape != gt.shape:
                    pred = F.interpolate(pred, size=gt.shape[2:], mode='bilinear', align_corners=False)
                val_loss += F.l1_loss(pred, gt).item()
        val_loss /= len(val_loader)
        print(f"Validation L1 loss: {val_loss:.6f}")

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), MODEL_SAVE)
            print("Saved best model.")

if __name__=="__main__":
    main()
