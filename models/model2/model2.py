import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import rasterio
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio, structural_similarity, mean_squared_error

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ==========================
# Dataset Loader
# ==========================
class FusionDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.rgb_dir = os.path.join(root_dir, "Optical_RGB")
        self.thermal_dir = os.path.join(root_dir, "LR_thermal")
        self.gt_dir = os.path.join(root_dir, "GT_thermal")
        self.transform = transform

        # Match files by name
        rgb_files = set(os.listdir(self.rgb_dir))
        thermal_files = set(os.listdir(self.thermal_dir))
        gt_files = set(os.listdir(self.gt_dir))

        # Only keep common files
        self.files = sorted(list(rgb_files & thermal_files & gt_files))

        if len(self.files) == 0:
            raise RuntimeError(f"❌ No matching files found in {root_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file = self.files[idx]

        rgb_path = os.path.join(self.rgb_dir, file)
        thermal_path = os.path.join(self.thermal_dir, file)
        gt_path = os.path.join(self.gt_dir, file)

        rgb = Image.open(rgb_path).convert("RGB")
        thermal = Image.open(thermal_path).convert("L")  # grayscale
        gt = Image.open(gt_path).convert("L")  # thermal ground truth is grayscale

        if self.transform:
            rgb = self.transform(rgb)
            thermal = self.transform(thermal)
            gt = self.transform(gt)

        return rgb, thermal, gt

# ==========================
# Model: Fusion SRNet
# ==========================
class FusionSRNet(nn.Module):
    def __init__(self):
        super(FusionSRNet, self).__init__()
        # RGB Encoder
        self.rgb_encoder = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU()
        )
        # Thermal Encoder
        self.thermal_encoder = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU()
        )
        # Fusion + Upsampling
        self.fusion = nn.Sequential(
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 1, 3, padding=1)
        )

    def forward(self, rgb, thermal):
        r = self.rgb_encoder(rgb)
        t = self.thermal_encoder(thermal)
        # Resize thermal features if needed
        if r.shape[2:] != t.shape[2:]:
            t = torch.nn.functional.interpolate(t, size=r.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([r, t], dim=1)
        return self.fusion(x)


# ==========================
# Metrics
# ==========================
def psnr(pred, gt):
    pred = pred.detach().cpu().numpy().squeeze()
    gt = gt.detach().cpu().numpy().squeeze()
    return peak_signal_noise_ratio(gt, pred, data_range=1.0)

def ssim(pred, gt):
    pred = pred.detach().cpu().numpy().squeeze()
    gt = gt.detach().cpu().numpy().squeeze()
    return structural_similarity(gt, pred, data_range=1.0, win_size=3)  # FIXED

def rmse(pred, gt):
    pred = pred.detach().cpu().numpy().squeeze()
    gt = gt.detach().cpu().numpy().squeeze()
    return np.sqrt(mean_squared_error(gt, pred))


# ==========================
# Training + Evaluation
# ==========================
def train_and_evaluate():
    DATASET_PATH = r"D:\SIH\final model\split_dataset"

    train_dataset = ThermalDataset(DATASET_PATH, split="train")
    val_dataset = ThermalDataset(DATASET_PATH, split="val")
    test_dataset = ThermalDataset(DATASET_PATH, split="test")

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    model = FusionSRNet().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.MSELoss()

    num_epochs = 10
    train_losses, val_losses = [], []
    psnr_vals, ssim_vals, rmse_vals = [], [], []

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")

        for rgb, lr, gt in loop:
            rgb, lr, gt = rgb.to(DEVICE), lr.to(DEVICE), gt.to(DEVICE)

            optimizer.zero_grad()
            pred = model(rgb, lr)
            loss = criterion(pred, gt)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        train_loss = running_loss / len(train_loader)
        train_losses.append(train_loss)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for rgb, lr, gt in val_loader:
                rgb, lr, gt = rgb.to(DEVICE), lr.to(DEVICE), gt.to(DEVICE)
                pred = model(rgb, lr)
                loss = criterion(pred, gt)
                val_loss += loss.item()

        val_loss /= len(val_loader)
        val_losses.append(val_loss)

        print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}")

    # ==========================
    # Final Testing with Metrics
    # ==========================
    model.eval()
    with torch.no_grad():
        for rgb, lr, gt in test_loader:
            rgb, lr, gt = rgb.to(DEVICE), lr.to(DEVICE), gt.to(DEVICE)
            pred = model(rgb, lr)
            psnr_vals.append(psnr(pred, gt))
            ssim_vals.append(ssim(pred, gt))
            rmse_vals.append(rmse(pred, gt))

    print(f"\nFinal Test Metrics:\nPSNR={np.mean(psnr_vals):.4f}, SSIM={np.mean(ssim_vals):.4f}, RMSE={np.mean(rmse_vals):.4f}")

    # Save model
    torch.save(model.state_dict(), "fusion_srnet.pth")

    # ==========================
    # Plot Loss + Metrics
    # ==========================
    plt.figure()
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.legend(); plt.title("Loss Curve"); plt.xlabel("Epoch"); plt.ylabel("MSE Loss")
    plt.show()

    plt.figure()
    plt.plot(psnr_vals, label="PSNR")
    plt.plot(ssim_vals, label="SSIM")
    plt.plot(rmse_vals, label="RMSE")
    plt.legend(); plt.title("Test Metrics"); plt.xlabel("Samples"); plt.ylabel("Value")
    plt.show()


if __name__ == "__main__":
    train_and_evaluate()
