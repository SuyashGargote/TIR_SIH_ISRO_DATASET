# interface.py
import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
import cv2
import rasterio
from model4 import RCAN_Fusion, DEVICE, MODEL_SAVE

# ---------------- CONFIG ---------------- #
PATCH_SIZE = 128   # process in 128x128 patches
OVERLAP = 16       # overlap between patches to avoid seams

# ---------------- LOAD MODEL ---------------- #
@st.cache_resource
def load_model():
    model = RCAN_Fusion().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_SAVE, map_location=DEVICE))
    model.eval()
    return model

model = load_model()

# ---------------- UTIL: PATCH INFERENCE ---------------- #
def infer_patches(model, rgb, thermal, patch_size=PATCH_SIZE, overlap=OVERLAP):
    """
    Run inference on large images by splitting into overlapping patches.
    rgb: [1,3,H,W]
    thermal: [1,2,H,W]
    """
    _, _, H, W = rgb.shape
    out = torch.zeros((1, 2, H, W), device=DEVICE)  # output tensor
    count = torch.zeros((1, 2, H, W), device=DEVICE)  # for averaging overlaps

    for top in range(0, H, patch_size - overlap):
        for left in range(0, W, patch_size - overlap):
            bottom = min(top + patch_size, H)
            right = min(left + patch_size, W)

            rgb_patch = rgb[:, :, top:bottom, left:right]
            th_patch = thermal[:, :, top:bottom, left:right]

            with torch.no_grad():
                pred_patch = model(rgb_patch, th_patch)
                pred_patch = F.interpolate(pred_patch, size=(bottom - top, right - left),
                                           mode="bilinear", align_corners=False)

            out[:, :, top:bottom, left:right] += pred_patch
            count[:, :, top:bottom, left:right] += 1

    out /= count
    return out

# ---------------- STREAMLIT UI ---------------- #
st.title("Thermal Super-Resolution (B10+B11 + RGB Fusion)")

uploaded_rgb = st.file_uploader("Upload RGB image (.png)", type=["png"])
uploaded_b10 = st.file_uploader("Upload Thermal B10 (.tif)", type=["tif"])
uploaded_b11 = st.file_uploader("Upload Thermal B11 (.tif)", type=["tif"])

if uploaded_rgb and uploaded_b10 and uploaded_b11:
    # Read RGB
    rgb = cv2.imdecode(np.frombuffer(uploaded_rgb.read(), np.uint8), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    # Read thermal bands
    with rasterio.open(uploaded_b10) as src:
        b10 = src.read(1).astype(np.float32)
    with rasterio.open(uploaded_b11) as src:
        b11 = src.read(1).astype(np.float32)

    thermal = np.stack([b10, b11], axis=0)

    # Normalize thermal
    def norm_band(arr):
        return (arr - arr.mean()) / (arr.std() + 1e-6)
    thermal = np.stack([norm_band(b10), norm_band(b11)], axis=0)

    # To tensors
    rgb_t = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)
    thermal_t = torch.from_numpy(thermal).unsqueeze(0).to(DEVICE)

    # Run inference with patch-wise method
    pred = infer_patches(model, rgb_t, thermal_t, PATCH_SIZE, OVERLAP)

    # Convert output for display
    pred_np = pred.squeeze(0).cpu().numpy().transpose(1, 2, 0)  # [H,W,2]
    pred_disp = pred_np[:, :, 0]  # show only B10 as grayscale for preview

    st.image(rgb, caption="Input RGB", use_column_width=True)
    st.image(b10, caption="Input Thermal B10", use_column_width=True, channels="GRAY")
    st.image(b11, caption="Input Thermal B11", use_column_width=True, channels="GRAY")
    st.image(pred_disp, caption="Super-Resolved Thermal (B10)", use_column_width=True)

    # Save option
    if st.button("Save Output"):
        np.save("sr_output.npy", pred_np)
        st.success("Saved as sr_output.npy")
